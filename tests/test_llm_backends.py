"""Tests for Codex CLI, Claude SDK, LiteLLM budget cap, and LLMRouter failover."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

import pytest

from ai_automator.agents.backends import (
    ClaudeSDKBackend,
    CodexCLIBackend,
    LiteLLMBackend,
    LLMBackendError,
    LLMRequest,
    LLMRouter,
    MockLLMBackend,
    make_strict_json_schema,
)
from ai_automator.agents.schemas import MarketRegime, ScreenerOutput
from ai_automator.config import LLMConfig, RoleModelConfig
from ai_automator.data.provider import IST


def test_codex_and_claude_command_builders_and_strict_schema(tmp_path: Path) -> None:
    schema_path = tmp_path / "schema.json"
    out_path = tmp_path / "out.json"
    img = tmp_path / "chart.png"
    img.write_bytes(b"png")

    codex = CodexCLIBackend()
    cmd = codex.build_command("gpt-5.2", schema_path, out_path, [img])
    assert cmd[:4] == ["codex", "exec", "-m", "gpt-5.2"]
    assert "-s" in cmd and "read-only" in cmd
    assert "--ephemeral" in cmd
    assert "--skip-git-repo-check" in cmd
    assert "-i" in cmd and str(img) in cmd
    assert "--output-schema" in cmd and "-o" in cmd and cmd[-1] == "-"

    strict = make_strict_json_schema(ScreenerOutput.model_json_schema())
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == set(strict["properties"].keys())

    claude = ClaudeSDKBackend()
    cmd_no_img = claude.build_command("sonnet", "{}", "sys", [])
    assert "--tools" in cmd_no_img
    assert cmd_no_img[cmd_no_img.index("--tools") + 1] == ""

    cmd_img = claude.build_command("sonnet", "{}", "sys", [img])
    assert "--tools" in cmd_img
    assert cmd_img[cmd_img.index("--tools") + 1] == "Read"
    assert "--add-dir" in cmd_img and str(tmp_path) in cmd_img


@pytest.mark.asyncio
async def test_codex_subprocess_mock_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected = ScreenerOutput(
        market_regime=MarketRegime.TRENDING_BULL,
        regime_rationale="Clean HH/HL above VWAP",
        selected_symbols=["NIFTY"],
        skip_cycle=False,
    )

    class _FakeProc:
        returncode = 0

        def __init__(self, out_file: Path) -> None:
            self._out_file = out_file

        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            self._out_file.write_text(expected.model_dump_json(), encoding="utf-8")
            return b"", b""

        def kill(self) -> None:
            pass

    async def fake_exec(*cmd: str, **kwargs: object) -> _FakeProc:
        out_idx = list(cmd).index("-o") + 1
        return _FakeProc(Path(cmd[out_idx]))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    backend = CodexCLIBackend()
    res = await backend.generate_structured(
        LLMRequest(
            system_prompt="sys",
            user_prompt="usr",
            response_model=ScreenerOutput,
            model="gpt-5.2",
        )
    )
    assert res == expected


@pytest.mark.asyncio
async def test_claude_subprocess_mock_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = ScreenerOutput(
        market_regime=MarketRegime.CHOPPY,
        regime_rationale="Inside prior range",
        selected_symbols=[],
        skip_cycle=True,
    )

    class _FakeProc:
        returncode = 0

        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            envelope = json.dumps({"structured_output": expected.model_dump(mode="json")})
            return envelope.encode("utf-8"), b""

        def kill(self) -> None:
            pass

    async def fake_exec(*cmd: str, **kwargs: object) -> _FakeProc:
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    backend = ClaudeSDKBackend()
    res = await backend.generate_structured(
        LLMRequest(
            system_prompt="sys",
            user_prompt="usr",
            response_model=ScreenerOutput,
            model="sonnet",
        )
    )
    assert res == expected


@pytest.mark.asyncio
async def test_router_failover_and_litellm_budget_cap() -> None:
    expected = ScreenerOutput(
        market_regime=MarketRegime.RANGE_BOUND,
        regime_rationale="Pinned at Max Pain",
        selected_symbols=["NIFTY"],
        skip_cycle=False,
    )
    failing_primary = MockLLMBackend(responses={ScreenerOutput: expected}, fail_times=1)
    working_fallback = MockLLMBackend(responses={ScreenerOutput: expected})

    cfg = LLMConfig(screener=RoleModelConfig(backend="codex_cli", model="gpt-5.2"))
    router = LLMRouter(
        llm_cfg=cfg,
        backends={"codex_cli": failing_primary, "litellm": working_fallback},
    )
    out = await router.generate_structured("screener", "sys", "usr", ScreenerOutput)
    assert out == expected
    assert "fallback" in router.last_used_backend["screener"]

    today = datetime.now(tz=IST).date()
    budget_backend = LiteLLMBackend(
        daily_budget_inr=10.0,
        spend_getter=lambda d: 12.0 if d == today else 0.0,
    )
    with pytest.raises(LLMBackendError, match="daily budget exhausted"):
        await budget_backend.generate_structured(
            LLMRequest(system_prompt="s", user_prompt="u", response_model=ScreenerOutput)
        )
