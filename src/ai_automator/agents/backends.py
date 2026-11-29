"""Pluggable LLM backends (Codex CLI, Claude Agent SDK, LiteLLM) and role router."""

from __future__ import annotations

import asyncio
import base64
import copy
import importlib
import json
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_automator.config import LLMConfig, RoleModelConfig
from ai_automator.data.provider import IST

T = TypeVar("T", bound=BaseModel)


class LLMBackendError(RuntimeError):
    """Raised when an LLM backend fails, times out, or produces invalid structured output."""


@dataclass
class LLMRequest[TReq: BaseModel]:
    system_prompt: str
    user_prompt: str
    response_model: type[TReq]
    image_paths: list[Path] = field(default_factory=list)
    model: str = ""
    reasoning_effort: str | None = None
    timeout_seconds: float = 90.0


def make_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JSON schema for strict CLI structured-output validators."""
    out = copy.deepcopy(schema)

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return {"$ref": node["$ref"]}
        cleaned = {k: _walk(v) for k, v in node.items()}
        if cleaned.get("type") == "object" and "properties" in cleaned:
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(cleaned["properties"].keys())
        return cleaned

    return _walk(out)


class LLMBackend(ABC):
    """Unified async interface for structured multimodal LLM generation."""

    name: str = "base"

    @abstractmethod
    async def generate_structured(self, req: LLMRequest[T]) -> T:
        """Execute prompt (+ optional images) and validate output against response_model."""


class CodexCLIBackend(LLMBackend):
    """Executes `codex exec` using the user's OpenAI/Codex subscription."""

    name = "codex_cli"

    def __init__(
        self,
        executable: str = "codex",
        reasoning_effort: str | None = None,
    ) -> None:
        self.executable = executable
        self.reasoning_effort = reasoning_effort

    def build_command(
        self,
        model: str,
        schema_path: Path,
        out_path: Path,
        image_paths: list[Path],
        reasoning_effort: str | None = None,
    ) -> list[str]:
        cmd = [
            self.executable,
            "exec",
            "-m",
            model,
            "-s",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-c",
            "mcp_servers={}",
        ]
        effort = reasoning_effort or self.reasoning_effort
        if effort:
            cmd.extend(["-c", f'model_reasoning_effort="{effort}"'])
        for img in image_paths:
            cmd.extend(["-i", str(img)])
        cmd.extend(
            [
                "--output-schema",
                str(schema_path),
                "-o",
                str(out_path),
                "-",
            ]
        )
        return cmd

    async def generate_structured(self, req: LLMRequest[T]) -> T:
        model = req.model or "gpt-5.2"
        strict_schema = make_strict_json_schema(req.response_model.model_json_schema())
        valid_images = [p for p in req.image_paths if p.exists()]

        with tempfile.TemporaryDirectory(prefix="codex_exec_") as tmpdir:
            tmp = Path(tmpdir)
            schema_path = tmp / "schema.json"
            out_path = tmp / "output.json"
            schema_path.write_text(json.dumps(strict_schema), encoding="utf-8")

            cmd = self.build_command(
                model=model,
                schema_path=schema_path,
                out_path=out_path,
                image_paths=valid_images,
                reasoning_effort=req.reasoning_effort,
            )
            full_prompt = f"{req.system_prompt}\n\n{req.user_prompt}"

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(input=full_prompt.encode("utf-8")),
                    timeout=req.timeout_seconds,
                )
            except TimeoutError as exc:
                proc.kill()
                raise LLMBackendError(f"codex exec timed out after {req.timeout_seconds}s") from exc

            if proc.returncode != 0:
                err = stderr.decode("utf-8", errors="replace").strip()
                raise LLMBackendError(f"codex exec failed (exit {proc.returncode}): {err}")

            raw = (
                out_path.read_text(encoding="utf-8").strip()
                if out_path.exists()
                else stdout.decode("utf-8", errors="replace").strip()
            )
            try:
                return req.response_model.model_validate_json(raw)
            except Exception as exc:
                raise LLMBackendError(f"codex exec returned invalid JSON: {exc}") from exc


class ClaudeSDKBackend(LLMBackend):
    """Executes non-interactive Claude CLI (`claude -p --json-schema`) via Agent SDK/credits."""

    name = "claude_sdk"

    def __init__(self, executable: str = "claude") -> None:
        self.executable = executable

    def build_command(
        self,
        model: str,
        schema_json: str,
        system_prompt: str,
        image_paths: list[Path],
    ) -> list[str]:
        cmd = [
            self.executable,
            "-p",
            "--model",
            model,
            "--output-format",
            "json",
            "--json-schema",
            schema_json,
            "--no-session-persistence",
            "--system-prompt",
            system_prompt,
        ]
        if image_paths:
            dirs = sorted({str(p.parent) for p in image_paths})
            cmd.extend(["--tools", "Read"])
            for d in dirs:
                cmd.extend(["--add-dir", d])
        else:
            cmd.extend(["--tools", ""])
        return cmd

    async def generate_structured(self, req: LLMRequest[T]) -> T:
        model = req.model or "sonnet"
        schema_json = json.dumps(req.response_model.model_json_schema())
        valid_images = [p for p in req.image_paths if p.exists()]
        cmd = self.build_command(
            model=model,
            schema_json=schema_json,
            system_prompt=req.system_prompt,
            image_paths=valid_images,
        )
        prompt = req.user_prompt
        if valid_images:
            img_list = "\n".join(f"- {p}" for p in valid_images)
            prompt = f"{prompt}\n\nInspect attached chart image files using Read:\n{img_list}"

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=prompt.encode("utf-8")),
                timeout=req.timeout_seconds,
            )
        except TimeoutError as exc:
            proc.kill()
            raise LLMBackendError(f"claude -p timed out after {req.timeout_seconds}s") from exc

        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise LLMBackendError(f"claude -p failed (exit {proc.returncode}): {err}")

        raw_out = stdout.decode("utf-8", errors="replace").strip()
        try:
            envelope = json.loads(raw_out)
            payload = (
                envelope.get("structured_output")
                or envelope.get("result")
                or envelope
            )
            if isinstance(payload, str):
                return req.response_model.model_validate_json(payload)
            return req.response_model.model_validate(payload)
        except Exception as exc:
            raise LLMBackendError(f"claude -p returned invalid structured output: {exc}") from exc


class LiteLLMBackend(LLMBackend):
    """API fallback backend via LiteLLM with hard daily INR spend cap."""

    name = "litellm"

    def __init__(
        self,
        daily_budget_inr: float = 50.0,
        spend_getter: Callable[[date], float] | None = None,
        spend_recorder: Callable[[date, str, str, float], float] | None = None,
        inr_per_usd: float = 85.0,
    ) -> None:
        self.daily_budget_inr = daily_budget_inr
        self._spend_getter = spend_getter
        self._spend_recorder = spend_recorder
        self._inr_per_usd = inr_per_usd
        self._local_spend_inr: dict[date, float] = {}

    def _current_spend(self, today: date) -> float:
        if self._spend_getter is not None:
            return self._spend_getter(today)
        return self._local_spend_inr.get(today, 0.0)

    def _add_spend(self, today: date, model: str, cost_inr: float) -> None:
        if self._spend_recorder is not None:
            self._spend_recorder(today, self.name, model, cost_inr)
        else:
            self._local_spend_inr[today] = self._local_spend_inr.get(today, 0.0) + cost_inr

    async def generate_structured(self, req: LLMRequest[T]) -> T:
        today = datetime.now(tz=IST).date()
        spent = self._current_spend(today)
        if spent >= self.daily_budget_inr:
            raise LLMBackendError(
                f"LiteLLM daily budget exhausted ({spent:.2f} >= {self.daily_budget_inr:.2f} INR)"
            )

        try:
            litellm = importlib.import_module("litellm")
        except ImportError as exc:
            raise LLMBackendError(
                "litellm package is not installed; install extra `[litellm]`"
            ) from exc

        content: list[dict[str, Any]] = [{"type": "text", "text": req.user_prompt}]
        for img in req.image_paths:
            if img.exists():
                b64 = base64.b64encode(img.read_bytes()).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )

        model = req.model or "gemini/gemini-2.5-flash"
        resp = await litellm.acompletion(
            model=model,
            messages=[
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": content},
            ],
            response_format=req.response_model,
            timeout=req.timeout_seconds,
        )
        raw_text = resp.choices[0].message.content
        hidden = getattr(resp, "_hidden_params", {}) or {}
        cost_usd = float(hidden.get("response_cost") or 0.0)
        self._add_spend(today, model, round(cost_usd * self._inr_per_usd, 4))
        try:
            return req.response_model.model_validate_json(raw_text)
        except Exception as exc:
            raise LLMBackendError(f"LiteLLM returned invalid JSON: {exc}") from exc


class MockLLMBackend(LLMBackend):
    """Deterministic scripted backend for fast offline tests without network or CLI calls."""

    name = "mock"

    def __init__(
        self,
        responses: dict[type[BaseModel], BaseModel | list[BaseModel]] | None = None,
        fail_times: int = 0,
    ) -> None:
        self._responses = responses or {}
        self._fail_times = fail_times
        self.calls: list[LLMRequest[Any]] = []

    async def generate_structured(self, req: LLMRequest[T]) -> T:
        self.calls.append(req)
        if self._fail_times > 0:
            self._fail_times -= 1
            raise LLMBackendError("Simulated transient backend failure")
        entry = self._responses.get(req.response_model)
        if entry is None:
            raise LLMBackendError(f"No mock response configured for {req.response_model.__name__}")
        if isinstance(entry, list):
            if not entry:
                raise LLMBackendError(
                    f"Mock response queue empty for {req.response_model.__name__}"
                )
            return entry.pop(0)  # type: ignore[return-value]
        return entry  # type: ignore[return-value]


class LLMRouter:
    """Routes role requests to configured backends with automatic fallback."""

    def __init__(
        self,
        llm_cfg: LLMConfig,
        backends: dict[str, LLMBackend] | None = None,
    ) -> None:
        self.llm_cfg = llm_cfg
        self.backends: dict[str, LLMBackend] = backends or {
            "codex_cli": CodexCLIBackend(),
            "claude_sdk": ClaudeSDKBackend(),
            "litellm": LiteLLMBackend(daily_budget_inr=llm_cfg.fallback.daily_budget_inr),
        }
        self.last_used_backend: dict[str, str] = {}

    def _role_cfg(self, role: str) -> RoleModelConfig:
        mapping = {
            "screener": self.llm_cfg.screener,
            "trader": self.llm_cfg.trader,
            "devils_advocate": self.llm_cfg.devils_advocate,
        }
        if role not in mapping:
            raise KeyError(f"Unknown LLM role: {role}")
        return mapping[role]

    async def generate_structured(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        image_paths: list[Path] | None = None,
    ) -> T:
        role_cfg = self._role_cfg(role)
        primary = self.backends.get(role_cfg.backend)
        if primary is None:
            raise LLMBackendError(f"Backend {role_cfg.backend!r} not registered")

        req = LLMRequest(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            image_paths=image_paths or [],
            model=role_cfg.model,
            reasoning_effort=role_cfg.reasoning_effort,
            timeout_seconds=role_cfg.timeout_seconds,
        )
        try:
            out = await primary.generate_structured(req)
            self.last_used_backend[role] = f"{role_cfg.backend}:{role_cfg.model}"
            return out
        except LLMBackendError as primary_err:
            if not self.llm_cfg.enable_fallback:
                raise
            fb_cfg = self.llm_cfg.fallback
            fb_backend = self.backends.get(fb_cfg.backend)
            if fb_backend is None or fb_backend is primary:
                raise
            fb_req = LLMRequest(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                image_paths=image_paths or [],
                model=fb_cfg.model,
                timeout_seconds=fb_cfg.timeout_seconds,
            )
            try:
                out = await fb_backend.generate_structured(fb_req)
                self.last_used_backend[role] = f"{fb_cfg.backend}:{fb_cfg.model} (fallback)"
                return out
            except LLMBackendError as fb_err:
                raise LLMBackendError(
                    f"Primary ({primary_err}) and fallback ({fb_err}) both failed"
                ) from fb_err
