"""Merge several recorded sessions (e.g. per-symbol backfill parts) into one replay directory."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

_TABLES = ("candles.parquet", "option_chains.parquet")


def merge_recordings(sources: list[Path | str], out_dir: Path | str) -> dict[str, int]:
    """Concatenate candles/option chains/universe across sources (later sources win on dupes).

    Breadth is taken from the first source that has it (it is market-wide, not per symbol).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    srcs = [Path(s) for s in sources]
    stats: dict[str, int] = {}
    for table in _TABLES:
        frames = [pd.read_parquet(s / table) for s in srcs if (s / table).exists()]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        keys = (
            ["symbol", "timeframe", "timestamp"]
            if table == "candles.parquet"
            else ["underlying", "timestamp", "contract_symbol"]
        )
        df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
        df.to_parquet(out / table, index=False)
        stats[table] = len(df)
    for s in srcs:
        if (s / "breadth.parquet").exists():
            pd.read_parquet(s / "breadth.parquet").to_parquet(out / "breadth.parquet", index=False)
            break
    universe: dict[str, dict] = {}
    for s in srcs:
        path = s / "universe.json"
        if path.exists():
            for item in json.loads(path.read_text(encoding="utf-8")):
                universe[item["symbol"]] = item
    (out / "universe.json").write_text(json.dumps(list(universe.values()), indent=2))
    stats["symbols"] = len(universe)
    return stats
