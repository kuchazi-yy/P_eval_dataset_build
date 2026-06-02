"""Manifest builder for EvalForge releases."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable


def build_manifest(
    version: str,
    stage: str,
    source_paths: Iterable[str],
    output_paths: Iterable[str],
    counts: Dict[str, int],
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "version": version,
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_paths": list(source_paths),
        "output_paths": list(output_paths),
        "counts": counts,
        "notes": notes,
    }


def save_manifest(manifest: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
