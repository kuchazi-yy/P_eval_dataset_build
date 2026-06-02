#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RAG = ROOT / "RAG_Sys"
if str(RAG) not in sys.path:
    sys.path.insert(0, str(RAG))

from pipeline.judge import judge_records
from pipeline.manifest import build_manifest, save_manifest
from pipeline.runner import build_default_paths
from pipeline.schema import load_jsonl


def load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["release", "filtered"], default="filtered")
    parser.add_argument("--version", default="v1.5-test-judge")
    parser.add_argument("--limit", type=int, default=36)
    args = parser.parse_args()

    load_dotenv()
    paths = build_default_paths(ROOT)
    source_path = paths["release_root"] / "v1.0" / "release_cases.jsonl" if args.source == "release" else paths["filtered"]
    records = load_jsonl(source_path)[: args.limit]

    report = judge_records(records, prefer_llm=True)
    report["summary"]["source_path"] = str(source_path)

    paths["judge_report"].parent.mkdir(parents=True, exist_ok=True)
    paths["judge_report"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = build_manifest(
        args.version,
        "P2-online-llm-as-judge-limited",
        [str(source_path)],
        [str(paths["judge_report"]), str(paths["manifest"])],
        report["summary"],
        "Online LLM-as-Judge first; per-case fallback only when LLM fails.",
    )
    save_manifest(manifest, paths["manifest"])

    print(paths["judge_report"])
    print(paths["manifest"])
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
