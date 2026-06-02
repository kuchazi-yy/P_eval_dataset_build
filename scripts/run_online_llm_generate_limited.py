#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RAG = ROOT / "RAG_Sys"
if str(RAG) not in sys.path:
    sys.path.insert(0, str(RAG))

from pipeline.llm_generator import _fallback_variants, _llm_variants
from pipeline.manifest import build_manifest, save_manifest
from pipeline.runner import build_default_paths
from pipeline.schema import CandidateCase, load_seed_cases, save_candidate_cases


def load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def to_candidate(seed, idx: int, row: dict[str, Any], source: str) -> CandidateCase:
    return CandidateCase(
        case_id=f"{seed.case_id}-llm-{idx}",
        parent_case_id=seed.case_id,
        question=str(row.get("question", seed.question)),
        answer=str(row.get("answer", seed.answer)),
        evidence=list(row.get("evidence", seed.evidence)),
        difficulty=str(row.get("difficulty", seed.difficulty)),
        scenario=str(row.get("scenario", seed.scenario)),
        tags=list(row.get("tags", seed.tags)) + ["llm-generated"],
        source=source,
        variant=str(row.get("variant", f"llm_variant_{idx}")),
    )


def generate_one_seed(seed, variants_per_seed: int) -> tuple[str, list[dict[str, Any]], str, str | None]:
    try:
        rows = _llm_variants(seed, variants_per_seed)
        return seed.case_id, rows, "llm-generator", None
    except Exception as exc:
        err = str(exc)[:500]
        return seed.case_id, _fallback_variants(seed), "llm-generator-fallback", err


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--variants-per-seed", type=int, default=1)
    parser.add_argument("--version", default="v1.5-test-llm")
    parser.add_argument("--workers", type=int, default=5, help="并发调用 LLM 的线程数。")
    args = parser.parse_args()

    load_dotenv()
    paths = build_default_paths(ROOT)
    seeds = load_seed_cases(paths["seed"])[: args.limit]

    candidates: list[CandidateCase] = []
    source_counts: dict[str, int] = {}
    errors: list[dict[str, Any]] = []

    seed_by_case_id = {seed.case_id: seed for seed in seeds}
    generated_by_case_id: dict[str, tuple[list[dict[str, Any]], str]] = {}
    max_workers = max(1, args.workers)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_case_id = {
            executor.submit(generate_one_seed, seed, args.variants_per_seed): seed.case_id
            for seed in seeds
        }
        for future in as_completed(future_to_case_id):
            case_id = future_to_case_id[future]
            try:
                _, rows, source, err = future.result()
            except Exception as exc:
                seed = seed_by_case_id[case_id]
                rows = _fallback_variants(seed)
                source = "llm-generator-fallback"
                err = str(exc)[:500]
            generated_by_case_id[case_id] = (rows, source)
            if err:
                errors.append({"case_id": case_id, "error": err})

    for seed in seeds:
        rows, source = generated_by_case_id[seed.case_id]
        for idx, row in enumerate(rows[: args.variants_per_seed], start=1):
            candidates.append(to_candidate(seed, idx, row, source))
            source_counts[source] = source_counts.get(source, 0) + 1

    save_candidate_cases(candidates, paths["llm_candidate"])
    llm_success_cases = source_counts.get("llm-generator", 0)
    fallback_cases = sum(count for source, count in source_counts.items() if source != "llm-generator")
    summary = {
        "seed_cases_used": len(seeds),
        "candidate_cases": len(candidates),
        "llm_success_cases": llm_success_cases,
        "fallback_cases": fallback_cases,
        "all_llm_success": fallback_cases == 0 and len(errors) == 0,
        "source_counts": source_counts,
        "fallback_errors": len(errors),
        "workers": max_workers,
    }
    manifest = build_manifest(
        args.version,
        "P1-online-candidate-generation",
        [str(paths["seed"])],
        [str(paths["llm_candidate"]), str(paths["manifest"])],
        summary,
        "Online LLM candidate generation first; per-case deterministic fallback only when LLM fails.",
    )
    save_manifest(manifest, paths["manifest"])

    print(paths["llm_candidate"])
    print(paths["manifest"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if fallback_cases > 0 and errors:
        print("fallback error samples:")
        print(json.dumps(errors[:5], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
