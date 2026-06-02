"""One-command 500/2000 EvalForge build pipeline.

This script intentionally orchestrates existing command-line entry points instead
of duplicating RAG or pipeline logic. It is the external full-build wrapper used
by `python3 pipeline/runner.py full-build`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.run_logger import append_run_event, create_run_id, run_log_path


# 功能：把命令列表格式化为便于日志阅读的字符串。
def format_cmd(cmd: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in cmd)


# 功能：截取命令输出尾部，避免 full-build 报告过大。
def tail_text(text: str, limit: int = 4000) -> str:
    return text[-limit:] if len(text) > limit else text


# 功能：保存 full-build 总报告和关键产物路径。
def save_report(root: Path, steps: list[dict[str, Any]], started_at: str, success: bool, run_id: str) -> Path:
    report_path = root / "reports" / "full_build_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "full-build-webfaq500-hard-neg2000",
        "run_id": run_id,
        "run_log": str(run_log_path(root, run_id)),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "success": success,
        "steps": steps,
        "artifacts": {
            "dataset": "MyData/webfaq_500_test.jsonl",
            "gold_corpus": "MyData/webfaq_500_corpus_subset.jsonl",
            "hard_negative_corpus": "MyData/webfaq_500_corpus_with_2000_hard_negatives.jsonl",
            "gold_index": "MyData/rag_webfaq500_gold.index",
            "gold_db": "MyData/rag_webfaq500_gold.sqlite",
            "hard_negative_index": "MyData/rag_webfaq500_hard_neg2000.index",
            "hard_negative_db": "MyData/rag_webfaq500_hard_neg2000.sqlite",
            "gold_results": "MyData/webfaq_500_test_gold_top3_results.jsonl",
            "hard_negative_results": "MyData/webfaq_500_test_hard_neg2000_top3_results.jsonl",
            "cross_judge_report": "reports/cross_judge_report.json",
            "mbe_report": "reports/mbe_report.json",
            "stale_report": "reports/stale_report.json",
            "agent_model_compare": "reports/agent_model_compare.html",
            "db_verify_report": "reports/db_verify_report.json",
            "ci_report": "reports/ci_report.json",
            "compare_report": "reports/multi_experiment_compare.html",
            "feedback_candidates": "data/feedback_candidates.jsonl",
            "feedback_report": "reports/feedback_report.json",
            "replacement_tasks": "data/replacement_tasks.jsonl",
            "replacement_plan": "reports/replacement_plan.json",
            "feedback_seed_cases": "data/feedback_seed_cases.jsonl",
            "feedback_seed_report": "reports/feedback_seed_report.json",
            "release_diff_report": "reports/release_diff_report.html",
            "model_agent_eval": "reports/model_agent_eval.html",
            "review_dashboard": "reports/review_dashboard.html",
            "overview_report": "reports/evalforge_overview.html",
            "completion_report": "reports/p0_p1_completion_report.json",
        },
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


# 功能：执行单个 full-build 子步骤，并记录返回码、耗时和输出摘要。
def run_step(root: Path, steps: list[dict[str, Any]], name: str, cmd: list[str], run_id: str) -> None:
    print(f"[full-build] start: {name}", flush=True)
    print(f"[full-build] cmd: {format_cmd(cmd)}", flush=True)
    append_run_event(root, run_id, {"event": "step_start", "step": name, "command": cmd})
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
    elapsed = round(time.perf_counter() - started, 3)
    step = {
        "name": name,
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_seconds": elapsed,
        "stdout_tail": tail_text(proc.stdout),
        "stderr_tail": tail_text(proc.stderr),
    }
    steps.append(step)
    append_run_event(root, run_id, {"event": "step_finish", "step": name, "returncode": proc.returncode, "elapsed_seconds": elapsed})
    if proc.returncode != 0:
        print(f"[full-build] failed: {name} ({elapsed}s)", flush=True)
        if proc.stdout:
            print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd, proc.stdout, proc.stderr)
    print(f"[full-build] done: {name} ({elapsed}s)", flush=True)


# 功能：按固定顺序生成 500/2000 全流程命令列表。
def build_commands(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    python = sys.executable
    cross_judge_cmd = [
        python,
        "pipeline/runner.py",
        "cross-judge",
        "--source",
        "filtered",
        "--limit",
        str(args.cross_judge_limit),
    ]
    if args.no_llm:
        cross_judge_cmd.append("--no-llm")

    return [
        (
            "build 500 gold dataset",
            [
                python,
                "RAG_Sys/run_rag.py",
                "build-dataset",
                "--source-dir",
                "PaDaS",
                "--output-dir",
                "MyData",
                "--sample-size",
                "500",
                "--seed",
                "42",
                "--split",
                "test",
            ],
        ),
        (
            "build 500 gold + 2000 hard negatives",
            [
                python,
                "scripts/build_negative_corpus.py",
                "--full-corpus",
                "PaDaS/corpus.jsonl",
                "--gold-corpus",
                "MyData/webfaq_500_corpus_subset.jsonl",
                "--dataset",
                "MyData/webfaq_500_test.jsonl",
                "--output",
                "MyData/webfaq_500_corpus_with_2000_hard_negatives.jsonl",
                "--manifest",
                "MyData/webfaq_500_corpus_with_2000_hard_negatives_manifest.json",
                "--negative-count",
                "2000",
                "--mode",
                "hard",
                "--candidate-pool-size",
                "80",
                "--seed",
                "42",
            ],
        ),
        (
            "build gold-only RAG index",
            [
                python,
                "RAG_Sys/run_rag.py",
                "build-index",
                "--corpus",
                "MyData/webfaq_500_corpus_subset.jsonl",
                "--index",
                "MyData/rag_webfaq500_gold.index",
                "--db",
                "MyData/rag_webfaq500_gold.sqlite",
                "--chunk-mode",
                "local",
                "--chunk-size",
                "640",
                "--overlap",
                "0",
                "--chunk-cache-dir",
                "RAG_Sys/.cache/webfaq500_gold_chunks",
                "--embedding-cache-dir",
                "RAG_Sys/.cache/webfaq500_gold_embeddings",
                "--force-rebuild",
            ],
        ),
        (
            "build hard-negative RAG index",
            [
                python,
                "RAG_Sys/run_rag.py",
                "build-index",
                "--corpus",
                "MyData/webfaq_500_corpus_with_2000_hard_negatives.jsonl",
                "--index",
                "MyData/rag_webfaq500_hard_neg2000.index",
                "--db",
                "MyData/rag_webfaq500_hard_neg2000.sqlite",
                "--chunk-mode",
                "local",
                "--chunk-size",
                "640",
                "--overlap",
                "0",
                "--chunk-cache-dir",
                "RAG_Sys/.cache/webfaq500_hard_neg2000_chunks",
                "--embedding-cache-dir",
                "RAG_Sys/.cache/webfaq500_hard_neg2000_embeddings",
                "--force-rebuild",
            ],
        ),
        (
            "benchmark gold-only top3",
            [
                python,
                "RAG_Sys/run_rag.py",
                "benchmark",
                "--corpus",
                "MyData/webfaq_500_corpus_subset.jsonl",
                "--dataset",
                "MyData/webfaq_500_test.jsonl",
                "--index",
                "MyData/rag_webfaq500_gold.index",
                "--db",
                "MyData/rag_webfaq500_gold.sqlite",
                "--chunk-mode",
                "local",
                "--answer-mode",
                "extractive",
                "--top-k",
                "3",
                "--rrf-k",
                "60",
                "--output",
                "MyData/webfaq_500_test_gold_top3_results.jsonl",
            ],
        ),
        (
            "benchmark hard-negative top3",
            [
                python,
                "RAG_Sys/run_rag.py",
                "benchmark",
                "--corpus",
                "MyData/webfaq_500_corpus_with_2000_hard_negatives.jsonl",
                "--dataset",
                "MyData/webfaq_500_test.jsonl",
                "--index",
                "MyData/rag_webfaq500_hard_neg2000.index",
                "--db",
                "MyData/rag_webfaq500_hard_neg2000.sqlite",
                "--chunk-mode",
                "local",
                "--answer-mode",
                "extractive",
                "--top-k",
                "3",
                "--rrf-k",
                "60",
                "--output",
                "MyData/webfaq_500_test_hard_neg2000_top3_results.jsonl",
            ],
        ),
        ("db CRUD verify", [python, "pipeline/runner.py", "db-verify"]),
        (
            "ci smoke",
            [
                python,
                "pipeline/runner.py",
                "ci",
                "--no-llm",
                "--limit",
                str(args.ci_limit),
            ],
        ),
        ("cross-judge smoke", cross_judge_cmd),
        ("mbe bias report", [python, "pipeline/runner.py", "mbe-report"]),
        ("stale policy", [python, "pipeline/runner.py", "stale"]),
        ("agent model compare", [python, "pipeline/runner.py", "agent-model-compare"]),
        ("compare report", [python, "pipeline/runner.py", "compare-report"]),
        ("feedback candidates", [python, "pipeline/runner.py", "feedback"]),
        ("replacement plan", [python, "pipeline/runner.py", "replacement-plan"]),
        ("feedback seed", [python, "pipeline/runner.py", "feedback-seed"]),
        ("release diff", [python, "pipeline/runner.py", "release-diff"]),
        ("model agent eval", [python, "pipeline/runner.py", "model-agent-eval", "--source", "release", "--model-indexes", "2,3", "--limit", str(args.ci_limit), "--no-llm"]),
        ("review dashboard", [python, "pipeline/runner.py", "review-dashboard"]),
        ("P0/P1 completion report", [python, "pipeline/runner.py", "completion-report"]),
        ("overview report", [python, "pipeline/runner.py", "overview-report"]),
    ]


# 功能：解析 full-build 命令行参数。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EvalForge 500/2000 full build")
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--no-llm", action="store_true", help="Use rule fallback for cross-judge smoke")
    parser.add_argument("--cross-judge-limit", type=int, default=20)
    parser.add_argument("--ci-limit", type=int, default=5)
    return parser.parse_args()


# 功能：执行 full-build 主流程并在成功或失败时落盘报告。
def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    started_at = datetime.now(timezone.utc).isoformat()
    run_id = create_run_id("full-build")
    steps: list[dict[str, Any]] = []
    append_run_event(root, run_id, {"event": "full_build_start", "root": str(root)})

    try:
        for name, cmd in build_commands(args):
            run_step(root, steps, name, cmd, run_id)
    except subprocess.CalledProcessError as exc:
        append_run_event(root, run_id, {"event": "full_build_failed", "returncode": exc.returncode})
        report_path = save_report(root, steps, started_at, success=False, run_id=run_id)
        print(f"[full-build] report written: {report_path}", flush=True)
        raise SystemExit(exc.returncode) from exc

    append_run_event(root, run_id, {"event": "full_build_success", "steps": len(steps)})
    report_path = save_report(root, steps, started_at, success=True, run_id=run_id)
    print(f"[full-build] success. report written: {report_path}", flush=True)


if __name__ == "__main__":
    main()
