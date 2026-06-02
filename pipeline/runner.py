"""P0/P1/P2 runner for EvalForge benchmark production."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.agent_eval_report import build_rows_from_reports, save_agent_eval_report
from pipeline.agent_model_compare import save_agent_model_compare
from pipeline.badcase_feedback import build_feedback_candidates, save_feedback_report
from pipeline.badcase_collector import collect_badcases, save_badcase_report
from pipeline.ci_cd import build_ci_report, check_required_files, quality_gate, run_py_compile, save_ci_report
from pipeline.completion_report import build_completion_report, save_completion_report
from pipeline.compare_report import save_compare_report
from pipeline.cross_judge import cross_judge_records, save_cross_judge_report
from pipeline.db_verifier import run_crud_checks, save_db_report
from pipeline.feedback_seed import build_feedback_seed_file, save_feedback_seed_report
from pipeline.generator import expand_seeds
from pipeline.judge import judge_records, save_judge_report
from pipeline.llm_generator import generate_candidate_file
from pipeline.manifest import build_manifest, save_manifest
from pipeline.mbe_report import build_mbe_report_from_file, save_mbe_report
from pipeline.model_agent_eval import build_model_agent_eval, save_model_agent_eval
from pipeline.overview_report import save_overview_report
from pipeline.quality_report import build_quality_report, save_quality_report
from pipeline.release_diff import save_release_diff
from pipeline.replacement_plan import build_replacement_plan, save_replacement_plan
from pipeline.releaser import release_reviewed_cases
from pipeline.review_dashboard import save_review_dashboard
from pipeline.reviewer import review_filtered_cases
from pipeline.schema import load_jsonl, load_seed_cases, save_candidate_cases, save_jsonl
from pipeline.stale_detector import detect_stale_cases, save_stale_report
from pipeline.stale_policy import build_stale_policy_report_from_files
from pipeline.task_spec import default_task_spec
from pipeline.validator import validate_records


# 功能：构建 data / reports / docs 的统一路径表。
def build_default_paths(root: Path) -> dict:
    """构建 data / reports / docs 的统一路径表。"""
    data_dir = root / "data"
    reports_dir = root / "reports"
    docs_dir = root / "docs"
    return {
        "seed": data_dir / "seed_cases.jsonl",
        "candidate": data_dir / "candidate_cases.jsonl",
        "llm_candidate": data_dir / "candidate_cases_llm.jsonl",
        "filtered": data_dir / "filtered_cases.jsonl",
        "reviewed": data_dir / "reviewed_cases.jsonl",
        "manifest": data_dir / "manifest.json",
        "spec": data_dir / "task_spec.json",
        "quality_report": reports_dir / "quality_report.json",
        "judge_report": reports_dir / "judge_report.json",
        "stale_report": reports_dir / "stale_report.json",
        "badcase_report": reports_dir / "badcase_report.json",
        "feedback_report": reports_dir / "feedback_report.json",
        "feedback_candidates": data_dir / "feedback_candidates.jsonl",
        "cross_judge_report": reports_dir / "cross_judge_report.json",
        "mbe_report": reports_dir / "mbe_report.json",
        "agent_model_compare_json": reports_dir / "agent_model_compare.json",
        "agent_model_compare_html": reports_dir / "agent_model_compare.html",
        "model_agent_eval_json": reports_dir / "model_agent_eval.json",
        "model_agent_eval_html": reports_dir / "model_agent_eval.html",
        "completion_report": reports_dir / "p0_p1_completion_report.json",
        "db_report": reports_dir / "db_verify_report.json",
        "ci_report": reports_dir / "ci_report.json",
        "compare_report": reports_dir / "multi_experiment_compare.html",
        "agent_eval_report": reports_dir / "agent_eval_report.html",
        "overview_report_json": reports_dir / "evalforge_overview.json",
        "overview_report_html": reports_dir / "evalforge_overview.html",
        "review_dashboard_json": reports_dir / "review_dashboard.json",
        "review_dashboard_html": reports_dir / "review_dashboard.html",
        "release_diff_json": reports_dir / "release_diff_report.json",
        "release_diff_html": reports_dir / "release_diff_report.html",
        "replacement_plan": reports_dir / "replacement_plan.json",
        "replacement_tasks": data_dir / "replacement_tasks.jsonl",
        "feedback_seed_cases": data_dir / "feedback_seed_cases.jsonl",
        "feedback_seed_report": reports_dir / "feedback_seed_report.json",
        "review_log": docs_dir / "review_log.md",
        "release_root": data_dir / "releases",
        "docs_dir": docs_dir,
    }


# 功能：把任务规格写入 data/task_spec.json。
def write_task_spec(root: Path) -> Path:
    """把任务规格写入 data/task_spec.json。"""
    paths = build_default_paths(root)
    spec = default_task_spec().to_dict()
    paths["spec"].parent.mkdir(parents=True, exist_ok=True)
    paths["spec"].write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths["spec"]


# 功能：使用确定性模板扩展种子集。
def expand_seed_file(root: Path, version: str = "v0.1.0") -> tuple[Path, Path, Path]:
    """使用确定性模板扩展种子集。"""
    paths = build_default_paths(root)
    seeds = load_seed_cases(paths["seed"])
    candidates = expand_seeds(seeds)
    save_candidate_cases(candidates, paths["candidate"])
    manifest = build_manifest(
        version,
        "P0-minimal-expansion",
        [str(paths["seed"]), str(paths["spec"])],
        [str(paths["candidate"]), str(paths["manifest"])],
        {"seed_cases": len(seeds), "candidate_cases": len(candidates)},
        "Minimal P0 expansion by deterministic templates.",
    )
    save_manifest(manifest, paths["manifest"])
    return paths["seed"], paths["candidate"], paths["manifest"]


# 功能：生成 LLM 候选样本，必要时使用规则 fallback。
def llm_generate_file(root: Path, version: str = "v1.1", variants_per_seed: int = 3, no_llm: bool = False) -> tuple[Path, Path]:
    """生成 LLM 候选样本。"""
    paths = build_default_paths(root)
    seeds = load_seed_cases(paths["seed"])
    summary = generate_candidate_file(seeds, paths["llm_candidate"], variants_per_seed=variants_per_seed, prefer_llm=not no_llm)
    manifest = build_manifest(
        version,
        "P1-llm-candidate-generation",
        [str(paths["seed"])],
        [str(paths["llm_candidate"]), str(paths["manifest"])],
        {"seed_cases": summary["seed_cases"], "candidate_cases": summary["candidate_cases"]},
        "LLM-assisted generation with deterministic fallback.",
    )
    save_manifest(manifest, paths["manifest"])
    return paths["llm_candidate"], paths["manifest"]


# 功能：执行规则质检并输出 filtered 与 quality report。
def validate_candidate_file(root: Path, version: str = "v0.1.4", use_llm_candidates: bool = False) -> tuple[Path, Path]:
    """执行规则质检并输出 filtered 与 quality report。"""
    paths = build_default_paths(root)
    input_path = paths["llm_candidate"] if use_llm_candidates and paths["llm_candidate"].exists() else paths["candidate"]
    candidates = load_jsonl(input_path)
    accepted, validation_results = validate_records(candidates)
    save_jsonl(accepted, paths["filtered"])
    report = build_quality_report(validation_results, input_path, paths["quality_report"], paths["filtered"], version)
    save_quality_report(report, paths["quality_report"])
    manifest = build_manifest(
        version,
        "P1-rule-quality-validation",
        [str(input_path)],
        [str(paths["filtered"]), str(paths["quality_report"]), str(paths["manifest"])],
        report["summary"],
        "Rule-based validation: required fields, dedup, ambiguity, answerability evidence and length checks.",
    )
    save_manifest(manifest, paths["manifest"])
    return paths["filtered"], paths["quality_report"]


# 功能：抽样标记人工复核样本并生成 review log。
def review_filtered_file(root: Path, version: str = "v0.1.5", sample_ratio: float = 0.2, reviewer: str = "manual-review-pending") -> tuple[Path, Path, Path]:
    """抽样人工复核 filtered 样本。"""
    paths = build_default_paths(root)
    filtered = load_jsonl(paths["filtered"])
    summary = review_filtered_cases(filtered, paths["reviewed"], paths["review_log"], version, sample_ratio, reviewer)
    manifest = build_manifest(
        version,
        "P1-human-review-bootstrap",
        [str(paths["filtered"]), str(paths["quality_report"])],
        [str(paths["reviewed"]), str(paths["review_log"]), str(paths["manifest"])],
        summary,
        "Bootstrap human review: auto-approve filtered cases and mark sampled cases as needs_manual_review.",
    )
    save_manifest(manifest, paths["manifest"])
    return paths["reviewed"], paths["review_log"], paths["manifest"]


# 功能：发布审核通过或修订后的样本版本。
def release_reviewed_file(root: Path, version: str = "v1.0") -> tuple[Path, Path, Path]:
    """发布审核通过的版本。"""
    paths = build_default_paths(root)
    reviewed = load_jsonl(paths["reviewed"])
    summary = release_reviewed_cases(reviewed, version, paths["reviewed"], paths["release_root"], paths["docs_dir"])
    return Path(summary["release_cases_path"]), Path(summary["release_manifest_path"]), Path(summary["release_notes_path"])


# 功能：对数据集执行单模型 LLM-as-Judge 评分。
def judge_file(root: Path, version: str = "v1.2", source: str = "release", no_llm: bool = False) -> tuple[Path, Path]:
    """对数据集执行 LLM-as-Judge。"""
    paths = build_default_paths(root)
    source_path = paths["release_root"] / "v1.0" / "release_cases.jsonl" if source == "release" else paths["filtered"]
    records = load_jsonl(source_path)
    report = judge_records(records, prefer_llm=not no_llm)
    save_judge_report(report, paths["judge_report"])
    manifest = build_manifest(
        version,
        "P2-llm-as-judge",
        [str(source_path)],
        [str(paths["judge_report"]), str(paths["manifest"])],
        report["summary"],
        "LLM-as-Judge with deterministic fallback.",
    )
    save_manifest(manifest, paths["manifest"])
    return paths["judge_report"], paths["manifest"]


# 功能：检测失效或饱和样本，优先使用 P1 MBE stale policy。
def stale_file(root: Path, version: str = "v1.3") -> tuple[Path, Path]:
    """检测失效或饱和样本。"""
    paths = build_default_paths(root)
    if paths["cross_judge_report"].exists() and paths["mbe_report"].exists():
        report = build_stale_policy_report_from_files(paths["cross_judge_report"], paths["mbe_report"])
        source_paths = [str(paths["cross_judge_report"]), str(paths["mbe_report"])]
        stage = "P1-stale-policy"
        notes = "Detect stale cases from cross-judge MBE overestimate and low-discrimination signals."
    else:
        judge_report = json.loads(paths["judge_report"].read_text(encoding="utf-8")) if paths["judge_report"].exists() else {"results": []}
        report = detect_stale_cases(judge_report.get("results", []))
        source_paths = [str(paths["judge_report"])]
        stage = "P2-stale-detection"
        notes = "Detect saturated or stale cases from scores."
    save_stale_report(report, paths["stale_report"])
    manifest = build_manifest(version, stage, source_paths, [str(paths["stale_report"]), str(paths["manifest"])], report["summary"], notes)
    save_manifest(manifest, paths["manifest"])
    return paths["stale_report"], paths["manifest"]


# 功能：汇总 Judge 低分或拒绝样本为 badcase 报告。
def badcase_file(root: Path, version: str = "v1.4") -> tuple[Path, Path]:
    """汇总 badcase。"""
    paths = build_default_paths(root)
    judge_report = json.loads(paths["judge_report"].read_text(encoding="utf-8")) if paths["judge_report"].exists() else {"results": []}
    report = collect_badcases(judge_report.get("results", []))
    save_badcase_report(report, paths["badcase_report"])
    manifest = build_manifest(version, "P2-badcase-feedback", [str(paths["judge_report"])], [str(paths["badcase_report"]), str(paths["manifest"])], report["summary"], "Collect low-score or rejected cases for seed feedback.")
    save_manifest(manifest, paths["manifest"])
    return paths["badcase_report"], paths["manifest"]


# 功能：执行多模型 Judge Agent 交叉标注。
def cross_judge_file(root: Path, version: str = "v1.5", source: str = "filtered", no_llm: bool = False, limit: int = 0) -> tuple[Path, Path]:
    """执行多模型 Judge Agent 交叉标注。"""
    paths = build_default_paths(root)
    source_path = paths["filtered"] if source == "filtered" else paths["release_root"] / "v1.0" / "release_cases.jsonl"
    records = load_jsonl(source_path)
    report = cross_judge_records(records, root=root, prefer_llm=not no_llm, limit=limit)
    save_cross_judge_report(report, paths["cross_judge_report"])
    manifest = build_manifest(version, "P1-cross-model-judge", [str(source_path)], [str(paths["cross_judge_report"]), str(paths["manifest"])], report["summary"], "Cross-model Judge Agent annotation with majority voting.")
    save_manifest(manifest, paths["manifest"])
    return paths["cross_judge_report"], paths["manifest"]


# 功能：根据 cross-judge 结果生成 MBE 高估/低估统计报告。
def mbe_report_file(root: Path, version: str = "v1.5-mbe") -> tuple[Path, Path]:
    """生成 MBE 偏差统计报告。"""
    paths = build_default_paths(root)
    report = build_mbe_report_from_file(paths["cross_judge_report"])
    save_mbe_report(report, paths["mbe_report"])
    manifest = build_manifest(version, "P1-mbe-bias-report", [str(paths["cross_judge_report"])], [str(paths["mbe_report"]), str(paths["manifest"])], report["summary"], "Classify domain overestimate/underestimate bias from cross-judge MBE scores.")
    save_manifest(manifest, paths["manifest"])
    return paths["mbe_report"], paths["manifest"]


# 功能：复用 LLM_CHECK_MODEL_1/2/3 的 cross-judge 结果生成三模型横评报告。
def agent_model_compare_file(root: Path, version: str = "v1.5-agent-compare") -> tuple[Path, Path, Path]:
    """生成三模型 Judge 横评报告。"""
    paths = build_default_paths(root)
    report = save_agent_model_compare(paths["cross_judge_report"], paths["agent_model_compare_json"], paths["agent_model_compare_html"])
    manifest = build_manifest(version, "P1-agent-model-compare", [str(paths["cross_judge_report"])], [str(paths["agent_model_compare_json"]), str(paths["agent_model_compare_html"]), str(paths["manifest"])], report["summary"], "Compare Judge Agent outputs from LLM_CHECK_MODEL_1/2/3.")
    save_manifest(manifest, paths["manifest"])
    return paths["agent_model_compare_json"], paths["agent_model_compare_html"], paths["manifest"]


# 功能：选择 LLM_CHECK_MODEL_2/3 作为被测模型生成横评报告。
def model_agent_eval_file(root: Path, version: str = "v2.1-model-agent-eval", model_indexes: list[int] | None = None, limit: int = 0, source: str = "release", no_llm: bool = False) -> tuple[Path, Path, Path]:
    """选择 LLM_CHECK_MODEL_2/3 作为被测模型生成横评报告。"""
    paths = build_default_paths(root)
    indexes = model_indexes or [2, 3]
    report = build_model_agent_eval(root, indexes, limit=limit, source=source, no_llm=no_llm)
    save_model_agent_eval(report, paths["model_agent_eval_json"], paths["model_agent_eval_html"])
    manifest = build_manifest(version, "P1-two-model-agent-eval", [str(paths["filtered"])], [str(paths["model_agent_eval_json"]), str(paths["model_agent_eval_html"]), str(paths["manifest"])], report["summary"], "Evaluate selected LLM_CHECK_MODEL_2/3 as target agents.")
    save_manifest(manifest, paths["manifest"])
    return paths["model_agent_eval_json"], paths["model_agent_eval_html"], paths["manifest"]


# 功能：执行 CRUD 数据库复检。
def db_verify_file(root: Path, version: str = "v1.6") -> tuple[Path, Path]:
    """执行 CRUD 数据库复检。"""
    paths = build_default_paths(root)
    source_path = paths["filtered"] if paths["filtered"].exists() else paths["seed"]
    records = load_jsonl(source_path)
    report = run_crud_checks(root / "data" / "evalforge_verify.sqlite", records, version=version)
    save_db_report(report, paths["db_report"])
    manifest = build_manifest(version, "P0-db-crud-verify", [str(source_path)], [str(paths["db_report"]), str(paths["manifest"])], report["summary"], "Verify create/update/release/rollback/delete by querying SQLite directly.")
    save_manifest(manifest, paths["manifest"])
    return paths["db_report"], paths["manifest"]


# 功能：生成 AI/人工样本与 RAG 多实验对比报告。
def compare_report_file(root: Path) -> Path:
    """生成 AI/人工样本与 RAG 多实验对比报告。"""
    paths = build_default_paths(root)
    save_compare_report(root, paths["compare_report"])
    return paths["compare_report"]


# 功能：生成 Badcase、MBE 和 stale 的统一回流候选。
def feedback_file(root: Path, version: str = "v1.7") -> tuple[Path, Path, Path]:
    """生成 Badcase 回流候选。"""
    paths = build_default_paths(root)
    report = build_feedback_candidates(root, paths["feedback_candidates"])
    save_feedback_report(report, paths["feedback_report"])
    manifest = build_manifest(version, "P1-badcase-feedback-candidates", [str(paths["cross_judge_report"])], [str(paths["feedback_candidates"]), str(paths["feedback_report"]), str(paths["manifest"])], report["summary"], "Convert disputed and low-MRR cases into next-round feedback candidates.")
    save_manifest(manifest, paths["manifest"])
    return paths["feedback_candidates"], paths["feedback_report"], paths["manifest"]


# 功能：执行最小 CI smoke。
def ci_file(root: Path, version: str = "v1.8", no_llm: bool = True, limit: int = 5) -> tuple[Path, Path]:
    """执行最小 CI smoke：语法检查、依赖产物、交叉标注、数据库复检、质量门禁。"""
    paths = build_default_paths(root)
    cross_report = cross_judge_records(load_jsonl(paths["filtered"]), root=root, prefer_llm=not no_llm, limit=limit)
    save_cross_judge_report(cross_report, paths["cross_judge_report"])
    db_report = run_crud_checks(root / "data" / "evalforge_verify.sqlite", load_jsonl(paths["filtered"]), version=version)
    save_db_report(db_report, paths["db_report"])
    steps = [
        run_py_compile(root),
        check_required_files(root),
        {"name": "cross_judge_smoke", "passed": bool(cross_report["summary"]["judged_cases"]), "detail": json.dumps(cross_report["summary"], ensure_ascii=False)},
        {"name": "db_verify", "passed": db_report["summary"]["pass_rate"] == 1.0, "detail": json.dumps(db_report["summary"], ensure_ascii=False)},
        quality_gate(cross_report, db_report),
    ]
    report = build_ci_report(root, steps)
    save_ci_report(report, paths["ci_report"])
    manifest = build_manifest(version, "P0-ci-smoke", [str(paths["filtered"])], [str(paths["ci_report"]), str(paths["manifest"])], report["summary"], "Minimal CI smoke for EvalForge dataset production pipeline.")
    save_manifest(manifest, paths["manifest"])
    return paths["ci_report"], paths["manifest"]


# 功能：执行最小 CD 发布并生成对比报告。
def cd_file(root: Path, version: str = "v1.1") -> tuple[Path, Path, Path]:
    """执行最小 CD：在已有 reviewed cases 基础上发布版本并生成对比报告。"""
    release_cases, release_manifest, release_notes = release_reviewed_file(root, version)
    compare_report_file(root)
    return release_cases, release_manifest, release_notes


# 功能：生成旧版 Agent / 模型对比 HTML 报告。
def agent_report_file(root: Path) -> Path:
    """生成 Agent / 模型对比 HTML 报告。"""
    paths = build_default_paths(root)
    rows = build_rows_from_reports(root)
    save_agent_eval_report(rows, paths["agent_eval_report"])
    return paths["agent_eval_report"]


# 功能：生成统一总览报告。
def overview_report_file(root: Path, version: str = "v2.0-overview") -> tuple[Path, Path, Path]:
    """生成统一总览报告。"""
    paths = build_default_paths(root)
    report = save_overview_report(root, paths["overview_report_json"], paths["overview_report_html"])
    manifest = build_manifest(version, "P2-unified-overview-report", [str(paths["completion_report"]), str(paths["feedback_report"])], [str(paths["overview_report_json"]), str(paths["overview_report_html"]), str(paths["manifest"])], report["summary"], "Aggregate full-build, RAG, Judge, MBE, stale, feedback, CI and DB reports.")
    save_manifest(manifest, paths["manifest"])
    return paths["overview_report_json"], paths["overview_report_html"], paths["manifest"]


# 功能：生成静态人工审核看板。
def review_dashboard_file(root: Path, version: str = "v2.0-review-dashboard") -> tuple[Path, Path, Path]:
    """生成静态人工审核看板。"""
    paths = build_default_paths(root)
    report = save_review_dashboard(root, paths["review_dashboard_json"], paths["review_dashboard_html"])
    manifest = build_manifest(version, "P2-human-review-dashboard", [str(paths["reviewed"]), str(paths["cross_judge_report"]), str(paths["mbe_report"]), str(paths["stale_report"])], [str(paths["review_dashboard_json"]), str(paths["review_dashboard_html"]), str(paths["manifest"])], report["summary"], "Static dashboard for manual review of Judge, MBE and stale signals.")
    save_manifest(manifest, paths["manifest"])
    return paths["review_dashboard_json"], paths["review_dashboard_html"], paths["manifest"]


# 功能：生成最新两个 release 的版本差异报告。
def release_diff_file(root: Path, version: str = "v2.0-release-diff") -> tuple[Path, Path, Path]:
    """生成最新两个 release 的版本差异报告。"""
    paths = build_default_paths(root)
    report = save_release_diff(root, paths["release_diff_json"], paths["release_diff_html"])
    manifest = build_manifest(version, "P1-release-diff", [str(paths["release_root"]), str(paths["stale_report"])], [str(paths["release_diff_json"]), str(paths["release_diff_html"]), str(paths["manifest"])], report["summary"], "Compare latest release versions and attach stale replacement candidates.")
    save_manifest(manifest, paths["manifest"])
    return paths["release_diff_json"], paths["release_diff_html"], paths["manifest"]


# 功能：把 stale case 转成下一轮替换任务。
def replacement_plan_file(root: Path, version: str = "v2.0-replacement-plan") -> tuple[Path, Path]:
    """把 stale case 转成下一轮替换任务。"""
    paths = build_default_paths(root)
    report = build_replacement_plan(root)
    save_replacement_plan(report, paths["replacement_plan"])
    manifest = build_manifest(version, "P1-stale-replacement-plan", [str(paths["stale_report"])], [str(paths["replacement_tasks"]), str(paths["replacement_plan"]), str(paths["manifest"])], report["summary"], "Convert stale cases into next-round replacement tasks.")
    save_manifest(manifest, paths["manifest"])
    return paths["replacement_plan"], paths["manifest"]


# 功能：把 Badcase 回流候选转成下一轮 seed。
def feedback_seed_file(root: Path, version: str = "v2.0-feedback-seed") -> tuple[Path, Path, Path]:
    """把 Badcase 回流候选转成下一轮 seed。"""
    paths = build_default_paths(root)
    report = build_feedback_seed_file(root, paths["feedback_seed_cases"])
    save_feedback_seed_report(report, paths["feedback_seed_report"])
    manifest = build_manifest(version, "P1-feedback-to-seed", [str(paths["feedback_candidates"])], [str(paths["feedback_seed_cases"]), str(paths["feedback_seed_report"]), str(paths["manifest"])], report["summary"], "Convert feedback candidates into next-round seed cases.")
    save_manifest(manifest, paths["manifest"])
    return paths["feedback_seed_cases"], paths["feedback_seed_report"], paths["manifest"]


# 功能：汇总 P0/P1 每个工作项的完成状态和证据路径。
def completion_report_file(root: Path, version: str = "v1.9") -> tuple[Path, Path]:
    """生成 P0/P1 完成态总报告。"""
    paths = build_default_paths(root)
    report = build_completion_report(root)
    save_completion_report(report, paths["completion_report"])
    manifest = build_manifest(version, "P0-P1-completion-summary", [str(paths["spec"]), str(paths["cross_judge_report"]), str(paths["mbe_report"]), str(paths["feedback_report"])], [str(paths["completion_report"]), str(paths["manifest"])], report["summary"], "Summarize P0/P1 completion status and evidence artifacts.")
    save_manifest(manifest, paths["manifest"])
    return paths["completion_report"], paths["manifest"]


# 功能：调用外部 full-build 编排脚本，构建 500/2000 全流程。
def full_build_file(root: Path, no_llm: bool = False, cross_judge_limit: int = 20, ci_limit: int = 5) -> Path:
    """调用外部 full-build 编排脚本，构建 500/2000 全流程。"""
    cmd = [
        sys.executable,
        str(root / "scripts" / "full_build.py"),
        "--root",
        str(root),
        "--cross-judge-limit",
        str(cross_judge_limit),
        "--ci-limit",
        str(ci_limit),
    ]
    if no_llm:
        cmd.append("--no-llm")
    subprocess.run(cmd, cwd=root, check=True)
    return root / "reports" / "full_build_report.json"


# 功能：解析逗号分隔的模型编号。
def parse_model_indexes(value: str) -> list[int]:
    """解析逗号分隔的模型编号。"""
    indexes: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        indexes.append(int(part))
    return indexes


# 功能：解析命令行参数。
def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="EvalForge P0/P1/P2 runner")
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--version", type=str, default="v1.4")
    parser.add_argument("--sample-ratio", type=float, default=0.2)
    parser.add_argument("--reviewer", type=str, default="manual-review-pending")
    parser.add_argument("--variants-per-seed", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model-indexes", type=str, default="2,3", help="被测模型编号，默认选择 LLM_CHECK_MODEL_2,3")
    parser.add_argument("--no-llm", action="store_true", help="禁用 LLM，使用规则 fallback")
    parser.add_argument("--use-llm-candidates", action="store_true", help="validate 时读取 candidate_cases_llm.jsonl")
    parser.add_argument("--source", choices=["release", "filtered"], default="release")
    parser.add_argument(
        "command",
        choices=[
            "write-spec",
            "expand",
            "llm-generate",
            "validate",
            "review",
            "release",
            "judge",
            "stale",
            "badcase",
            "cross-judge",
            "mbe-report",
            "agent-model-compare",
            "db-verify",
            "compare-report",
            "feedback",
            "ci",
            "cd",
            "agent-report",
            "completion-report",
            "overview-report",
            "review-dashboard",
            "release-diff",
            "replacement-plan",
            "feedback-seed",
            "model-agent-eval",
            "full-build",
        ],
    )
    return parser.parse_args()


# 功能：分发 runner 子命令。
def main() -> None:
    """命令入口。"""
    args = parse_args()
    if args.command == "write-spec":
        print(f"task spec written: {write_task_spec(args.root)}")
    elif args.command == "expand":
        print("\n".join(map(str, expand_seed_file(args.root, args.version))))
    elif args.command == "llm-generate":
        print("\n".join(map(str, llm_generate_file(args.root, args.version, args.variants_per_seed, args.no_llm))))
    elif args.command == "validate":
        print("\n".join(map(str, validate_candidate_file(args.root, args.version, args.use_llm_candidates))))
    elif args.command == "review":
        print("\n".join(map(str, review_filtered_file(args.root, args.version, args.sample_ratio, args.reviewer))))
    elif args.command == "release":
        print("\n".join(map(str, release_reviewed_file(args.root, args.version))))
    elif args.command == "judge":
        print("\n".join(map(str, judge_file(args.root, args.version, args.source, args.no_llm))))
    elif args.command == "stale":
        print("\n".join(map(str, stale_file(args.root, args.version))))
    elif args.command == "badcase":
        print("\n".join(map(str, badcase_file(args.root, args.version))))
    elif args.command == "cross-judge":
        print("\n".join(map(str, cross_judge_file(args.root, args.version, args.source, args.no_llm, args.limit))))
    elif args.command == "mbe-report":
        print("\n".join(map(str, mbe_report_file(args.root, args.version))))
    elif args.command == "agent-model-compare":
        print("\n".join(map(str, agent_model_compare_file(args.root, args.version))))
    elif args.command == "db-verify":
        print("\n".join(map(str, db_verify_file(args.root, args.version))))
    elif args.command == "compare-report":
        print(compare_report_file(args.root))
    elif args.command == "feedback":
        print("\n".join(map(str, feedback_file(args.root, args.version))))
    elif args.command == "ci":
        print("\n".join(map(str, ci_file(args.root, args.version, args.no_llm, args.limit or 5))))
    elif args.command == "cd":
        print("\n".join(map(str, cd_file(args.root, args.version))))
    elif args.command == "agent-report":
        print(agent_report_file(args.root))
    elif args.command == "completion-report":
        print("\n".join(map(str, completion_report_file(args.root, args.version))))
    elif args.command == "overview-report":
        print("\n".join(map(str, overview_report_file(args.root, args.version))))
    elif args.command == "review-dashboard":
        print("\n".join(map(str, review_dashboard_file(args.root, args.version))))
    elif args.command == "release-diff":
        print("\n".join(map(str, release_diff_file(args.root, args.version))))
    elif args.command == "replacement-plan":
        print("\n".join(map(str, replacement_plan_file(args.root, args.version))))
    elif args.command == "feedback-seed":
        print("\n".join(map(str, feedback_seed_file(args.root, args.version))))
    elif args.command == "model-agent-eval":
        print("\n".join(map(str, model_agent_eval_file(args.root, args.version, parse_model_indexes(args.model_indexes), args.limit, args.source, args.no_llm))))
    elif args.command == "full-build":
        print(full_build_file(args.root, args.no_llm, args.limit or 20, 5))


if __name__ == "__main__":
    main()
