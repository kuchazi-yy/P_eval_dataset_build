"""P0/P1 completion summary for EvalForge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.schema import load_jsonl


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


# 功能：读取 JSONL 数量。
def count_jsonl(path: Path) -> int:
    return len(load_jsonl(path)) if path.exists() else 0


# 功能：计算 RAG benchmark 的 Hit 和 MRR。
def rag_metrics(path: Path) -> Dict[str, Any]:
    rows = load_jsonl(path) if path.exists() else []
    total = len(rows)
    hit = sum(1 for row in rows if row.get("hit"))
    mrr = sum(float(row.get("mrr_contribution", 0.0) or 0.0) for row in rows)
    return {
        "path": str(path),
        "total": total,
        "hit_at_3": round(hit / total, 4) if total else 0.0,
        "mrr_at_3": round(mrr / total, 4) if total else 0.0,
    }


# 功能：按完成标准生成单条完成状态。
def status_item(priority: str, name: str, passed: bool, evidence: Dict[str, Any]) -> Dict[str, Any]:
    return {"priority": priority, "name": name, "status": "done" if passed else "pending", "evidence": evidence}


# 功能：汇总 P0/P1 完成态和关键证据。
def build_completion_report(root: Path) -> Dict[str, Any]:
    data = root / "data"
    reports = root / "reports"
    mydata = root / "MyData"

    task_spec = load_json(data / "task_spec.json")
    quality = load_json(reports / "quality_report.json")
    db_report = load_json(reports / "db_verify_report.json")
    ci_report = load_json(reports / "ci_report.json")
    cross = load_json(reports / "cross_judge_report.json")
    feedback = load_json(reports / "feedback_report.json")
    mbe = load_json(reports / "mbe_report.json")
    agent_compare = load_json(reports / "agent_model_compare.json")

    gold_metrics = rag_metrics(mydata / "webfaq_500_test_gold_top3_results.jsonl")
    hard_metrics = rag_metrics(mydata / "webfaq_500_test_hard_neg2000_top3_results.jsonl")

    items: List[Dict[str, Any]] = [
        status_item(
            "P0",
            "任务规格与场景覆盖矩阵固化",
            bool(task_spec.get("field_dictionary") and task_spec.get("scenario_coverage")),
            {"task_spec": str(data / "task_spec.json")},
        ),
        status_item(
            "P0",
            "500/2000 full-build 与实验结论固化",
            gold_metrics["total"] >= 500 and hard_metrics["total"] >= 500,
            {"gold": gold_metrics, "hard_negative": hard_metrics},
        ),
        status_item(
            "P0",
            "自动化质量验证与清洗门禁",
            float(quality.get("summary", {}).get("acceptance_rate", 0.0) or 0.0) > 0,
            quality.get("summary", {}),
        ),
        status_item(
            "P0",
            "人工复核与版本基线发布闭环",
            count_jsonl(data / "reviewed_cases.jsonl") > 0 and (data / "releases" / "v1.1" / "release_cases.jsonl").exists(),
            {"reviewed_cases": count_jsonl(data / "reviewed_cases.jsonl"), "release_v1_1": str(data / "releases" / "v1.1")},
        ),
        status_item(
            "P0",
            "CI/CD 与数据库复检展示固化",
            ci_report.get("summary", {}).get("success") is True and float(db_report.get("summary", {}).get("pass_rate", 0.0) or 0.0) == 1.0,
            {"ci": ci_report.get("summary", {}), "db": db_report.get("summary", {})},
        ),
        status_item(
            "P1",
            "LLM 生成模板与 AI/人工用例对照",
            count_jsonl(data / "candidate_cases_llm.jsonl") > 0 and (reports / "multi_experiment_compare.html").exists(),
            {"llm_candidates": count_jsonl(data / "candidate_cases_llm.jsonl"), "compare_report": str(reports / "multi_experiment_compare.html")},
        ),
        status_item(
            "P1",
            "多模型 Judge Agent 扩大样本量",
            int(cross.get("summary", {}).get("judged_cases", 0) or 0) > 0 and len(cross.get("models", [])) >= 3,
            {"cross_judge": cross.get("summary", {}), "models": cross.get("models", [])},
        ),
        status_item(
            "P1",
            "LLM 多维评估与 MBE 指标",
            int(mbe.get("summary", {}).get("total_cases", 0) or 0) > 0,
            mbe.get("summary", {}),
        ),
        status_item(
            "P1",
            "失效检测与增量替换机制",
            (reports / "stale_report.json").exists(),
            load_json(reports / "stale_report.json").get("summary", {}),
        ),
        status_item(
            "P1",
            "Badcase 分类与动态回流扩充",
            int(feedback.get("summary", {}).get("feedback_candidates", 0) or 0) > 0,
            feedback.get("summary", {}),
        ),
        status_item(
            "P1",
            "至少 2 个公开 Agent 实测评估",
            int(agent_compare.get("summary", {}).get("agents", 0) or 0) >= 2,
            agent_compare.get("summary", {}),
        ),
    ]

    done = sum(1 for item in items if item["status"] == "done")
    return {
        "stage": "P0-P1-completion-summary",
        "summary": {"items": len(items), "done": done, "pending": len(items) - done, "completion_rate": round(done / len(items), 4) if items else 0.0},
        "items": items,
    }


# 功能：保存 P0/P1 完成态报告。
def save_completion_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
