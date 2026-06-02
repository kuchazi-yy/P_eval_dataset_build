"""最小 CI/CD 编排能力。"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


# 记录单个 CI 步骤结果。
def step_result(name: str, passed: bool, detail: str = "") -> Dict[str, Any]:
    return {"name": name, "passed": passed, "detail": detail}


# 运行 Python 语法检查。
def run_py_compile(root: Path) -> Dict[str, Any]:
    files = [str(path) for path in (root / "pipeline").glob("*.py")]
    proc = subprocess.run([sys.executable, "-m", "py_compile", *files], cwd=root, text=True, capture_output=True)
    detail = (proc.stdout + proc.stderr).strip()
    return step_result("py_compile", proc.returncode == 0, detail)


# 检查关键产物是否存在。
def check_required_files(root: Path) -> Dict[str, Any]:
    required = [
        root / "data" / "seed_cases.jsonl",
        root / "data" / "filtered_cases.jsonl",
        root / "MyData" / "webfaq_500_test_gold_top3_results.jsonl",
        root / "MyData" / "webfaq_500_test_hard_neg2000_top3_results.jsonl",
    ]
    missing = [str(path) for path in required if not path.exists()]
    return step_result("required_files", not missing, "missing=" + json.dumps(missing, ensure_ascii=False))


# 根据报告阈值执行质量门禁。
def quality_gate(cross_report: Dict[str, Any], db_report: Dict[str, Any]) -> Dict[str, Any]:
    cross_summary = cross_report.get("summary", {})
    db_summary = db_report.get("summary", {})
    dispute_rate = float(cross_summary.get("dispute_rate", 1.0))
    db_pass_rate = float(db_summary.get("pass_rate", 0.0))
    passed = dispute_rate <= 0.8 and db_pass_rate >= 1.0
    return step_result("quality_gate", passed, f"dispute_rate={dispute_rate}, db_pass_rate={db_pass_rate}")


# 汇总 CI/CD 执行报告。
def build_ci_report(root: Path, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    passed = sum(1 for item in steps if item.get("passed"))
    return {
        "stage": "P0-ci-cd-smoke",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {"steps": len(steps), "passed": passed, "failed": len(steps) - passed, "success": passed == len(steps)},
        "steps": steps,
        "root": str(root),
    }


# 保存 CI/CD 报告。
def save_ci_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
