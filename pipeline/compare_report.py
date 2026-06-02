"""生成 AI/人工样本与 RAG 多实验对比报告。"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.schema import load_jsonl


# 计算 JSONL 样本数量。
def count_jsonl(path: Path) -> int:
    return len(load_jsonl(path)) if path.exists() else 0


# 读取 RAG benchmark 指标。
def read_rag_metrics(path: Path) -> Dict[str, Any]:
    rows = load_jsonl(path) if path.exists() else []
    total = len(rows)
    hit = sum(1 for item in rows if item.get("hit"))
    mrr = sum(float(item.get("mrr_contribution", 0.0) or 0.0) for item in rows)
    return {
        "path": str(path),
        "total": total,
        "hit_rate": round(hit / total, 4) if total else 0.0,
        "mrr": round(mrr / total, 4) if total else 0.0,
    }


# 构建 AI 生成和人工样本的转化漏斗。
def build_generation_compare(root: Path) -> Dict[str, Any]:
    seed = root / "data" / "seed_cases.jsonl"
    candidate = root / "data" / "candidate_cases.jsonl"
    llm_candidate = root / "data" / "candidate_cases_llm.jsonl"
    filtered = root / "data" / "filtered_cases.jsonl"
    reviewed = root / "data" / "reviewed_cases.jsonl"
    return {
        "manual_seed_cases": count_jsonl(seed),
        "rule_candidate_cases": count_jsonl(candidate),
        "llm_candidate_cases": count_jsonl(llm_candidate),
        "filtered_cases": count_jsonl(filtered),
        "reviewed_cases": count_jsonl(reviewed),
    }


# 构建多实验 RAG 对比数据。
def build_rag_compare(root: Path) -> List[Dict[str, Any]]:
    return [
        read_rag_metrics(root / "MyData" / "webfaq_500_test_gold_top3_results.jsonl"),
        read_rag_metrics(root / "MyData" / "webfaq_500_test_hard_neg2000_top3_results.jsonl"),
    ]


# HTML 转义。
def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


# 生成简洁 HTML 表格。
def build_compare_html(generation: Dict[str, Any], rag_rows: List[Dict[str, Any]]) -> str:
    gen_rows = "\n".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in generation.items())
    rag_html = "\n".join(
        f"<tr><td>{esc(row['path'])}</td><td>{row['total']}</td><td>{row['hit_rate']:.4f}</td><td>{row['mrr']:.4f}</td></tr>"
        for row in rag_rows
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>EvalForge 多实验对比报告</title>
<style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1080px;margin:32px auto;line-height:1.7;color:#172033}}table{{border-collapse:collapse;width:100%;margin:12px 0 24px}}td,th{{border:1px solid #d8e0ea;padding:8px;text-align:left}}th{{background:#eef4f8}}.note{{border-left:4px solid #0f766e;background:#e7f6f3;padding:10px 12px}}</style>
</head><body>
<h1>EvalForge 多实验对比报告</h1>
<p class="note">用于汇报 P0：AI/人工样本转化漏斗，以及 gold-only 与 hard-negative RAG benchmark 指标对比。</p>
<h2>一、AI 生成用例 vs 人工种子用例</h2>
<table><tr><th>指标</th><th>数量</th></tr>{gen_rows}</table>
<h2>二、RAG 多实验对比</h2>
<table><tr><th>结果文件</th><th>样本数</th><th>Hit@K</th><th>MRR</th></tr>{rag_html}</table>
</body></html>"""


# 保存多实验对比报告。
def save_compare_report(root: Path, output_path: Path) -> Dict[str, Any]:
    generation = build_generation_compare(root)
    rag_rows = build_rag_compare(root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_compare_html(generation, rag_rows), encoding="utf-8")
    return {"stage": "P0-compare-report", "output_path": str(output_path), "generation": generation, "rag": rag_rows}
