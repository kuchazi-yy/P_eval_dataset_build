"""生成 gold-only 与 hard-negative RAG benchmark 对比报告。"""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = ROOT / "MyData" / "webfaq_500_test_gold_top3_results.jsonl"
HARD_PATH = ROOT / "MyData" / "webfaq_500_test_hard_neg2000_top3_results.jsonl"
CORPUS_PATH = ROOT / "MyData" / "webfaq_500_corpus_with_2000_hard_negatives.jsonl"
OUT_PATH = ROOT / "reports" / "rag_compare_gold_vs_hardneg2000.html"


# 读取 JSONL 文件。
def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            print(f"skip invalid jsonl line: {path}:{line_no}: {exc}")
    return rows


# 修复历史结果文件中可能存在的 mojibake，仅用于报告展示，不改原始数据。
def fix_mojibake(value: object) -> str:
    text = "" if value is None else str(value)
    if any(token in text for token in ("Ã", "å", "æ", "ç", "è", "é", "ï¼")):
        try:
            fixed = text.encode("latin1").decode("utf-8")
            old_cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in text)
            new_cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in fixed)
            if new_cjk > old_cjk:
                return fixed
        except Exception:
            return text
    return text


# HTML 转义。
def esc(value: object) -> str:
    return html.escape(fix_mojibake(value), quote=True)


# 计算 gold 文档在 top-k 中的排名。
def gold_rank(row: dict) -> int | None:
    gold_ids = {str(item) for item in row.get("gold_doc_ids", [])}
    for idx, doc_id in enumerate(row.get("retrieved_doc_ids", []), 1):
        if str(doc_id) in gold_ids:
            return idx
    return None


# 计算 Hit 与 MRR 指标。
def metric(rows: list[dict]) -> dict:
    total = len(rows)
    hit = sum(1 for row in rows if row.get("hit")) / total if total else 0.0
    mrr = sum(float(row.get("mrr_contribution") or 0.0) for row in rows) / total if total else 0.0
    ranks = Counter(gold_rank(row) or "miss" for row in rows)
    return {"total": total, "hit": hit, "mrr": mrr, "ranks": ranks}


# 格式化浮点指标。
def fmt(value: float) -> str:
    return f"{value:.4f}"


# 格式化排名。
def rank_text(value: int | None) -> str:
    return "未命中" if value is None else f"第 {value} 名"


# 展示 top-3 召回细节。
def chunk_brief(row: dict, label_by_doc: dict[str, str], neg_type_by_doc: dict[str, str]) -> str:
    items = []
    for chunk in (row.get("retrieved_chunks") or [])[:3]:
        doc_id = str(chunk.get("doc_id"))
        source = label_by_doc.get(doc_id, "-")
        neg_type = neg_type_by_doc.get(doc_id, "")
        label = source
        if neg_type:
            label += f"/{neg_type}"
        items.append(
            f"doc={esc(doc_id)} ({esc(label)}), "
            f"emb={esc(chunk.get('embedding_rank'))}, "
            f"bm25={esc(chunk.get('bm25_rank'))}, "
            f"rrf={float(chunk.get('rrf_score') or 0):.5f}, "
            f"rerank={esc(chunk.get('rerank_rank'))}"
        )
    return "<br>".join(items)


# 生成样本明细表格行。
def case_rows(
    cases: list[dict],
    label_by_doc: dict[str, str],
    neg_type_by_doc: dict[str, str],
    limit: int = 20,
    include_neg: bool = False,
) -> str:
    rows = []
    for idx, item in enumerate(cases[:limit], 1):
        hard = item["hard"]
        gold = item["gold"]
        neg = ", ".join(item.get("neg_docs", [])) if include_neg else ""
        detail = esc(neg) if include_neg else chunk_brief(hard, label_by_doc, neg_type_by_doc)
        rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td>{esc(hard.get('sample_id'))}</td>"
            f"<td>{esc(hard.get('query_id'))}</td>"
            f"<td>{esc(hard.get('question'))}</td>"
            f"<td>{esc(hard.get('gold_doc_ids'))}</td>"
            f"<td>{rank_text(item.get('gold_rank'))}</td>"
            f"<td>{rank_text(item.get('hard_rank'))}</td>"
            f"<td>{esc(gold.get('retrieved_doc_ids'))}<br><span class=\"muted\">gold-only</span></td>"
            f"<td>{esc(hard.get('retrieved_doc_ids'))}<br><span class=\"muted\">hard-neg2000</span></td>"
            f"<td>{detail}</td>"
            "</tr>"
        )
    if not rows:
        return '<tr><td colspan="10" class="muted">无样本。</td></tr>'
    return "\n".join(rows)


# 主入口。
def main() -> None:
    gold_rows = load_jsonl(GOLD_PATH)
    hard_rows = load_jsonl(HARD_PATH)
    corpus_rows = load_jsonl(CORPUS_PATH)
    if len(gold_rows) != len(hard_rows):
        raise RuntimeError(f"结果行数不一致: gold={len(gold_rows)}, hard={len(hard_rows)}")

    label_by_doc = {str(row.get("_id")): row.get("source_label", "") for row in corpus_rows}
    neg_type_by_doc = {str(row.get("_id")): row.get("negative_type", "") for row in corpus_rows}
    gold_metric = metric(gold_rows)
    hard_metric = metric(hard_rows)

    rank_changes = []
    rank_drops = []
    negative_top3_cases = []
    miss_cases = []
    for gold, hard in zip(gold_rows, hard_rows):
        gr = gold_rank(gold)
        hr = gold_rank(hard)
        if gr != hr:
            item = {"gold": gold, "hard": hard, "gold_rank": gr, "hard_rank": hr}
            rank_changes.append(item)
            if hr is None or (gr is not None and hr > gr):
                rank_drops.append(item)

        hard_retrieved = [str(doc_id) for doc_id in hard.get("retrieved_doc_ids", [])]
        neg_docs = [doc_id for doc_id in hard_retrieved if label_by_doc.get(doc_id) == "negative"]
        if neg_docs:
            negative_top3_cases.append({"gold": gold, "hard": hard, "gold_rank": gr, "hard_rank": hr, "neg_docs": neg_docs})
        if not hard.get("hit"):
            miss_cases.append({"gold": gold, "hard": hard, "gold_rank": gr, "hard_rank": hr})

    rank_rows_html = "\n".join(
        f"<tr><td>{'未命中' if rank == 'miss' else f'第 {rank} 名'}</td>"
        f"<td>{gold_metric['ranks'].get(rank, 0)}</td>"
        f"<td>{hard_metric['ranks'].get(rank, 0)}</td>"
        f"<td>{hard_metric['ranks'].get(rank, 0) - gold_metric['ranks'].get(rank, 0):+d}</td></tr>"
        for rank in [1, 2, 3, "miss"]
    )

    gold_doc_count = sum(1 for row in corpus_rows if row.get("source_label") == "gold")
    negative_doc_count = sum(1 for row in corpus_rows if row.get("source_label") == "negative")
    mrr_delta = hard_metric["mrr"] - gold_metric["mrr"]

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RAG 对比报告：Gold-only vs Hard-Negative 2000</title>
  <style>
    :root {{ color-scheme: light; --bg: #f6f8fb; --paper: #ffffff; --text: #172033; --muted: #5d6b82; --line: #d9e1ec; --head: #eef4f8; --accent: #0f766e; --accent-soft: #e7f6f3; --warn: #92400e; --warn-soft: #fff7ed; --bad: #b91c1c; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--text); font-family: Arial, "Microsoft YaHei", sans-serif; line-height: 1.7; }}
    main {{ width: min(1240px, calc(100% - 32px)); margin: 30px auto 56px; }}
    .hero, section {{ background: var(--paper); border: 1px solid var(--line); border-radius: 8px; }}
    .hero {{ padding: 28px 30px; margin-bottom: 16px; }}
    h1 {{ margin: 0 0 10px; font-size: 30px; line-height: 1.3; }}
    h2 {{ margin: 0 0 14px; font-size: 22px; }}
    p {{ margin: 8px 0; }}
    section {{ padding: 24px; margin-top: 16px; }}
    .muted {{ color: var(--muted); }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }}
    .metric {{ border: 1px solid var(--line); border-radius: 8px; padding: 14px; background: #fbfdff; }}
    .metric strong {{ display: block; font-size: 24px; line-height: 1.2; }}
    .metric span {{ display: block; margin-top: 6px; color: var(--muted); font-size: 13px; }}
    .down {{ color: var(--bad); }} .ok {{ color: var(--accent); }}
    .note {{ border-left: 4px solid var(--accent); background: var(--accent-soft); padding: 12px 14px; margin: 14px 0; }}
    .warn {{ border-left: 4px solid var(--warn); background: var(--warn-soft); padding: 12px 14px; margin: 14px 0; }}
    table {{ width: 100%; border-collapse: collapse; table-layout: fixed; margin-top: 12px; font-size: 14px; }}
    th, td {{ border: 1px solid var(--line); padding: 10px; vertical-align: top; text-align: left; word-break: break-word; }}
    th {{ background: var(--head); font-weight: 700; }}
    code {{ background: #eef2f7; border-radius: 4px; padding: 2px 5px; font-family: Consolas, "SFMono-Regular", Menlo, monospace; font-size: 0.92em; }}
    ul {{ margin: 8px 0 8px 22px; padding: 0; }} li {{ margin: 4px 0; }}
    @media (max-width: 980px) {{ main {{ width: min(100% - 20px, 1240px); margin-top: 16px; }} .hero, section {{ padding: 18px; }} .summary-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} table {{ table-layout: auto; font-size: 13px; }} }}
    @media (max-width: 620px) {{ .summary-grid {{ grid-template-columns: 1fr; }} h1 {{ font-size: 24px; }} }}
  </style>
</head>
<body>
<main>
  <article class="hero">
    <h1>RAG 对比报告：Gold-only vs Hard-Negative 2000</h1>
    <p class="muted">评测对象：同一批 500 条 WebFAQ 知识检索问题；对比 500 gold-only 知识库与 500 gold + 2000 hard negative 增强知识库。</p>
    <p>报告目标：验证加入 hard negative 后，RAG 检索系统是否仍能召回正确文档，以及正确文档排序是否受到干扰。</p>
  </article>

  <section>
    <h2>一、核心结论</h2>
    <div class="summary-grid">
      <div class="metric"><strong>{gold_metric['total']}</strong><span>评测样本数</span></div>
      <div class="metric"><strong>{gold_doc_count} + {negative_doc_count}</strong><span>hard-neg2000 知识库：gold docs + hard negatives</span></div>
      <div class="metric"><strong class="ok">{fmt(hard_metric['hit'])}</strong><span>hard-neg2000 Hit@3</span></div>
      <div class="metric"><strong class="down">{fmt(mrr_delta)}</strong><span>MRR@3 变化：{fmt(gold_metric['mrr'])} → {fmt(hard_metric['mrr'])}</span></div>
    </div>
    <div class="note">加入 2000 条 hard negative 后，Hit@3 为 {fmt(hard_metric['hit'])}；MRR@3 从 {fmt(gold_metric['mrr'])} 变为 {fmt(hard_metric['mrr'])}，说明负例对召回和排序产生了可观测影响。</div>
  </section>

  <section>
    <h2>二、指标对比</h2>
    <table>
      <thead><tr><th>实验版本</th><th>知识库构成</th><th>样本数</th><th>Hit@3</th><th>MRR@3</th><th>结果文件</th></tr></thead>
      <tbody>
        <tr><td>gold-only</td><td>500 gold docs</td><td>{gold_metric['total']}</td><td>{fmt(gold_metric['hit'])}</td><td>{fmt(gold_metric['mrr'])}</td><td><code>MyData/webfaq_500_test_gold_top3_results.jsonl</code></td></tr>
        <tr><td>hard-neg2000</td><td>500 gold docs + 2000 hard negatives</td><td>{hard_metric['total']}</td><td>{fmt(hard_metric['hit'])}</td><td>{fmt(hard_metric['mrr'])}</td><td><code>MyData/webfaq_500_test_hard_neg2000_top3_results.jsonl</code></td></tr>
        <tr><td>差异</td><td>-</td><td>{hard_metric['total'] - gold_metric['total']:+d}</td><td>{fmt(hard_metric['hit'] - gold_metric['hit'])}</td><td class="down">{fmt(mrr_delta)}</td><td>-</td></tr>
      </tbody>
    </table>
  </section>

  <section>
    <h2>三、正确文档排名分布</h2>
    <table>
      <thead><tr><th>正确文档排名</th><th>gold-only 样本数</th><th>hard-neg2000 样本数</th><th>变化</th></tr></thead>
      <tbody>{rank_rows_html}</tbody>
    </table>
    <div class="warn">排名分布比 Hit@3 更能反映难度变化。Hit@3 没有下降，表示召回仍稳定；第 1 名数量下降或第 2/3 名数量上升，表示 hard negative 对排序产生干扰。</div>
  </section>

  <section>
    <h2>四、排名发生变化的样本</h2>
    <p class="muted">共 {len(rank_changes)} 条样本的正确文档排名发生变化，其中 {len(rank_drops)} 条属于排名下降或未命中。下表展示前 20 条。</p>
    <table>
      <thead><tr><th style="width:4%">#</th><th style="width:7%">sample</th><th style="width:7%">query</th><th style="width:22%">问题</th><th style="width:10%">gold_doc_ids</th><th style="width:8%">原排名</th><th style="width:8%">加入负例后</th><th style="width:12%">gold-only top3</th><th style="width:12%">hard-neg2000 top3</th><th style="width:10%">召回细节</th></tr></thead>
      <tbody>{case_rows(rank_changes, label_by_doc, neg_type_by_doc, 20)}</tbody>
    </table>
  </section>

  <section>
    <h2>五、hard negative 进入 top-3 的样本</h2>
    <p class="muted">共 {len(negative_top3_cases)} 条样本的 top-3 中出现 hard negative 文档。它们是后续 badcase 分析和 hard negative 挖掘优化的重点。</p>
    <table>
      <thead><tr><th style="width:4%">#</th><th style="width:7%">sample</th><th style="width:7%">query</th><th style="width:22%">问题</th><th style="width:10%">gold_doc_ids</th><th style="width:8%">原排名</th><th style="width:8%">加入负例后</th><th style="width:12%">gold-only top3</th><th style="width:12%">hard-neg2000 top3</th><th style="width:10%">进入 top-3 的负例</th></tr></thead>
      <tbody>{case_rows(negative_top3_cases, label_by_doc, neg_type_by_doc, 20, True)}</tbody>
    </table>
  </section>

  <section>
    <h2>六、未命中样本</h2>
    <p class="muted">hard-neg2000 版本未命中样本数：{len(miss_cases)}。</p>
    <table>
      <thead><tr><th style="width:4%">#</th><th style="width:7%">sample</th><th style="width:7%">query</th><th style="width:22%">问题</th><th style="width:10%">gold_doc_ids</th><th style="width:8%">原排名</th><th style="width:8%">加入负例后</th><th style="width:12%">gold-only top3</th><th style="width:12%">hard-neg2000 top3</th><th style="width:10%">召回细节</th></tr></thead>
      <tbody>{case_rows(miss_cases, label_by_doc, neg_type_by_doc, 20)}</tbody>
    </table>
  </section>

  <section>
    <h2>七、可汇报结论与下一步</h2>
    <ul>
      <li>已构建更接近真实检索环境的增强知识库：500 条 gold 文档 + 2000 条 hard negative 文档。</li>
      <li>同一批 500 条评测问题在两个知识库版本上对比 Hit@3 和 MRR@3，用于观察负例对召回和排序的影响。</li>
      <li>MRR@3 从 {fmt(gold_metric['mrr'])} 变为 {fmt(hard_metric['mrr'])}，说明 hard negative 对排序质量产生可观测影响。</li>
      <li>下一步建议做“RAG 自挖 hard negative”：从全量 PaDaS 中用当前检索系统挖掘高排名非 gold 文档，比字符相似 hard negative 更能暴露真实检索缺陷。</li>
      <li>建议把排名下降样本和 hard negative 进入 top-3 的样本回流到 seed/candidate 生成流程，形成评测集自动更新闭环。</li>
    </ul>
  </section>
</main>
</body>
</html>
"""

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html_doc, encoding="utf-8")
    print(OUT_PATH)
    print(
        json.dumps(
            {
                "gold_hit3": gold_metric["hit"],
                "gold_mrr3": gold_metric["mrr"],
                "hard_hit3": hard_metric["hit"],
                "hard_mrr3": hard_metric["mrr"],
                "rank_changes": len(rank_changes),
                "rank_drops": len(rank_drops),
                "negative_top3_cases": len(negative_top3_cases),
                "miss_cases": len(miss_cases),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
