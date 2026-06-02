"""LLM-assisted candidate generator for EvalForge.

优先使用 OpenAI-compatible LLM 生成语义改写、难度增强和对抗变体；
如果环境变量未配置或请求失败，则自动退化为确定性规则生成，保证流水线可运行。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

from pipeline.schema import CandidateCase, SeedCase, save_candidate_cases

ROOT_DIR = Path(__file__).resolve().parents[1]
RAG_SYS_DIR = ROOT_DIR / "RAG_Sys"
if str(RAG_SYS_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_SYS_DIR))

try:  # pragma: no cover - depends on local env vars
    from llm_client import LLMConfigError, chat_json
except Exception:  # pragma: no cover
    LLMConfigError = RuntimeError
    chat_json = None


VARIANT_SPECS = [
    ("semantic_rewrite", "请根据证据回答：{question}"),
    ("difficulty_hard", "在只依据证据的前提下，请分析并回答：{question}"),
    ("adversarial_boundary", "如果证据不足请说明不足；若证据充分，请回答：{question}"),
]


def _fallback_variants(seed: SeedCase) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, (variant, template) in enumerate(VARIANT_SPECS, start=1):
        difficulty = seed.difficulty
        if variant == "difficulty_hard" and seed.difficulty in {"easy", "medium"}:
            difficulty = "hard"
        if variant == "adversarial_boundary":
            difficulty = "adversarial"
        rows.append(
            {
                "question": template.format(question=seed.question),
                "answer": seed.answer,
                "evidence": list(seed.evidence),
                "difficulty": difficulty,
                "scenario": seed.scenario,
                "tags": list(seed.tags) + ["llm-fallback", variant],
                "variant": variant,
            }
        )
    return rows


def _llm_variants(seed: SeedCase, variants_per_seed: int) -> List[Dict[str, Any]]:
    if chat_json is None:
        raise LLMConfigError("llm_client unavailable")
    payload = {
        "case_id": seed.case_id,
        "question": seed.question,
        "answer": seed.answer,
        "evidence": seed.evidence,
        "difficulty": seed.difficulty,
        "scenario": seed.scenario,
        "tags": seed.tags,
        "variants_per_seed": variants_per_seed,
    }
    data = chat_json(
        [
            {"role": "system", "content": "你是评测集样本生成器。只输出 JSON，不输出解释。"},
            {
                "role": "user",
                "content": (
                    "基于种子样本生成候选评测题，要求语义一致、证据可支撑、答案可判定。"
                    "输出格式：{\"variants\":[{\"question\":...,\"answer\":...,\"evidence\":[...],"
                    "\"difficulty\":\"easy|medium|hard|adversarial\",\"scenario\":...,\"tags\":[...],\"variant\":...}]}。\n"
                    f"种子：{json.dumps(payload, ensure_ascii=False)}"
                ),
            },
        ],
        temperature=0.2,
        max_tokens=3000,
    )
    rows = data.get("variants", []) if isinstance(data, dict) else []
    return rows[:variants_per_seed]


def generate_candidates_from_seeds(
    seeds: Iterable[SeedCase],
    variants_per_seed: int = 3,
    prefer_llm: bool = True,
) -> List[CandidateCase]:
    candidates: List[CandidateCase] = []
    for seed in seeds:
        try:
            rows = _llm_variants(seed, variants_per_seed) if prefer_llm else _fallback_variants(seed)
            source = "llm-generator" if prefer_llm else "llm-generator-fallback"
        except Exception:
            rows = _fallback_variants(seed)
            source = "llm-generator-fallback"
        for idx, row in enumerate(rows[:variants_per_seed], start=1):
            candidates.append(
                CandidateCase(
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
            )
    return candidates


def generate_candidate_file(
    seeds: List[SeedCase],
    output_path: Path,
    variants_per_seed: int = 3,
    prefer_llm: bool = True,
) -> Dict[str, Any]:
    candidates = generate_candidates_from_seeds(seeds, variants_per_seed=variants_per_seed, prefer_llm=prefer_llm)
    save_candidate_cases(candidates, output_path)
    return {"seed_cases": len(seeds), "candidate_cases": len(candidates), "output_path": str(output_path)}
