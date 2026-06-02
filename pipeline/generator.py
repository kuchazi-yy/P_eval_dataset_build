"""Minimal seed expander for P0 of EvalForge."""

from __future__ import annotations

from typing import Iterable, List

from pipeline.schema import CandidateCase, SeedCase


QUESTION_TEMPLATES = [
    "请根据证据回答：{question}",
    "结合给定上下文，回答以下问题：{question}",
    "针对下面的问题，请给出最准确的答案：{question}",
]


def expand_seed_case(seed: SeedCase) -> List[CandidateCase]:
    candidates: List[CandidateCase] = []
    for idx, template in enumerate(QUESTION_TEMPLATES, start=1):
        candidates.append(
            CandidateCase(
                case_id=f"{seed.case_id}-cand-{idx}",
                parent_case_id=seed.case_id,
                question=template.format(question=seed.question),
                answer=seed.answer,
                evidence=list(seed.evidence),
                difficulty=seed.difficulty,
                scenario=seed.scenario,
                tags=list(seed.tags) + [f"variant-{idx}"],
                source="seed-expansion",
                variant=f"template_{idx}",
            )
        )
    return candidates


def expand_seeds(seeds: Iterable[SeedCase]) -> List[CandidateCase]:
    expanded: List[CandidateCase] = []
    for seed in seeds:
        expanded.extend(expand_seed_case(seed))
    return expanded
