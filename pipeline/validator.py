"""Rule-based quality validator for EvalForge candidate cases.

P1目标：先建立可解释、可追踪的规则质检闭环，把 candidate_cases.jsonl
筛成 filtered_cases.jsonl，并为人工复核提供 reject / warning 原因。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Tuple

REQUIRED_FIELDS = [
    "case_id",
    "parent_case_id",
    "question",
    "answer",
    "evidence",
    "difficulty",
    "scenario",
]

VALID_DIFFICULTIES = {"easy", "medium", "hard", "adversarial"}
AMBIGUOUS_PATTERNS = [
    r"随便",
    r"都可以",
    r"你觉得",
    r"看情况",
    r"自行发挥",
    r"不限",
]


@dataclass
class ValidationResult:
    case_id: str
    status: str
    score: float
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "status": self.status,
            "score": round(self.score, 4),
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": self.checks,
        }


def normalize_question(question: str) -> str:
    """归一化问题文本，用于粗粒度去重。"""
    text = re.sub(r"\s+", "", question.lower())
    text = re.sub(r"[，。！？；：,.!?;:\"'“”‘’（）()【】\[\]]", "", text)
    # 去掉模板扩展常见前缀，避免模板壳造成伪多样性。
    prefixes = [
        "请根据证据回答",
        "结合给定上下文回答以下问题",
        "针对下面的问题请给出最准确的答案",
    ]
    for prefix in prefixes:
        text = text.replace(prefix, "")
    return text


def fingerprint_question(question: str) -> str:
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()[:16]


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_case(record: Dict[str, Any], seen_case_ids: set[str], seen_questions: set[str]) -> Tuple[ValidationResult, Dict[str, Any] | None]:
    case_id = str(record.get("case_id", "")).strip() or "<missing-case-id>"
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {}

    missing_fields = [field for field in REQUIRED_FIELDS if field not in record]
    checks["required_fields"] = not missing_fields
    if missing_fields:
        errors.append("missing_fields:" + ",".join(missing_fields))

    if case_id in seen_case_ids:
        errors.append("duplicate_case_id")
        checks["unique_case_id"] = False
    else:
        checks["unique_case_id"] = True
        seen_case_ids.add(case_id)

    question = str(record.get("question", "")).strip()
    answer = str(record.get("answer", "")).strip()
    evidence = record.get("evidence", [])
    difficulty = str(record.get("difficulty", "")).strip()
    scenario = str(record.get("scenario", "")).strip()

    checks["question_non_empty"] = _non_empty_string(question)
    if not checks["question_non_empty"]:
        errors.append("empty_question")

    checks["answer_non_empty"] = _non_empty_string(answer)
    if not checks["answer_non_empty"]:
        errors.append("empty_answer")

    checks["evidence_non_empty_list"] = isinstance(evidence, list) and any(str(item).strip() for item in evidence)
    if not checks["evidence_non_empty_list"]:
        errors.append("missing_evidence")

    checks["difficulty_valid"] = difficulty in VALID_DIFFICULTIES
    if not checks["difficulty_valid"]:
        warnings.append(f"unknown_difficulty:{difficulty}")

    checks["scenario_non_empty"] = _non_empty_string(scenario)
    if not checks["scenario_non_empty"]:
        warnings.append("empty_scenario")

    checks["question_length_ok"] = 8 <= len(question) <= 300
    if not checks["question_length_ok"]:
        warnings.append(f"question_length_out_of_range:{len(question)}")

    checks["answer_length_ok"] = 4 <= len(answer) <= 500
    if not checks["answer_length_ok"]:
        warnings.append(f"answer_length_out_of_range:{len(answer)}")

    ambiguous_hits = [pattern for pattern in AMBIGUOUS_PATTERNS if re.search(pattern, question)]
    checks["no_ambiguous_pattern"] = not ambiguous_hits
    if ambiguous_hits:
        errors.append("ambiguous_question:" + ",".join(ambiguous_hits))

    question_fp = fingerprint_question(question)
    if question_fp in seen_questions:
        errors.append("duplicate_or_near_duplicate_question")
        checks["unique_question"] = False
    else:
        seen_questions.add(question_fp)
        checks["unique_question"] = True

    checks["answer_not_in_question_only"] = bool(answer and answer not in question)
    if not checks["answer_not_in_question_only"]:
        warnings.append("answer_may_be_leaked_in_question")

    passed_hard_checks = all(
        checks.get(key, False)
        for key in [
            "required_fields",
            "unique_case_id",
            "question_non_empty",
            "answer_non_empty",
            "evidence_non_empty_list",
            "no_ambiguous_pattern",
            "unique_question",
        ]
    )

    score = 1.0
    score -= 0.25 * len(errors)
    score -= 0.08 * len(warnings)
    score = max(score, 0.0)
    status = "accepted" if passed_hard_checks and score >= 0.7 else "rejected"

    result = ValidationResult(case_id=case_id, status=status, score=score, errors=errors, warnings=warnings, checks=checks)
    enriched = dict(record)
    enriched["quality"] = result.to_dict()
    enriched["question_fingerprint"] = question_fp
    return result, enriched if status == "accepted" else None


def validate_records(records: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    accepted: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    seen_questions: set[str] = set()
    for record in records:
        result, enriched = validate_case(record, seen_case_ids=seen_case_ids, seen_questions=seen_questions)
        results.append(result.to_dict())
        if enriched is not None:
            accepted.append(enriched)
    return accepted, results
