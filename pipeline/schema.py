"""Shared schema and JSONL helpers for EvalForge pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class SeedCase:
    case_id: str
    question: str
    answer: str
    evidence: List[str]
    difficulty: str = "medium"
    scenario: str = "general"
    tags: List[str] = field(default_factory=list)
    source: str = "manual"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateCase:
    case_id: str
    parent_case_id: str
    question: str
    answer: str
    evidence: List[str]
    difficulty: str
    scenario: str
    tags: List[str] = field(default_factory=list)
    source: str = "generator"
    variant: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReviewedCase:
    case_id: str
    parent_case_id: str
    question: str
    answer: str
    evidence: List[str]
    difficulty: str
    scenario: str
    tags: List[str] = field(default_factory=list)
    review_status: str = "approved"
    reviewer: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_seed_cases(path: Path) -> List[SeedCase]:
    return [SeedCase(**item) for item in load_jsonl(path)]


def save_seed_cases(records: Iterable[SeedCase], path: Path) -> None:
    save_jsonl((item.to_dict() for item in records), path)


def save_candidate_cases(records: Iterable[CandidateCase], path: Path) -> None:
    save_jsonl((item.to_dict() for item in records), path)


def save_reviewed_cases(records: Iterable[ReviewedCase], path: Path) -> None:
    save_jsonl((item.to_dict() for item in records), path)
