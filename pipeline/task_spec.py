"""ByteDance_EvalForge P0 task specification.

This module keeps the minimum benchmark-production specification in code so it can
be reused by the generator, validator, and manifest builder.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List


@dataclass(frozen=True)
class TaskSpec:
    task_name: str
    domain: str
    input_format: str
    output_format: str
    field_dictionary: Dict[str, str]
    scenario_coverage: Dict[str, List[str]]
    difficulty_definitions: Dict[str, str]
    judge_criteria: List[str]
    difficulty_levels: List[str]
    rejected_cases: List[str]

    # 功能：把任务规格转换为可写入 JSON 的字典。
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# 功能：返回知识检索评测集生产线的默认任务规格。
def default_task_spec() -> TaskSpec:
    return TaskSpec(
        task_name="EvalForge Benchmark Production",
        domain="knowledge_retrieval_and_agent_evaluation",
        input_format="question + evidence context",
        output_format="answer + metadata",
        field_dictionary={
            "case_id": "样本唯一标识，用于版本追溯、复核和回流。",
            "parent_case_id": "候选样本来源种子或上游样本标识。",
            "question": "用户问题或 Agent 评测输入。",
            "answer": "可判定的标准答案或期望输出。",
            "evidence": "支撑答案的证据片段或知识来源。",
            "difficulty": "样本难度，取 easy / medium / hard / adversarial。",
            "scenario": "样本所属场景，用于覆盖率统计。",
            "tags": "样本标签，用于过滤、报告和回流分类。",
            "source": "样本来源，如 manual、llm-generator、rag-feedback。",
        },
        scenario_coverage={
            "normal": ["基础知识问答", "证据可直接支持答案"],
            "boundary": ["答案需要限定条件", "证据不足时需要识别不可判定"],
            "adversarial": ["近似问题干扰", "hard negative 检索干扰", "题目歧义风险"],
            "maintenance": ["stale case", "badcase feedback", "MBE 高估或低估样本"],
        },
        difficulty_definitions={
            "easy": "证据直接命中，答案短且唯一。",
            "medium": "需要从证据中抽取或轻度归纳。",
            "hard": "存在相似证据或排序干扰，需要更强检索和判定能力。",
            "adversarial": "包含边界条件、歧义风险或 hard negative 干扰。",
        },
        judge_criteria=[
            "question is unambiguous",
            "answer is judgeable or evidence-backed",
            "evidence supports the answer",
            "sample belongs to the target scenario",
        ],
        difficulty_levels=["easy", "medium", "hard", "adversarial"],
        rejected_cases=[
            "duplicate",
            "ambiguous",
            "unanswerable",
            "missing evidence",
            "format broken",
        ],
    )
