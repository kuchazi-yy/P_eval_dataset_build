from pipeline.feedback_seed import build_seed_rows
from pipeline.model_agent_eval import score_answer
from pipeline.replacement_plan import upgrade_difficulty


# 功能：验证 feedback candidate 能转换为下一轮 seed。
def test_feedback_candidate_to_seed():
    rows = build_seed_rows(
        [
            {
                "case_id": "rag-feedback-1",
                "question": "如何查询订单状态？",
                "answer": "进入订单详情页查看。",
                "difficulty": "hard",
                "badcase_type": "rag_rank_drop",
                "tags": ["rag-badcase-feedback"],
            }
        ]
    )

    assert rows[0]["case_id"] == "seed-from-rag-feedback-1"
    assert "feedback-seed" in rows[0]["tags"]
    assert "rag_rank_drop" in rows[0]["tags"]


# 功能：验证 stale replacement 难度提升逻辑。
def test_upgrade_difficulty():
    assert upgrade_difficulty("easy") == "medium"
    assert upgrade_difficulty("medium") == "hard"
    assert upgrade_difficulty("hard") == "adversarial"
    assert upgrade_difficulty("adversarial") == "adversarial"


# 功能：验证模型答案粗粒度打分。
def test_score_answer_contains_gold():
    assert score_answer("答案是进入订单详情页查看", "进入订单详情页查看") == 1.0
    assert score_answer("", "进入订单详情页查看") == 0.0
