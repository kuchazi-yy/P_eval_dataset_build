from pipeline.mbe_report import classify_mbe_bias
from pipeline.stale_policy import classify_stale_case


# 功能：验证高分低风险样本会被识别为领域高估。
def test_mbe_overestimate_classification():
    item = {
        "status": "pass",
        "vote_result": {"mbe_score": 0.92, "difficulty": "easy", "risk_level": "low"},
        "disputes": {},
    }

    assert classify_mbe_bias(item) == "domain_overestimate"


# 功能：验证低分或拒绝样本会被识别为领域低估。
def test_mbe_underestimate_classification():
    item = {
        "status": "reject",
        "vote_result": {"mbe_score": 0.45, "difficulty": "hard", "risk_level": "high"},
        "disputes": {},
    }

    assert classify_mbe_bias(item) == "domain_underestimate"


# 功能：验证 stale policy 能根据 MBE 高估标签生成失效原因。
def test_stale_policy_uses_mbe_overestimate():
    item = {"status": "pass", "vote_result": {"mbe_score": 0.9, "difficulty": "easy", "risk_level": "low"}}
    mbe_item = {"bias_type": "domain_overestimate"}

    reasons = classify_stale_case(item, mbe_item)

    assert "mbe_domain_overestimate" in reasons
