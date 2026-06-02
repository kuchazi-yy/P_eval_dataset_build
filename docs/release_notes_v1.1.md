# Release Notes v1.1

生成时间 UTC：2026-05-28T04:17:25.496136+00:00

## 发布策略
- 只发布 review_status 为 approved / revised 的样本。
- needs_manual_review 与 rejected 不进入正式 release。
- release 输出作为后续 benchmark、失效检测和增量更新的基线。

## 输入输出
- 输入 reviewed：`E:\AI_study\ByteDance_EvalForge\data\reviewed_cases.jsonl`
- 发布目录：`E:\AI_study\ByteDance_EvalForge\data\releases\v1.1`
- release cases：`E:\AI_study\ByteDance_EvalForge\data\releases\v1.1\release_cases.jsonl`
- release manifest：`E:\AI_study\ByteDance_EvalForge\data\releases\v1.1\manifest.json`

## 数量统计
- reviewed_cases：5
- release_cases：4
- skipped_cases：1

## review_status 分布
- needs_manual_review: 1
- approved: 4

## 跳过样本
- seed-001-llm-1: needs_manual_review / review_status_not_releasable

## 后续建议
- 人工复核 needs_manual_review 样本后，可重新运行 review/release。
- 扩充 seed 数量后，重新执行 expand → validate → review → release。
- release 样本数量达到规模后，可接入 benchmark 和 stale detection。