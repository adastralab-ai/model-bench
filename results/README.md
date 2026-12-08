# 评测结果汇总

`deepseek-v4.1-flash` 能否替换线上的 `sonnet-4.6`（2026-12）。

- 公开评测集上，flash 开思考不输 Sonnet。
- 真实用户报告上，flash 开思考略输（胜率 42%）：40 条消息以内打平，更长的明显落后，原因是推断过头。
- flash 开思考的成本约为 Sonnet 的 1/4 到 1/20。
- 裁判打分还没经过人工校准，待做的抽查见文末。

| 评测 | flash 不思考 | flash 开思考 | 报告 |
|---|---|---|---|
| RESCUE RPP（关系模式，准确率） | 104% | 110% | [不思考](rescue/full/report.md) · [开思考](rescue/full-think-high/report.md) |
| RESCUE ER（情绪） | 98% | 98% | 同上 |
| RESCUE VP（观点） | 94% | 96% | 同上 |
| SI-Bench 分类（言外之意，准确率） | 89% | 109% | [报告](si/full/report.md) |
| SI-Bench 分析（读懂对方） | 121% | 121% | 同上 |
| proj-o 真实报告（79 份，成对盲评） | - | 胜率 42% | [报告](proj-o-real/report.md) |

百分比是 flash 的分数占 Sonnet 的比例。

待做的人工抽查：

- [proj-o-real/review.md](proj-o-real/review.md)：20 对真实报告盲评，答案在 `review-key.json`。
- [si/full/review.md](si/full/review.md)：30 条 SI-Bench 裁判打分。
