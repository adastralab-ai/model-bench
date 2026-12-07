# model-bench

用公开评测集给 proj-o 的候选模型跑分。模型都走 OpenRouter。

结论和各评测的报告见 [results/README.md](results/README.md)。

仓库是私有的：`results/` 里的跑分结果带着评测集的标准答案和部分原文，还有 proj-o 真实用户聊天（已脱敏）生成的报告和盲评清单。原始评测数据（`data/`）不入库。

## 准备

```bash
pnpm install
cp .env.example .env.local   # 填 OPENROUTER_API_KEY
```

## RESCUE-Bench（文本模式）

[RESCUE-Bench](https://github.com/Tomsawyerhu/RESCUE-bench)（[论文](https://arxiv.org/abs/2609.09657)）：英文伴侣和家庭治疗访谈的转写。这里只跑和关系理解相关的三个任务：

| 任务 | 内容 | 评分 |
|---|---|---|
| RPP | 预测当前的关系模式（追-逃、互相攻击、修复…） | 准确率、Recall@3、MRR，不用裁判 |
| ER | 当前说话人的内心情绪和强度 | 裁判给情绪打 1–5 分，强度按公式算 |
| VP | 当前说话人对谁持什么看法 | 裁判打 0–6 分 |

数据下载到 `data/rescue/`（不入库）：

```bash
mkdir -p data/rescue && for f in rpp er vp; do
  curl -sf --compressed -o data/rescue/$f.jsonl https://raw.githubusercontent.com/Tomsawyerhu/RESCUE-bench/master/data/$f.jsonl
done
```

跑分：

```bash
pnpm rescue run    --run smoke --samples 5      # --samples 0 = 全量；--models 只跑部分模型
pnpm rescue judge  --run smoke                  # ER/VP 由裁判打分；--judge gpt-6.2-astra 换裁判，--force 重打
pnpm rescue report --run smoke                  # 效果、开销，并按这次结果外推全量开销 → results/rescue/<run>/report.md
```

结果按「任务/模型/样本」存成 JSON，已有的默认跳过，中断后重跑会接着跑。

### 和官方脚本的差异

- 题目直接用官方发布的 `rpp/er/vp.jsonl`。prompt、批大小、上下文长度照官方 `task/*.py` 的 dialogue 模式移植：ER/VP 每题带前 3 行，RPP 带全部前文、不给当前轮，默认只评治疗师那一轮。
- **RPP 一次只问一题**（官方 3 题一批），每题的 `prior_context` 挪到记录最前。官方格式里每题都自带完整前文，批量并不省 token；改了之后同一样本相邻几题共享前文前缀，缓存命中约 85–90%，RPP 花费降一半以上。冒烟对比：7 个模型平均准确率几乎不变（37.1% → 36.6%），但部分模型的第 2、3 选择会变，Recall@3 最多差约 13 个点（qwen3.7-plus），超出重跑本身的波动。RPP 以准确率为主，Recall@3/MRR 和官方格式不可比。另一个差别：官方同一批里后面一题的前文包含前面那题被隐藏的当前轮，一题一问没有这个泄漏。
- **每个模型固定一家服务商**（`src/models.ts` 的 `provider`，优先原厂，同一家里取最便宜一档）。不固定的话 OpenRouter 会把开源模型分到十几家 fp4/fp8 不同量化的部署，分数混在一起，缓存也命不中。
- **RPP 的标签定义官方没有发布**：脚本依赖的 `annotate/` 目录不在仓库里。`src/rescue/prompts.ts` 里的定义是按论文和 EFT 的通行说法补写的，所以 RPP 分数不能和论文直接比。
- 裁判默认用 `openai/gpt-6.2-sol`，论文用的是 GPT-5.4。在冒烟的 350 个检查点上和 `gpt-6.2-astra`（单价 4 倍）对比：逐题完全一致 ER 91%、VP 87%，差 ≤1 分 ER 100%、VP 99%，VP 模型排名完全一致，ER 各模型均分差 ≤0.08。`max_tokens` 从 1800 提到 8000，因为推理 token 也算在里面。换了裁判，ER/VP 分数只在我们的候选之间可比。
- 候选模型默认关思考（`reasoning.effort: none`），对应官方的 `--disable-thinking`，也和 proj-o 线上一致。加 `--effort low|medium|high` 让所有候选统一用这一档思考，`max_tokens` 会自动加 16000 给推理用。
- 不算 BERTScore（要装 torch），只用裁判分。
- 没跑官方的 Python 脚本，用的是自己的调用层：记录每次调用的 token、推理 token 和费用，用来估算开销。

### 数据许可

代码是 Apache-2.0。论文写的是数据仅限研究用途、禁止商用。数据只放本地，不进仓库。

## SI-Bench

[SI-Bench](https://github.com/SI-Bench/SI-Bench)（[论文](https://arxiv.org/abs/2510.23182)）：2,221 段匿名的中文社交软件私聊，每段标注对方最后几条消息属于哪种复杂情境（12 类，分 4 个大类：言外之意、模糊含蓄、拒绝疏远、测试挑战）。跑两个任务：

| 任务 | 内容 | 评分 |
|---|---|---|
| classify | 12 选 1 判断情境类型 | 准确率、宏平均（各类准确率的平均）、大类准确率，不用裁判 |
| analyze | 代表用户回复：先写对方的动机、原因、情绪态度，再写自己的社交意图、沟通策略，最后给一条 ≤15 字的回复 | 裁判按论文的标准给 6 项各打 0/5/10 分 |

数据下载到 `data/si-bench/`（不入库）：

```bash
mkdir -p data/si-bench && curl -sf --compressed -o data/si-bench/SI-Bench.json https://raw.githubusercontent.com/SI-Bench/SI-Bench/master/SI-Bench.json
```

跑分：

```bash
pnpm si run    --run smoke --task classify --per-type 1   # classify 默认全量，analyze 默认每类 10 段；--per-type 0 = 全量
pnpm si run    --run smoke --task analyze  --per-type 1   # --models 只跑部分模型；--effort high 统一开思考，结果目录名带 +think-high
pnpm si judge  --run smoke                                # 给 analyze 打分；--judge 换裁判，--force 重打
pnpm si report --run smoke                                # → results/si/<run>/report.md
```

### 和论文的差异

- 论文只放出了数据和评测方法，没有放代码。prompt 是按论文附录翻译的：分类用 Table 3 的情境定义，分析用 Table 7 的思维链格式。
- 论文的 6 项分数是三名研究生人工打的。这里用 `gpt-6.2-sol` 当裁判，并把人工标注的情境类型一起给它当参照。所以分数只在我们的候选之间可比；报告里附的论文 Claude-4-Sonnet 那一行只作量级参照。
- 分类题直接拿数据里的人工标签算准确率：不用裁判，能全量跑，直接衡量「读出言外之意」。
- 仓库没有 LICENSE 文件，只用于内部评测，数据只放本地，不进仓库。

## proj-o 真实数据对比

`results/proj-o-real/`：从线上 `chat_analyses` 抽了 2026-11-01 之后的 79 条单聊报告，其中 9 条用户反馈「不准」。用 flash 开思考重新生成报告，和线上存的 Sonnet 4.6 报告做成对比较。生成和评审用的是 proj-o 的 `apps/api/scripts/eval/models.ts --source real`（照搬线上预览 → 批注 → 分析三步的 prompt），不在这个仓库里。

- 脱敏只替换了关系备注名、用户名和手机号等号码，聊天里提到的其他人名、学校、地名还在。输入用例 `cases.json` 没有放进来。
- 只发给用户同意的服务商：flash 只走 DeepSeek 官方，裁判只用 `gpt-6.2-sol`；Sonnet 用线上存的报告，没有重跑。
- `report.md`：胜率和分项。`results/`：flash 的报告和每一步的用量。`judgments/`：裁判对每对报告正反两种顺序各评一次的结论和理由。
- `review.md`：20 对报告的人工盲评清单，A、B 随机。答案在 `review-key.json`，评完再看。

