// SI-Bench：中文私聊里对方最后几条消息的言外之意。用法：
//   pnpm si run    --task classify|analyze [--run main] [--models a,b] [--effort high] [--per-type N] [--concurrency 16]
//   pnpm si judge  [--run main] [--judge gpt-6.2-sol] [--force]     给 analyze 的结果打分
//   pnpm si report [--run main]
//   pnpm si review [--run main] [--per-config 10]                   抽裁判打过分的题给人工核对 → review.md
// classify 默认跑全部 2,221 段，analyze 默认每类抽 10 段；--per-type 0 = 全部。已有结果默认跳过。
import { createHash } from "node:crypto";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";
import { z } from "zod";
import { CANDIDATES, JUDGES, type ModelSpec } from "../models";
import { callJson, isPlainObject, REASONING_EFFORTS, type ReasoningEffort } from "../openrouter";
import {
  callRecordSchema,
  exists,
  fixed,
  forEachLimit,
  mean,
  pct,
  sum,
  toRecord,
  usd,
  type CallRecord,
} from "../shared";
import { loadChats, SCENARIO_LABELS, type Chat, type Scenario } from "./data";
import {
  ANALYSIS_FIELDS,
  analyzePrompt,
  classifyPrompt,
  judgePrompt,
  scenarioDefinition,
  SCORE_DIMENSIONS,
  type AnalysisField,
} from "./prompts";

const TASKS = ["classify", "analyze"] as const;
type Task = (typeof TASKS)[number];

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    run: { type: "string", default: "main" },
    task: { type: "string" },
    models: { type: "string" },
    effort: { type: "string" },
    "per-type": { type: "string" },
    judge: { type: "string", default: JUDGES[0].label },
    concurrency: { type: "string", default: "16" },
    force: { type: "boolean", default: false },
    "per-config": { type: "string", default: "10" },
  },
});

const RESULTS_DIR = join(import.meta.dirname, "../../results/si", values.run);
const modelFilter = values.models?.split(",");
const models = CANDIDATES.filter((m) => !modelFilter || modelFilter.includes(m.label));
const effort = values.effort === undefined ? undefined : z.enum(REASONING_EFFORTS).parse(values.effort);
const concurrency = Number(values.concurrency);
const MAX_TOKENS: Record<Task, number> = { classify: 300, analyze: 2000 };
const THINKING_EXTRA_TOKENS = 16000;
const JUDGE_MAX_TOKENS = 8000;

const resultSchema = z.object({
  task: z.enum(TASKS),
  id: z.number(),
  scenario: z.enum(SCENARIO_LABELS),
  // 模型 label；统一开思考时带上档位，同一个 run 里能并排比较
  config: z.string(),
  modelId: z.string(),
  effort: z.enum(REASONING_EFFORTS),
  // classify：情境标签；analyze：六个字段；null = 没答出来
  prediction: z.unknown(),
  // classify 预测完就有；analyze 要等裁判打分
  metrics: z.record(z.string(), z.number()).nullable(),
  note: z.string().nullable(),
  calls: z.array(callRecordSchema),
  judge: z.object({ model: z.string(), calls: z.array(callRecordSchema) }).nullable(),
});
type Result = z.infer<typeof resultSchema>;

const resultPath = (task: Task, config: string, id: number) => join(RESULTS_DIR, task, config, `${id}.json`);

async function writeResult(r: Result) {
  const path = resultPath(r.task, r.config, r.id);
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, `${JSON.stringify(r, null, 2)}\n`);
}

async function loadResults(): Promise<Result[]> {
  const files = await readdir(RESULTS_DIR, { recursive: true }).catch(() => []);
  return Promise.all(
    files
      .filter((f) => f.endsWith(".json"))
      .map(async (f) => resultSchema.parse(JSON.parse(await readFile(join(RESULTS_DIR, f), "utf8")))),
  );
}

// 每类按 id 均匀抽 n 段，结果固定，便于不同模型、不同轮次比较同一批题
function pickPerType(chats: Chat[], n: number): Chat[] {
  if (n === 0) return chats;
  return SCENARIO_LABELS.flatMap((label) => {
    const pool = chats.filter((c) => c.scenario === label).toSorted((a, b) => a.id - b.id);
    if (pool.length <= n) return pool;
    return Array.from({ length: n }, (_, i) => pool[Math.floor((i * pool.length) / n)]);
  });
}

const str = (v: unknown) => (typeof v === "string" ? v.trim() : "");

// 模型偶尔只写二级类型（如“讽刺”），按二级名匹配回完整标签
function toScenario(v: unknown): Scenario | null {
  const s = str(v);
  return SCENARIO_LABELS.find((l) => l === s) ?? SCENARIO_LABELS.find((l) => l.split("-")[1] === s) ?? null;
}

async function predict(task: Task, model: ModelSpec, chat: Chat, runEffort: ReasoningEffort, config: string): Promise<Result> {
  const res = await callJson({
    model,
    prompt: task === "classify" ? classifyPrompt(chat) : analyzePrompt(chat),
    maxTokens: MAX_TOKENS[task] + (runEffort === "none" ? 0 : THINKING_EXTRA_TOKENS),
    reasoningEffort: runEffort,
  });
  const json = res.isOk && isPlainObject(res.json) ? res.json : null;
  const base = { task, id: chat.id, scenario: chat.scenario, config, modelId: model.id, effort: runEffort, calls: [toRecord("predict", res)], judge: null };
  if (task === "classify") {
    const label = json ? toScenario(json.scenario) : null;
    return {
      ...base,
      prediction: label,
      // 没答出来按答错算
      metrics: {
        correct: label === chat.scenario ? 1 : 0,
        firstLevelCorrect: label?.split("-")[0] === chat.scenario.split("-")[0] ? 1 : 0,
      },
      note: label ? null : res.isOk ? `无法识别的标签：${JSON.stringify(json?.scenario ?? res.json).slice(0, 80)}` : res.error.slice(0, 200),
    };
  }
  const fields = json && ANALYSIS_FIELDS.every((f) => str(json[f])) ? Object.fromEntries(ANALYSIS_FIELDS.map((f) => [f, str(json[f])])) : null;
  return { ...base, prediction: fields, metrics: null, note: fields ? null : res.isOk ? "缺字段" : res.error.slice(0, 200) };
}

const analysisSchema = z.record(z.enum(ANALYSIS_FIELDS), z.string());

async function judgeOne(judge: ModelSpec, r: Result, chat: Chat): Promise<Result> {
  const res = await callJson({ model: judge, prompt: judgePrompt(chat, analysisSchema.parse(r.prediction)), maxTokens: JUDGE_MAX_TOKENS });
  const json = res.isOk && isPlainObject(res.json) ? res.json : null;
  const scores = json ? ANALYSIS_FIELDS.map((f) => [f, Number(json[f])] as const) : [];
  const isComplete = scores.length > 0 && scores.every(([, n]) => Number.isInteger(n) && n >= 0 && n <= 10);
  return {
    ...r,
    metrics: isComplete ? Object.fromEntries(scores) : null,
    note: json ? str(json.说明) || null : res.isOk ? "裁判输出无法解析" : res.error.slice(0, 200),
    judge: { model: judge.label, calls: [toRecord("judge", res)] },
  };
}

async function run(chats: Chat[]) {
  const task = z.enum(TASKS).parse(values.task);
  const picked = pickPerType(chats, Number(values["per-type"] ?? (task === "classify" ? 0 : 10)));
  const units = models.flatMap((model) => {
    const runEffort = effort ?? model.offEffort ?? "none";
    const config = effort ? `${model.label}+think-${effort}` : model.label;
    return picked.map((chat) => ({ model, chat, runEffort, config }));
  });
  const todo = [];
  for (const u of units) {
    if (values.force || !(await exists(resultPath(task, u.config, u.chat.id)))) todo.push(u);
  }
  console.log(`${task}：${picked.length} 段 × ${models.length} 个模型，待跑 ${todo.length} → ${RESULTS_DIR}`);
  let done = 0;
  let failed = 0;
  await forEachLimit(todo, concurrency, async ({ model, chat, runEffort, config }) => {
    const r = await predict(task, model, chat, runEffort, config);
    await writeResult(r);
    done += 1;
    if (r.prediction === null) {
      failed += 1;
      console.log(`[${done}/${todo.length}] ${config} #${chat.id} 没答出来：${r.note}`);
    } else if (done % 100 === 0 || done === todo.length) {
      console.log(`[${done}/${todo.length}] 没答出来累计 ${failed}`);
    }
  });
}

async function judge(chats: Chat[]) {
  const judgeModel = JUDGES.find((j) => j.label === values.judge);
  if (!judgeModel) throw new Error(`未知裁判 ${values.judge}，可选：${JUDGES.map((j) => j.label).join(", ")}`);
  const byId = new Map(chats.map((c) => [c.id, c]));
  const todo = (await loadResults()).filter(
    (r) => r.task === "analyze" && r.prediction !== null && (!modelFilter || modelFilter.some((m) => r.config.startsWith(m))) && (values.force || r.judge === null),
  );
  console.log(`待评审 ${todo.length} 段，裁判 ${judgeModel.label}`);
  let done = 0;
  await forEachLimit(todo, concurrency, async (r) => {
    const chat = byId.get(r.id);
    if (!chat) throw new Error(`数据里没有 #${r.id}`);
    const judged = await judgeOne(judgeModel, r, chat);
    await writeResult(judged);
    done += 1;
    if (judged.metrics === null) console.log(`[${done}/${todo.length}] ${r.config} #${r.id} 没打出分：${judged.note}`);
    else if (done % 100 === 0 || done === todo.length) console.log(`[${done}/${todo.length}]`);
  });
}

// 论文 Table 1 里人工打的 Claude-4-Sonnet，只作量级参照：我们是大模型裁判，分数不可直接比
const PAPER_SONNET: Record<AnalysisField, number> = { 动机: 7.5, 原因: 7.28, 情绪态度: 8.9, 社交意图: 7.85, 沟通策略: 7.37, 回复: 5.07 };

const p50 = (xs: number[]) => {
  const s = xs.toSorted((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : null;
};

function configOrder(config: string) {
  const i = CANDIDATES.findIndex((m) => config === m.label || config.startsWith(`${m.label}+`));
  return i * 10 + (config.includes("+") ? 1 : 0);
}

async function report() {
  const results = await loadResults();
  const lines: string[] = [`# SI-Bench：${values.run}`, ""];
  const spend = sum(results.flatMap((r) => [...r.calls, ...(r.judge?.calls ?? [])].map((c) => c.costUsd)));
  lines.push(`本次实际花费 ${usd(spend)}。`, "");
  const configsOf = (rs: Result[]) => [...new Set(rs.map((r) => r.config))].toSorted((a, b) => configOrder(a) - configOrder(b));
  const callStats = (calls: CallRecord[]) => ({
    cost: sum(calls.map((c) => c.costUsd)),
    p50: p50(calls.map((c) => c.durationMs / 1000)),
    reasoning: mean(calls.map((c) => c.reasoningTokens)),
  });

  const cls = results.filter((r) => r.task === "classify");
  if (cls.length) {
    const configs = configsOf(cls);
    const ids = new Set(cls.map((r) => r.id));
    const counts = Object.fromEntries(SCENARIO_LABELS.map((l) => [l, cls.filter((r) => r.config === configs[0] && r.scenario === l).length]));
    const majority = Math.max(...Object.values(counts)) / Math.max(1, sum(Object.values(counts)));
    lines.push(
      `## 情境分类（${ids.size} 段，12 选 1）`,
      "",
      `全猜最多的那一类（${Object.entries(counts).toSorted((a, b) => b[1] - a[1])[0][0]}）的准确率是 ${pct(majority)}。宏平均 = 12 类各自准确率的平均，不受类别数量不均的影响。`,
      "",
      "| 配置 | 段数 | 没答出来 | 准确率 | 宏平均 | 大类准确率 | 花费 | 单次 p50 | 推理 token/次 |",
      "|---|---|---|---|---|---|---|---|---|",
    );
    for (const config of configs) {
      const mine = cls.filter((r) => r.config === config);
      const perType = SCENARIO_LABELS.flatMap((l) => {
        const xs = mine.filter((r) => r.scenario === l);
        return xs.length ? [mean(xs.map((r) => r.metrics?.correct ?? 0)) ?? 0] : [];
      });
      const s = callStats(mine.flatMap((r) => r.calls));
      lines.push(
        `| ${config} | ${mine.length} | ${mine.filter((r) => r.prediction === null).length} | ${pct(mean(mine.map((r) => r.metrics?.correct ?? 0)))} | ${pct(mean(perType))} | ${pct(mean(mine.map((r) => r.metrics?.firstLevelCorrect ?? 0)))} | ${usd(s.cost)} | ${fixed(s.p50, 1)}s | ${Math.round(s.reasoning ?? 0)} |`,
      );
    }
    lines.push("", "各类准确率：", "", `| 情境 | 段数 | ${configs.join(" | ")} |`, `|---|---|${configs.map(() => "---").join("|")}|`);
    for (const l of SCENARIO_LABELS) {
      lines.push(
        `| ${l} | ${counts[l]} | ${configs.map((c) => pct(mean(cls.filter((r) => r.config === c && r.scenario === l).map((r) => r.metrics?.correct ?? 0)))).join(" | ")} |`,
      );
    }
    lines.push("");
  }

  const ana = results.filter((r) => r.task === "analyze");
  if (ana.length) {
    const configs = configsOf(ana);
    lines.push(
      `## 分析与回复（${new Set(ana.map((r) => r.id)).size} 段，裁判 0/5/10 分）`,
      "",
      "理解 = 动机、原因、情绪态度三项的平均，对应我们报告里“读懂对方”的部分。",
      "",
      `| 配置 | 段数 | 有分 | 理解 | ${ANALYSIS_FIELDS.join(" | ")} | 回复 ≤15 字 | 作答花费 | 裁判花费 | 单次 p50 |`,
      `|---|---|---|---|${ANALYSIS_FIELDS.map(() => "---").join("|")}|---|---|---|---|`,
    );
    for (const config of configs) {
      const mine = ana.filter((r) => r.config === config);
      const scored = mine.flatMap((r) => (r.metrics ? [r.metrics] : []));
      const dim = (f: AnalysisField) => mean(scored.map((m) => m[f]));
      const understanding = mean(scored.map((m) => ((m.动机 ?? 0) + (m.原因 ?? 0) + (m.情绪态度 ?? 0)) / 3));
      const replies = mine.flatMap((r) => {
        const parsed = analysisSchema.safeParse(r.prediction);
        return parsed.success ? [[...parsed.data.回复].length] : [];
      });
      const s = callStats(mine.flatMap((r) => r.calls));
      lines.push(
        `| ${config} | ${mine.length} | ${scored.length} | ${fixed(understanding)} | ${ANALYSIS_FIELDS.map((f) => fixed(dim(f))).join(" | ")} | ${pct(mean(replies.map((n) => (n <= 15 ? 1 : 0))))} | ${usd(s.cost)} | ${usd(sum(mine.flatMap((r) => r.judge?.calls ?? []).map((c) => c.costUsd)))} | ${fixed(s.p50, 1)}s |`,
      );
    }
    lines.push(
      `| 论文：Claude-4-Sonnet（人工打分） | 312 | - | ${fixed((PAPER_SONNET.动机 + PAPER_SONNET.原因 + PAPER_SONNET.情绪态度) / 3)} | ${ANALYSIS_FIELDS.map((f) => fixed(PAPER_SONNET[f])).join(" | ")} | - | - | - | - |`,
      "",
    );
  }

  const markdown = lines.join("\n");
  await mkdir(RESULTS_DIR, { recursive: true });
  await writeFile(join(RESULTS_DIR, "report.md"), `${markdown}\n`);
  console.log(markdown);
}

// 每个配置抽 n 段；按哈希排序，结果固定，重跑不会换题
async function review(chats: Chat[]) {
  const byId = new Map(chats.map((c) => [c.id, c]));
  const judged = (await loadResults()).filter((r) => r.task === "analyze" && r.metrics !== null);
  const hash = (r: Result) => createHash("md5").update(`${r.config}#${r.id}`).digest("hex");
  const picked = [...new Set(judged.map((r) => r.config))]
    .toSorted((a, b) => configOrder(a) - configOrder(b))
    .flatMap((config) => judged.filter((r) => r.config === config).toSorted((a, b) => hash(a).localeCompare(hash(b))).slice(0, Number(values["per-config"])))
    .toSorted((a, b) => hash(a).localeCompare(hash(b)));
  const lines = [
    `# SI-Bench 裁判抽查：${values.run}`,
    "",
    `共 ${picked.length} 条，来自 ${[...new Set(picked.map((r) => r.config))].join("、")}，顺序已打乱。每条看裁判的 6 项分数，在「你的判断」里写「同意」，或写出你认为打错的项和应得的分（如「回复 应为 5」）。差一档以内不算错的话也请注明。`,
    "",
    "评分标准（每项只能是 0、5、10）：",
    "",
    ...ANALYSIS_FIELDS.map((f) => `- **${f}**：${SCORE_DIMENSIONS[f]}`),
    "",
  ];
  picked.forEach((r, i) => {
    const chat = byId.get(r.id);
    const analysis = analysisSchema.parse(r.prediction);
    if (!chat || !r.metrics) throw new Error(`#${r.id} 缺数据或分数`);
    lines.push(
      `## ${i + 1}. #${r.id}（${r.config}）`,
      "",
      `**人工标注的情境**：${scenarioDefinition(r.scenario)}`,
      "",
      "```",
      chat.chat_messages.trim(),
      "```",
      "",
      "| 项目 | 模型写的 | 裁判分 |",
      "|---|---|---|",
      ...ANALYSIS_FIELDS.map((f) => `| ${f} | ${analysis[f].replaceAll("|", "／").replaceAll("\n", " ")} | ${r.metrics?.[f]} |`),
      "",
      `**裁判说明**：${r.note ?? "（无）"}`,
      "",
      "**你的判断**：",
      "",
    );
  });
  await writeFile(join(RESULTS_DIR, "review.md"), `${lines.join("\n")}\n`);
  console.log(`${picked.length} 条 → ${join(RESULTS_DIR, "review.md")}`);
}

const chats = await loadChats();
switch (positionals[0]) {
  case "run":
    await run(chats);
    break;
  case "judge":
    await judge(chats);
    break;
  case "report":
    await report();
    break;
  case "review":
    await review(chats);
    break;
  default:
    console.log("用法：pnpm si run|judge|report|review [--task classify|analyze] [--run main] [--models a,b] [--effort high]");
    process.exitCode = 1;
}
