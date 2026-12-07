// RESCUE-Bench 文本模式（dialogue）跑分。用法：
//   pnpm rescue run    [--run smoke] [--tasks rpp,er,vp] [--models a,b] [--samples 5] [--rpp-speaker therapist|any] [--effort medium]
//   pnpm rescue judge  [--run smoke] [--models a,b] [--judge gpt-6.2-astra] [--force]   ER/VP 由裁判模型打分
//   pnpm rescue report [--run smoke]                    效果 + 开销 + 按冒烟结果外推全量开销
// --samples 0 跑全部样本；已有结果默认跳过，中断后重跑会接着跑。
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";
import { z } from "zod";
import { CANDIDATES, JUDGES, type ModelSpec } from "../models";
import { promptText, REASONING_EFFORTS, type Prompt } from "../openrouter";
import { exists, fixed, forEachLimit, mean, pct, sum, usd, type CallRecord } from "../shared";
import { groupBySample, loadEr, loadRpp, loadVp, type Scenario } from "./data";
import { erPrompt, rppPrompt, vpPrompt } from "./prompts";
import {
  BATCH_SIZE,
  judgeEr,
  judgeVp,
  predictEr,
  predictRpp,
  predictVp,
  sampleResultSchema,
  TASKS,
  type SampleResult,
  type Task,
} from "./tasks";

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    run: { type: "string", default: "smoke" },
    tasks: { type: "string", default: TASKS.join(",") },
    models: { type: "string" },
    samples: { type: "string", default: "5" },
    "rpp-speaker": { type: "string", default: "therapist" },
    // 不传 = 关思考（关不掉的模型用它的 offEffort）；传了所有模型统一用这一档
    effort: { type: "string" },
    judge: { type: "string", default: JUDGES[0].label },
    concurrency: { type: "string", default: "6" },
    force: { type: "boolean", default: false },
  },
});

const RESULTS_DIR = join(import.meta.dirname, "../../results/rescue", values.run);
const tasks = z.array(z.enum(TASKS)).parse(values.tasks.split(","));
const modelFilter = values.models?.split(",");
const models = CANDIDATES.filter((m) => !modelFilter || modelFilter.includes(m.label));
const rppSpeaker = z.enum(["therapist", "any"]).parse(values["rpp-speaker"]);
const effort = values.effort === undefined ? undefined : z.enum(REASONING_EFFORTS).parse(values.effort);
const sampleCount = Number(values.samples);
const concurrency = Number(values.concurrency);

const resultPath = (task: Task, model: string, sampleId: string) =>
  join(RESULTS_DIR, task, model, `${sampleId.replaceAll("/", "__")}.json`);

async function loadData() {
  const [rpp, er, vp] = await Promise.all([loadRpp(), loadEr(), loadVp()]);
  return {
    // 官方 RPP 脚本默认只评治疗师那一轮（--target-speaker-filter therapist）
    rpp: groupBySample(
      rpp.filter((t) => rppSpeaker === "any" || t.target_primary_speaker === "Therapist"),
    ),
    er: groupBySample(er),
    vp: groupBySample(vp),
  };
}
type Data = Awaited<ReturnType<typeof loadData>>;

function pickEvenly<T>(items: T[], k: number): T[] {
  if (k <= 0) return [];
  if (items.length <= k) return items;
  if (k === 1) return [items[0]];
  return Array.from({ length: k }, (_, i) => items[Math.round((i * (items.length - 1)) / (k - 1))]);
}

// 冒烟样本：三个任务都有的样本里均匀挑，留一个家庭场景。不随 --tasks 变，单跑某个任务也是同一批样本
function pickSamples(data: Data): string[] | null {
  if (sampleCount === 0) return null;
  const common = [...data.rpp.keys()].filter((id) => TASKS.every((t) => data[t].has(id))).toSorted();
  const scenarioOf = (id: string): Scenario => data.rpp.get(id)?.[0].scenario ?? "couple";
  const family = common.filter((id) => scenarioOf(id) === "family");
  const couple = common.filter((id) => scenarioOf(id) === "couple");
  const familyCount = sampleCount > 1 && family.length > 0 ? 1 : 0;
  return [...pickEvenly(couple, sampleCount - familyCount), ...pickEvenly(family, familyCount)];
}

async function writeResult(r: SampleResult) {
  const path = resultPath(r.task, r.model, r.sampleId);
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, `${JSON.stringify(r, null, 2)}\n`);
}

async function loadResults(): Promise<SampleResult[]> {
  const files = await readdir(RESULTS_DIR, { recursive: true }).catch(() => []);
  return Promise.all(
    files
      .filter((f) => f.endsWith(".json"))
      .map(async (f) => sampleResultSchema.parse(JSON.parse(await readFile(join(RESULTS_DIR, f), "utf8")))),
  );
}

function describe(r: SampleResult, calls: CallRecord[], isJudged: boolean) {
  const failed = calls.filter((c) => !c.isOk);
  const missing = r.items.filter((i) => (isJudged ? i.metrics === null : i.prediction === null)).length;
  return `${r.items.length} 题 ${calls.length} 次调用 ${usd(sum(calls.map((c) => c.costUsd)))} ${(sum(calls.map((c) => c.durationMs)) / 1000).toFixed(1)}s${missing ? ` 缺 ${missing}` : ""}${failed.length ? ` 失败：${failed[0].error?.slice(0, 160)}` : ""}`;
}

async function run(data: Data) {
  const samples = pickSamples(data);
  const units = tasks.flatMap((task) =>
    models.flatMap((model) =>
      (samples ?? [...data[task].keys()]).flatMap((sampleId) =>
        data[task].has(sampleId) ? [{ task, model, sampleId }] : [],
      ),
    ),
  );
  const todo = [];
  for (const u of units) {
    if (values.force || !(await exists(resultPath(u.task, u.model.label, u.sampleId)))) todo.push(u);
  }
  console.log(`样本：${samples?.join(", ") ?? "全部"}\n待跑 ${todo.length} 个（任务 × 模型 × 样本）→ ${RESULTS_DIR}`);
  let done = 0;
  await forEachLimit(todo, concurrency, async ({ task, model, sampleId }) => {
    const base = { model, sampleId, reasoningEffort: effort ?? model.offEffort ?? "none" };
    let result: SampleResult;
    if (task === "rpp") {
      const instances = data.rpp.get(sampleId) ?? [];
      result = await predictRpp({ ...base, scenario: instances[0].scenario, instances });
    } else if (task === "er") {
      const instances = data.er.get(sampleId) ?? [];
      result = await predictEr({ ...base, scenario: instances[0].scenario, instances });
    } else {
      const instances = data.vp.get(sampleId) ?? [];
      result = await predictVp({ ...base, scenario: instances[0].scenario, instances });
    }
    await writeResult(result);
    done += 1;
    console.log(`[${done}/${todo.length}] ${task} ${model.label} ${sampleId}：${describe(result, result.calls, false)}`);
  });
}

async function judge(data: Data) {
  const judgeModel = JUDGES.find((j) => j.label === values.judge);
  if (!judgeModel) throw new Error(`未知裁判 ${values.judge}，可选：${JUDGES.map((j) => j.label).join(", ")}`);
  const todo = (await loadResults()).filter(
    (r) =>
      r.task !== "rpp" &&
      tasks.includes(r.task) &&
      (!modelFilter || modelFilter.includes(r.model)) &&
      (values.force || r.judge === null),
  );
  console.log(`待评审 ${todo.length} 个样本，裁判 ${judgeModel.label}`);
  let done = 0;
  await forEachLimit(todo, concurrency, async (r) => {
    const judged =
      r.task === "er"
        ? await judgeEr(judgeModel, r, data.er.get(r.sampleId) ?? [])
        : await judgeVp(judgeModel, r, data.vp.get(r.sampleId) ?? []);
    await writeResult(judged);
    done += 1;
    console.log(`[${done}/${todo.length}] ${r.task} ${r.model} ${r.sampleId}：${describe(judged, judged.judge?.calls ?? [], true)}`);
  });
}

// 全量跑时主调用的 prompt 总字数和题数；外推开销用（不含漏答后的单条重问）
function volume<T>(
  groups: Map<string, T[]>,
  prompt: (id: string, batch: T[], instances: T[]) => Prompt,
  batchSize: number,
) {
  let chars = 0;
  let items = 0;
  for (const [id, instances] of groups) {
    items += instances.length;
    for (let i = 0; i < instances.length; i += batchSize) {
      chars += promptText(prompt(id, instances.slice(i, i + batchSize), instances)).length;
    }
  }
  return { chars, items, samples: groups.size };
}

function fullRunVolume(data: Data) {
  return {
    rpp: volume(
      data.rpp,
      (id, [t], instances) => rppPrompt(id, t, instances.map((i) => i.row_index)),
      BATCH_SIZE.rpp,
    ),
    er: volume(data.er, erPrompt, BATCH_SIZE.er),
    vp: volume(data.vp, vpPrompt, BATCH_SIZE.vp),
  };
}

const endpointsSchema = z.object({
  data: z.object({
    endpoints: z.array(
      z.object({ tag: z.string(), pricing: z.object({ prompt: z.string(), completion: z.string() }) }),
    ),
  }),
});

// 固定的那家服务商里最便宜一档的输出单价，和请求里的 sort: "price" 一致
async function outputPrice(model: ModelSpec): Promise<number | null> {
  const res = await fetch(`https://openrouter.ai/api/v1/models/${model.id}/endpoints`);
  const cheapest = endpointsSchema
    .parse(await res.json())
    .data.endpoints.filter((e) => e.tag === model.provider || e.tag.startsWith(`${model.provider}/`))
    .toSorted((a, b) => Number(a.pricing.prompt) - Number(b.pricing.prompt))[0];
  return cheapest ? Number(cheapest.pricing.completion) : null;
}

const METRICS: Record<Task, { key: string; label: string; format: (x: number | null) => string }[]> = {
  rpp: [
    { key: "recall1", label: "准确率", format: pct },
    { key: "recall3", label: "Recall@3", format: pct },
    { key: "mrr", label: "MRR", format: (x) => fixed(x) },
  ],
  er: [
    { key: "emotionScore", label: "情绪分 1–5", format: (x) => fixed(x) },
    { key: "intensityMatch", label: "强度分 1–5", format: (x) => fixed(x) },
  ],
  vp: [
    { key: "total", label: "总分 0–6", format: (x) => fixed(x) },
    { key: "sourceTarget", label: "对象 0–2", format: (x) => fixed(x) },
    { key: "viewpoint", label: "观点 0–4", format: (x) => fixed(x) },
  ],
};

async function report(data: Data) {
  const results = await loadResults();
  const volume = fullRunVolume(data);
  const prices = new Map(
    await Promise.all(CANDIDATES.map(async (m) => [m.label, await outputPrice(m)] as const)),
  );
  const lines: string[] = [];
  const actualSpend = sum(results.flatMap((r) => [...r.calls, ...(r.judge?.calls ?? [])].map((c) => c.costUsd)));
  lines.push(`# RESCUE-Bench：${values.run}`, "", `本次实际花费 ${usd(actualSpend)}。`, "");

  for (const task of TASKS) {
    const rs = results.filter((r) => r.task === task);
    if (rs.length === 0) continue;
    const metrics = METRICS[task];
    lines.push(
      `## ${task.toUpperCase()}（${new Set(rs.map((r) => r.sampleId)).size} 个样本）`,
      "",
      `| 模型 | 题数 | 有效 | ${metrics.map((m) => m.label).join(" | ")} | 预测 $/样本 | 裁判 $/样本 | 单次调用 p50 | 推理 token/样本 | 输入缓存命中 |`,
      `|---|---|---|${metrics.map(() => "---").join("|")}|---|---|---|---|---|`,
    );
    for (const model of CANDIDATES) {
      const mine = rs.filter((r) => r.model === model.label);
      if (mine.length === 0) continue;
      const items = mine.flatMap((r) => r.items);
      const scored = items.flatMap((i) => (i.metrics ? [i.metrics] : []));
      const predictCalls = mine.flatMap((r) => r.calls);
      const judged = mine.filter((r) => r.judge !== null);
      const durations = predictCalls.map((c) => c.durationMs).toSorted((a, b) => a - b);
      const tracked = predictCalls.flatMap((c) => (c.cachedTokens === null ? [] : [c]));
      const cacheRate = tracked.length
        ? sum(tracked.map((c) => c.cachedTokens ?? 0)) / sum(tracked.map((c) => c.inputTokens))
        : null;
      lines.push(
        `| ${model.label} | ${items.length} | ${scored.length} | ${metrics.map((m) => m.format(mean(scored.flatMap((s) => (m.key in s ? [s[m.key]] : []))))).join(" | ")} | ${usd(sum(predictCalls.map((c) => c.costUsd)) / mine.length)} | ${judged.length ? usd(sum(judged.flatMap((r) => r.judge?.calls ?? []).map((c) => c.costUsd)) / judged.length) : "-"} | ${(durations[Math.floor(durations.length / 2)] / 1000).toFixed(1)}s | ${Math.round(sum(predictCalls.map((c) => c.reasoningTokens)) / mine.length)} | ${pct(cacheRate)} |`,
      );
    }
    lines.push("");
  }

  lines.push(
    "## 全量开销估算",
    "",
    `全量规模：RPP ${volume.rpp.items} 题（${rppSpeaker === "therapist" ? "只评治疗师轮" : "全部轮次"}）/ ${volume.rpp.samples} 样本，ER ${volume.er.items} 个检查点 / ${volume.er.samples} 样本，VP ${volume.vp.items} 个检查点 / ${volume.vp.samples} 样本。`,
    "",
    "输出（含推理）按题数外推，其余花费算输入、按 prompt 字数外推，缓存折扣按这次的命中率算；裁判按样本数外推。",
    "",
    "| 模型 | RPP | ER 预测 | ER 裁判 | VP 预测 | VP 裁判 | 合计 |",
    "|---|---|---|---|---|---|---|",
  );
  const totals: number[] = [];
  for (const model of CANDIDATES) {
    const price = prices.get(model.label);
    const cells: (number | null)[] = [];
    for (const task of TASKS) {
      const mine = results.filter((r) => r.task === task && r.model === model.label);
      const calls = mine.flatMap((r) => r.calls);
      const chars = sum(calls.map((c) => c.promptChars));
      const items = sum(mine.map((r) => r.items.length));
      if (price === undefined || price === null || chars === 0 || items === 0) {
        cells.push(null);
      } else {
        const cost = sum(calls.map((c) => c.costUsd));
        const outputCost = Math.min(cost, sum(calls.map((c) => c.outputTokens)) * price);
        cells.push((volume[task].chars * (cost - outputCost)) / chars + (volume[task].items * outputCost) / items);
      }
      if (task !== "rpp") {
        const judged = mine.filter((r) => r.judge !== null);
        const judgeCost = sum(judged.flatMap((r) => r.judge?.calls ?? []).map((c) => c.costUsd));
        cells.push(judged.length ? (judgeCost / judged.length) * volume[task].samples : null);
      }
    }
    if (cells.every((c) => c === null)) continue;
    const total = sum(cells.flatMap((c) => (c === null ? [] : [c])));
    totals.push(total);
    lines.push(`| ${model.label} | ${cells.map(usd).join(" | ")} | ${usd(total)} |`);
  }
  lines.push("", `**${totals.length} 个模型全量合计约 ${usd(sum(totals))}**（单元格为 - 的部分没算进去）。`);

  const markdown = lines.join("\n");
  await mkdir(RESULTS_DIR, { recursive: true });
  await writeFile(join(RESULTS_DIR, "report.md"), `${markdown}\n`);
  console.log(markdown);
}

const data = await loadData();
switch (positionals[0]) {
  case "run":
    await run(data);
    break;
  case "judge":
    await judge(data);
    break;
  case "report":
    await report(data);
    break;
  default:
    console.log("用法：pnpm rescue run|judge|report [--run 名称] [--tasks rpp,er,vp] [--models a,b] [--samples 5]");
    process.exitCode = 1;
}
