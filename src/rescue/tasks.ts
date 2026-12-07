import { z } from "zod";
import type { ModelSpec } from "../models";
import { callJson, isPlainObject, type Prompt, type ReasoningEffort } from "../openrouter";
import { callRecordSchema, toRecord, type CallRecord, type Purpose } from "../shared";
import type { ErInstance, RppInstance, Scenario, VpInstance } from "./data";
import {
  checkpointId,
  erJudgePrompt,
  erPrompt,
  rppPrompt,
  vpJudgePrompt,
  vpPrompt,
} from "./prompts";

export const TASKS = ["rpp", "er", "vp"] as const;
export type Task = (typeof TASKS)[number];

// ER、VP 照官方：ER 每次 5 个检查点、VP 一个样本一次问完。RPP 官方是 3 题一批，这里一次一题，原因见 rppPrompt
export const BATCH_SIZE: Record<Task, number> = {
  rpp: 1,
  er: 5,
  vp: Number.POSITIVE_INFINITY,
};
const PREDICT_MAX_TOKENS: Record<Task, number> = { rpp: 1800, er: 1800, vp: 2200 };
// 开思考时推理 token 也算在 max_tokens 里，不加额度会把 JSON 截断
const THINKING_EXTRA_TOKENS = 16000;
// astra 是推理模型，推理 token 也算在 max_tokens 里，官方默认的 1800 会截断 JSON
const JUDGE_MAX_TOKENS = 8000;

const itemSchema = z.object({
  id: z.string(),
  gold: z.unknown(),
  // null = 模型没给出这题的答案
  prediction: z.unknown(),
  // rpp 预测完就有；er/vp 要等裁判打分
  metrics: z.record(z.string(), z.number()).nullable(),
  note: z.string().nullable(),
});
export type ItemResult = z.infer<typeof itemSchema>;

export const sampleResultSchema = z.object({
  task: z.enum(TASKS),
  sampleId: z.string(),
  scenario: z.enum(["couple", "family"]),
  model: z.string(),
  modelId: z.string(),
  items: z.array(itemSchema),
  calls: z.array(callRecordSchema),
  judge: z
    .object({ model: z.string(), calls: z.array(callRecordSchema) })
    .nullable(),
});
export type SampleResult = z.infer<typeof sampleResultSchema>;

const str = (v: unknown) => (typeof v === "string" ? v.trim() : "");

const toNumber = (v: unknown) =>
  typeof v === "number" ? v : typeof v === "string" ? Number(v.trim()) : Number.NaN;

function intInRange(v: unknown, min: number, max: number): number | null {
  const n = toNumber(v);
  return Number.isFinite(n) && n >= min && n <= max ? Math.round(n) : null;
}

// 单条重问时模型常把答案直接放顶层、不包 predictions/graded 数组，官方脚本也接受
function listOrSelf(
  json: Record<string, unknown> | unknown[],
  field: string,
  isSingle: boolean,
): Record<string, unknown>[] {
  if (Array.isArray(json)) return json.filter(isPlainObject);
  const v = json[field];
  if (Array.isArray(v)) return v.filter(isPlainObject);
  if (isPlainObject(v)) return [v];
  return isSingle ? [json] : [];
}

// 批量问一遍，漏答的再单条问一次（官方脚本的 fallback 也是这样）
async function askBatched<T, P>(params: {
  instances: T[];
  batchSize: number;
  idOf: (t: T) => string;
  prompt: (batch: T[]) => Prompt;
  idField: string;
  listField: string;
  parse: (item: Record<string, unknown>, instance: T) => P | null;
  model: ModelSpec;
  maxTokens: number;
  reasoningEffort?: ReasoningEffort;
  purposes: [Purpose, Purpose];
}): Promise<{ answers: Map<string, P>; calls: CallRecord[] }> {
  const answers = new Map<string, P>();
  const calls: CallRecord[] = [];
  const ask = async (batch: T[], purpose: Purpose) => {
    const res = await callJson({
      model: params.model,
      prompt: params.prompt(batch),
      maxTokens:
        params.maxTokens +
        (params.reasoningEffort && params.reasoningEffort !== "none" ? THINKING_EXTRA_TOKENS : 0),
      reasoningEffort: params.reasoningEffort,
    });
    calls.push(toRecord(purpose, res));
    if (!res.isOk) return;
    const byId = new Map(batch.map((t) => [params.idOf(t), t]));
    const isSingle = batch.length === 1;
    for (const item of listOrSelf(res.json, params.listField, isSingle)) {
      const id =
        str(item[params.idField]) || (isSingle ? params.idOf(batch[0]) : "");
      const instance = byId.get(id);
      const answer = instance ? params.parse(item, instance) : null;
      if (instance && answer !== null) answers.set(id, answer);
    }
  };
  const { instances, batchSize } = params;
  for (let i = 0; i < instances.length; i += batchSize) {
    await ask(instances.slice(i, i + batchSize), params.purposes[0]);
  }
  for (const t of instances.filter((t) => !answers.has(params.idOf(t)))) {
    await ask([t], params.purposes[1]);
  }
  return { answers, calls };
}

// 照官方 normalize_relation_top3：去掉不在候选里的标签、去重，不足 3 个按候选顺序补齐
function normalizeTop3(values: unknown, labels: string[]): string[] {
  const picked = (Array.isArray(values) ? values : [])
    .map(str)
    .filter((v, i, all) => labels.includes(v) && all.indexOf(v) === i);
  return [...picked, ...labels.filter((l) => !picked.includes(l))].slice(0, 3);
}

function normalizeViewpoints(values: unknown, defaultSource: string) {
  const list = Array.isArray(values) ? values : isPlainObject(values) ? [values] : [];
  return list.filter(isPlainObject).flatMap((v) => {
    const target = str(v.target);
    const viewpoint = str(v.viewpoint);
    if (!target || !viewpoint) return [];
    return [{ source: str(v.source) || defaultSource, target, viewpoint }];
  });
}

interface PredictParams<T> {
  model: ModelSpec;
  sampleId: string;
  scenario: Scenario;
  instances: T[];
  reasoningEffort?: ReasoningEffort;
}

function sampleResult(
  task: Task,
  p: PredictParams<unknown>,
  items: ItemResult[],
  calls: CallRecord[],
): SampleResult {
  return {
    task,
    sampleId: p.sampleId,
    scenario: p.scenario,
    model: p.model.label,
    modelId: p.model.id,
    items,
    calls,
    judge: null,
  };
}

export async function predictRpp(p: PredictParams<RppInstance>): Promise<SampleResult> {
  const sampleRows = p.instances.map((t) => t.row_index);
  const { answers, calls } = await askBatched({
    instances: p.instances,
    batchSize: BATCH_SIZE.rpp,
    idOf: (t) => t.turn_id,
    prompt: ([t]) => rppPrompt(p.sampleId, t, sampleRows),
    idField: "turn_id",
    listField: "predictions",
    parse: (item, t) => normalizeTop3(item.relation_top3, t.candidate_relation_labels),
    model: p.model,
    maxTokens: PREDICT_MAX_TOKENS.rpp,
    reasoningEffort: p.reasoningEffort,
    purposes: ["predict", "predict-single"],
  });
  const items = p.instances.map((t): ItemResult => {
    const top3 = answers.get(t.turn_id) ?? null;
    // 没答出来按答错算，和官方的准确率口径一致
    const rank = top3 ? top3.indexOf(t.gold_relation_state) + 1 : 0;
    return {
      id: t.turn_id,
      gold: t.gold_relation_state,
      prediction: top3,
      metrics: { recall1: rank === 1 ? 1 : 0, recall3: rank > 0 ? 1 : 0, mrr: rank > 0 ? 1 / rank : 0 },
      note: top3 ? null : "no prediction",
    };
  });
  return sampleResult("rpp", p, items, calls);
}

export async function predictEr(p: PredictParams<ErInstance>): Promise<SampleResult> {
  const { answers, calls } = await askBatched({
    instances: p.instances,
    batchSize: BATCH_SIZE.er,
    idOf: checkpointId,
    prompt: (batch) => erPrompt(p.sampleId, batch),
    idField: "checkpoint_id",
    listField: "predictions",
    parse: (item) => {
      const emotion = str(item.predicted_internal_emotion);
      const intensity = intInRange(item.predicted_intensity_score, 0, 10);
      return emotion && intensity !== null ? { emotion, intensity } : null;
    },
    model: p.model,
    maxTokens: PREDICT_MAX_TOKENS.er,
    reasoningEffort: p.reasoningEffort,
    purposes: ["predict", "predict-single"],
  });
  const items = p.instances.map((c): ItemResult => {
    const id = checkpointId(c);
    const answer = answers.get(id) ?? null;
    return {
      id,
      gold: { emotion: c.gold_internal_emotion, intensity: c.gold_intensity_score },
      prediction: answer,
      metrics: null,
      note: answer ? null : "no prediction",
    };
  });
  return sampleResult("er", p, items, calls);
}

export async function predictVp(p: PredictParams<VpInstance>): Promise<SampleResult> {
  const { answers, calls } = await askBatched({
    instances: p.instances,
    batchSize: BATCH_SIZE.vp,
    idOf: checkpointId,
    prompt: (batch) => vpPrompt(p.sampleId, batch),
    idField: "checkpoint_id",
    listField: "predictions",
    parse: (item, c) => normalizeViewpoints(item.predicted_viewpoints, c.speaker),
    model: p.model,
    maxTokens: PREDICT_MAX_TOKENS.vp,
    reasoningEffort: p.reasoningEffort,
    purposes: ["predict", "predict-single"],
  });
  const items = p.instances.map((c): ItemResult => {
    const id = checkpointId(c);
    const answer = answers.get(id) ?? null;
    return {
      id,
      gold: c.gold_viewpoints,
      prediction: answer,
      metrics: null,
      note: answer ? null : "no prediction",
    };
  });
  return sampleResult("vp", p, items, calls);
}

const erPredictionSchema = z.object({ emotion: z.string(), intensity: z.number() });
const vpPredictionSchema = z.array(
  z.object({ source: z.string(), target: z.string(), viewpoint: z.string() }),
);

type Grade = { metrics: Record<string, number>; note: string };

async function judgeWith<T>(params: {
  judge: ModelSpec;
  result: SampleResult;
  instances: T[];
  idOf: (t: T) => string;
  prompt: (predictions: unknown[], checkpoints: T[]) => string;
  // 把模型预测转成官方 judge prompt 里的 prediction 记录
  predictionRecord: (id: string, prediction: unknown) => Record<string, unknown>;
  grade: (item: Record<string, unknown>, instance: T, prediction: unknown) => Grade | null;
}): Promise<SampleResult> {
  const predicted = new Map(
    params.result.items.flatMap((i) => (i.prediction === null ? [] : [[i.id, i.prediction] as const])),
  );
  const toJudge = params.instances.filter((t) => predicted.has(params.idOf(t)));
  const { answers, calls } = await askBatched({
    instances: toJudge,
    batchSize: Number.POSITIVE_INFINITY,
    idOf: params.idOf,
    prompt: (batch) =>
      params.prompt(
        batch.map((t) => params.predictionRecord(params.idOf(t), predicted.get(params.idOf(t)))),
        batch,
      ),
    idField: "checkpoint_id",
    listField: "graded",
    parse: (item, t) => params.grade(item, t, predicted.get(params.idOf(t))),
    model: params.judge,
    maxTokens: JUDGE_MAX_TOKENS,
    purposes: ["judge", "judge-single"],
  });
  const items = params.result.items.map((i): ItemResult => {
    const grade = answers.get(i.id);
    if (!grade) return { ...i, metrics: null, note: i.prediction === null ? i.note : "no grade" };
    return { ...i, metrics: grade.metrics, note: grade.note };
  });
  return { ...params.result, items, judge: { model: params.judge.label, calls } };
}

export function judgeEr(judge: ModelSpec, result: SampleResult, instances: ErInstance[]) {
  return judgeWith({
    judge,
    result,
    instances,
    idOf: checkpointId,
    prompt: (predictions, batch) => erJudgePrompt(result.sampleId, predictions, batch),
    predictionRecord: (id, prediction) => {
      const p = erPredictionSchema.parse(prediction);
      return {
        checkpoint_id: id,
        predicted_internal_emotion: p.emotion,
        predicted_intensity_score: p.intensity,
      };
    },
    grade: (item, c, prediction) => {
      const emotionScore = intInRange(item.emotion_score, 1, 5);
      if (emotionScore === null) return null;
      const p = erPredictionSchema.parse(prediction);
      // 强度不让裁判判，官方按公式算
      const intensityMatch = Math.max(1, 5 - Math.abs(p.intensity - c.gold_intensity_score));
      return { metrics: { emotionScore, intensityMatch }, note: str(item.notes) };
    },
  });
}

export function judgeVp(judge: ModelSpec, result: SampleResult, instances: VpInstance[]) {
  return judgeWith({
    judge,
    result,
    instances,
    idOf: checkpointId,
    prompt: (predictions, batch) => vpJudgePrompt(result.sampleId, predictions, batch),
    predictionRecord: (id, prediction) => ({
      checkpoint_id: id,
      predicted_viewpoints: vpPredictionSchema.parse(prediction),
    }),
    grade: (item) => {
      const sourceTarget = intInRange(item.source_target_score, 0, 2);
      const viewpoint = intInRange(item.viewpoint_score, 0, 4);
      if (sourceTarget === null || viewpoint === null) return null;
      return {
        metrics: { sourceTarget, viewpoint, total: sourceTarget + viewpoint },
        note: str(item.notes),
      };
    },
  });
}
