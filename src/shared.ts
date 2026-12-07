import { readFile } from "node:fs/promises";
import { z } from "zod";
import type { JsonCall } from "./openrouter";

export const callRecordSchema = z.object({
  purpose: z.enum(["predict", "predict-single", "judge", "judge-single"]),
  isOk: z.boolean(),
  error: z.string().nullable(),
  durationMs: z.number(),
  attempts: z.number(),
  promptChars: z.number(),
  inputTokens: z.number(),
  // 早期结果没记录
  cachedTokens: z.number().nullable().default(null),
  outputTokens: z.number(),
  reasoningTokens: z.number(),
  costUsd: z.number(),
  isCostKnown: z.boolean(),
  provider: z.string().nullable(),
  finishReason: z.string().nullable(),
});
export type CallRecord = z.infer<typeof callRecordSchema>;
export type Purpose = CallRecord["purpose"];

export function toRecord(purpose: Purpose, res: JsonCall): CallRecord {
  return {
    purpose,
    isOk: res.isOk,
    error: res.isOk ? null : res.error,
    durationMs: res.durationMs,
    attempts: res.attempts,
    promptChars: res.promptChars,
    inputTokens: res.inputTokens,
    cachedTokens: res.cachedTokens,
    outputTokens: res.outputTokens,
    reasoningTokens: res.reasoningTokens,
    costUsd: res.costUsd,
    isCostKnown: res.isCostKnown,
    provider: res.provider,
    finishReason: res.finishReason,
  };
}

export async function forEachLimit<T>(items: T[], limit: number, fn: (item: T) => Promise<void>) {
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const item = items[next];
      next += 1;
      await fn(item);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
}

export async function exists(path: string) {
  return readFile(path).then(
    () => true,
    () => false,
  );
}

export const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0);
export const mean = (xs: number[]) => (xs.length ? sum(xs) / xs.length : null);
export const usd = (x: number | null) => (x === null ? "-" : `$${x < 1 ? x.toFixed(4) : x.toFixed(2)}`);
export const fixed = (x: number | null, digits = 2) => (x === null ? "-" : x.toFixed(digits));
export const pct = (x: number | null) => (x === null ? "-" : `${Math.round(x * 100)}%`);

