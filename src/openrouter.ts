import { z } from "zod";
import type { ModelSpec } from "./models";

const { OPENROUTER_API_KEY } = z
  .object({ OPENROUTER_API_KEY: z.string() })
  .parse(process.env);

const MAX_ATTEMPTS = 3;

const responseSchema = z.object({
  provider: z.string().nullish(),
  choices: z
    .array(
      z.object({
        message: z.object({ content: z.string().nullish() }),
        finish_reason: z.string().nullish(),
      }),
    )
    .min(1),
  usage: z
    .object({
      prompt_tokens: z.number(),
      completion_tokens: z.number(),
      cost: z.number().nullish(),
      completion_tokens_details: z
        .object({ reasoning_tokens: z.number().nullish() })
        .nullish(),
      prompt_tokens_details: z
        .object({ cached_tokens: z.number().nullish() })
        .nullish(),
    })
    .nullish(),
});

// 重试的每次尝试都计费，所以 token 和成本按所有尝试累加
export interface CallStats {
  durationMs: number;
  attempts: number;
  promptChars: number;
  inputTokens: number;
  cachedTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  costUsd: number;
  isCostKnown: boolean;
  provider: string | null;
  finishReason: string | null;
}

export const REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh"] as const;
export type ReasoningEffort = (typeof REASONING_EFFORTS)[number];

// 分块的 prompt：cachedChunks 拼起来是可缓存的前缀，tail 是每次都不同的结尾。
// Anthropic 按内容块匹配缓存，块边界必须和上一次调用打断点的位置对齐才能命中；其他渠道按文本前缀自动缓存，直接拼成整段发
export type Prompt = string | { cachedChunks: string[]; tail: string };

export const promptText = (p: Prompt) =>
  typeof p === "string" ? p : [...p.cachedChunks, p.tail].join("");

function messageContent(p: Prompt, provider: string) {
  if (typeof p === "string" || provider !== "anthropic" || p.cachedChunks.length === 0) {
    return promptText(p);
  }
  const last = p.cachedChunks.length - 1;
  return [
    ...p.cachedChunks.map((text, i) => ({
      type: "text",
      text,
      ...(i === last ? { cache_control: { type: "ephemeral" } } : {}),
    })),
    { type: "text", text: p.tail },
  ];
}

export type JsonCall = CallStats &
  (
    // 有的模型（如 qwen4-max）不包外层对象，直接回一个预测数组
    | { isOk: true; json: Record<string, unknown> | unknown[] }
    | { isOk: false; error: string; rawText: string | null }
  );

export function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

// 比官方 parse_json_response_content 多接受顶层数组：官方遇到数组只会捞出第一项
function parseJsonObject(text: string): Record<string, unknown> | unknown[] | null {
  const cleaned = text
    .trim()
    .replace(/^```(?:json)?/, "")
    .replace(/```$/, "")
    .trim();
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  for (const candidate of [cleaned, cleaned.slice(start, end + 1)]) {
    try {
      const parsed: unknown = JSON.parse(candidate);
      if (isPlainObject(parsed) || Array.isArray(parsed)) return parsed;
    } catch {
      // 换下一种切法
    }
  }
  return null;
}

// 请求体对齐官方 call_json_model：单条 user 消息、temperature 0、json_object
export async function callJson(params: {
  model: ModelSpec;
  prompt: Prompt;
  maxTokens: number;
  // 不传 = 模型默认；"none" 对应官方脚本的 --disable-thinking
  reasoningEffort?: ReasoningEffort;
}): Promise<JsonCall> {
  const start = Date.now();
  const stats: Omit<CallStats, "durationMs"> = {
    attempts: 0,
    promptChars: promptText(params.prompt).length,
    inputTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
    costUsd: 0,
    isCostKnown: true,
    provider: null,
    finishReason: null,
  };
  let error = "";
  let rawText: string | null = null;

  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt += 1) {
    stats.attempts = attempt;
    try {
      const response = await fetch(
        "https://openrouter.ai/api/v1/chat/completions",
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${OPENROUTER_API_KEY}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: params.model.id,
            messages: [{ role: "user", content: messageContent(params.prompt, params.model.provider) }],
            // 同一家里按价格选：不少服务商同时挂着加价的 priority 档
            provider: { only: [params.model.provider], sort: "price" },
            temperature: 0,
            max_tokens: params.maxTokens,
            response_format: { type: "json_object" },
            usage: { include: true },
            ...(params.reasoningEffort
              ? { reasoning: { effort: params.reasoningEffort } }
              : {}),
          }),
          signal: AbortSignal.timeout(300_000),
        },
      );
      const body: unknown = await response.json().catch(() => null);
      const parsed = responseSchema.safeParse(body);
      if (!response.ok || !parsed.success) {
        error = `HTTP ${response.status}: ${JSON.stringify(body).slice(0, 500)}`;
        // 参数不被接受这类 4xx 重试也没用；限流和超时除外
        const isRetryable = response.ok || response.status >= 500 || [408, 429].includes(response.status);
        if (!isRetryable) break;
      } else {
        const { usage, choices, provider } = parsed.data;
        if (usage) {
          stats.inputTokens += usage.prompt_tokens;
          stats.cachedTokens += usage.prompt_tokens_details?.cached_tokens ?? 0;
          stats.outputTokens += usage.completion_tokens;
          stats.reasoningTokens +=
            usage.completion_tokens_details?.reasoning_tokens ?? 0;
          if (typeof usage.cost === "number") stats.costUsd += usage.cost;
          else stats.isCostKnown = false;
        } else {
          stats.isCostKnown = false;
        }
        stats.provider = provider ?? null;
        stats.finishReason = choices[0].finish_reason ?? null;
        rawText = choices[0].message.content ?? "";
        const json = parseJsonObject(rawText);
        if (json) {
          return { isOk: true, json, durationMs: Date.now() - start, ...stats };
        }
        error = `invalid JSON (finish_reason=${stats.finishReason})`;
      }
    } catch (err) {
      error = err instanceof Error ? err.message : String(err);
    }
    if (attempt < MAX_ATTEMPTS) {
      await new Promise((r) => setTimeout(r, 3000 * attempt));
    }
  }
  return {
    isOk: false,
    error,
    rawText,
    durationMs: Date.now() - start,
    ...stats,
  };
}
