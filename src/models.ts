import type { ReasoningEffort } from "./openrouter";

export interface ModelSpec {
  label: string;
  id: string;
  // OpenRouter 服务商 slug。不固定的话开源模型会被分到十几家不同量化的部署，分数混在一起，缓存也命不中
  provider: string;
  // 关思考时传的 effort，默认 none；推理关不掉的模型填它能接受的最低档
  offEffort?: ReasoningEffort;
}

// 与 proj-o apps/api/scripts/eval/config.ts 的候选保持一致；服务商优先选原厂
export const CANDIDATES: ModelSpec[] = [
  { label: "sonnet-4.6", id: "anthropic/claude-sonnet-4.6", provider: "anthropic" },
  { label: "qwen4-max", id: "qwen/qwen4-max", provider: "alibaba" },
  { label: "glm-5.4", id: "z-ai/glm-5.4", provider: "z-ai", offEffort: "low" },
  { label: "deepseek-v4-pro", id: "deepseek/deepseek-v4-pro-0813", provider: "deepseek" },
  { label: "kimi-k3.1-pro", id: "moonshotai/kimi-k3.1-pro", provider: "moonshotai" },
  { label: "qwen3.7-plus", id: "qwen/qwen3.7-plus", provider: "alibaba" },
  { label: "deepseek-v4.1-flash", id: "deepseek/deepseek-v4.1-flash-1017", provider: "deepseek" },
];

// 论文用 GPT-5.4 当裁判；换了裁判，ER/VP 分数只能在我们的候选之间比。第一个是默认裁判：
// 冒烟 350 个检查点上 sol 和 astra 逐题打分 ~90% 完全一致、差 ≤1 分 99%+，单价是 astra 的 1/4
export const JUDGES: ModelSpec[] = [
  { label: "gpt-6.2-sol", id: "openai/gpt-6.2-sol", provider: "openai" },
  { label: "gpt-6.2-astra", id: "openai/gpt-6.2-astra", provider: "openai" },
];
