import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { z } from "zod";

const DATA_PATH = join(import.meta.dirname, "../../data/si-bench/SI-Bench.json");

// 标签名取自数据的 scenario 字段，顺序按论文 Table 3 的四大类
export const SCENARIO_LABELS = [
  "言外之意-委婉",
  "言外之意-讽刺",
  "言外之意-幽默",
  "言外之意-暗示",
  "模糊含蓄-模棱两可",
  "模糊含蓄-含糊其辞",
  "拒绝疏远-拒绝",
  "拒绝疏远-关系推拉",
  "测试挑战-价值测试",
  "测试挑战-真实性测试",
  "测试挑战-诚意测试",
  "测试挑战-反制主导",
] as const;
export type Scenario = (typeof SCENARIO_LABELS)[number];

const chatSchema = z.object({
  id: z.number(),
  // 一行一条，"用户: " 是我方、"对方: " 是聊天对象；少数行是上一条的续行
  chat_messages: z.string(),
  scenario: z.enum(SCENARIO_LABELS),
});
export type Chat = z.infer<typeof chatSchema>;

export async function loadChats(): Promise<Chat[]> {
  return z.array(chatSchema).parse(JSON.parse(await readFile(DATA_PATH, "utf8")));
}
