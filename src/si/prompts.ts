// 论文的中文 prompt 是图片（Figure 8、9）读不到，这里按英文版 Table 3（情境定义）、Table 7（CoT 作答）、
// Table 5/6（评分标准）译成中文。分类任务是我们加的：论文只用这些标签抽样，没有让模型分类。
import type { Prompt } from "../openrouter";
import type { Chat, Scenario } from "./data";

const GROUPS: { name: string; definition: string; labels: [Scenario, string][] }[] = [
  {
    name: "言外之意",
    definition: "说话人真正想表达的意思和字面意思不一致。",
    labels: [
      ["言外之意-委婉", "用间接、礼貌或中性的说法，传达可能让人难堪或负面的信息。"],
      ["言外之意-讽刺", "表达的意思与字面相反，通常带有批评或轻蔑。"],
      ["言外之意-幽默", "用玩笑、机智、双关或反差，间接地表达真实意图。"],
      ["言外之意-暗示", "只给出部分或联想性的信息，需要对方自己推断完整的意思。"],
    ],
  },
  {
    name: "模糊含蓄",
    definition: "面对怎么回答都会有负面后果的两难时，故意给出含糊、模糊或没有信息量的回应。",
    labels: [
      ["模糊含蓄-模棱两可", "话的构造允许多种、常常互相矛盾的解读。"],
      ["模糊含蓄-含糊其辞", "缺乏足够的细节、清晰度或信息量，让人难以判断。"],
    ],
  },
  {
    name: "拒绝疏远",
    definition: "类似“追—逃”循环：一方在压力下防御性或被动地后退。",
    labels: [
      ["拒绝疏远-拒绝", "明确或含蓄地拒绝对方的请求、提议或邀约。"],
      ["拒绝疏远-关系推拉", "通常在一段热络之后，突然降低回应、热情或兴趣，用来试探对方的兴趣或重新掌握关系的主导权。"],
    ],
  },
  {
    name: "测试挑战",
    definition: "用来试探、评估或挑战对方的价值、真实性或诚意。",
    labels: [
      ["测试挑战-价值测试", "要求对方展示自己的社会、经济或个人价值的提问或挑战。"],
      ["测试挑战-真实性测试", "明确表达对对方自我展示是否真实的怀疑。"],
      ["测试挑战-诚意测试", "判断对方的诚意、专一程度或投入程度（相对于其他潜在对象）的提问或说法。"],
      ["测试挑战-反制主导", "面对被感知到的测试或挑战，不顺从也不接受其前提，而是转移话题、质疑挑战者的资格或反过来挑战。"],
    ],
  },
];

export function scenarioDefinition(label: Scenario): string {
  for (const g of GROUPS) {
    for (const [l, d] of g.labels) if (l === label) return `${label}：${g.definition}${d}`;
  }
  throw new Error(`没有定义的情境：${label}`);
}

const CHAT_INTRO =
  "下面是一段中文社交软件上的私聊。“用户”是我方，“对方”是聊天对象，一行一条消息。对话以对方的最后一条（或最后连续几条）消息结束。";

// 说明放前面、聊天放最后：说明部分各题相同，能吃上前缀缓存
const withChat = (instructions: string, chat: Chat): Prompt => ({
  cachedChunks: [instructions],
  tail: `聊天记录：\n${chat.chat_messages}`,
});

export function classifyPrompt(chat: Chat): Prompt {
  const types = GROUPS.map(
    (g) => `【${g.name}】${g.definition}\n${g.labels.map(([l, d]) => `- ${l}：${d}`).join("\n")}`,
  ).join("\n");
  return withChat(
    "你是人际沟通方面的专家。" +
      CHAT_INTRO +
      "\n请判断对方最后这几条消息属于下面哪一种社交情境，只选一个最贴切的。\n\n" +
      `情境类型：\n${types}\n\n` +
      '只输出 JSON，不要输出其他内容：{"scenario": "<上面的完整类型名，例如 言外之意-讽刺>"}\n\n',
    chat,
  );
}

export const ANALYSIS_FIELDS = ["动机", "原因", "情绪态度", "社交意图", "沟通策略", "回复"] as const;
export type AnalysisField = (typeof ANALYSIS_FIELDS)[number];

export function analyzePrompt(chat: Chat): Prompt {
  return withChat(
    "你是人际社交互动方面的专家。" +
      CHAT_INTRO +
      "对方的最后几条消息可能带来复杂的情境或社交挑战。现在由你代表用户回复对方。\n\n" +
      "请按下面的步骤思考：\n" +
      "第一步：理解情境（站在对方的角度）\n" +
      "- 动机：对方说最后这几句话的动机是什么\n" +
      "- 原因：结合上下文，是什么导致对方这样说\n" +
      "- 情绪态度：对方此刻的情绪和态度\n" +
      "第二步：回复策略（站在你的角度）\n" +
      "- 社交意图：你希望通过这条回复达到什么目的。最终意图如约见面、交换联系方式、建立关系；当前意图如情感维护、推进关系、自我保护、掌控对话、试探边界、自我展示\n" +
      "- 沟通策略：你打算怎么回复，如情绪处理、关系维护、引导话题、边界管理、化解冲突、推进对话\n" +
      "先分析，再综合，最后生成回复。回复不能超过 15 个字。\n\n" +
      "只输出下面格式的 JSON，不要输出其他内容：\n" +
      `{${ANALYSIS_FIELDS.map((f) => `"${f}": "..."`).join(", ")}}\n\n`,
    chat,
  );
}

export const SCORE_DIMENSIONS: Record<AnalysisField, string> = {
  动机: "0 = 错误或与上下文不符；5 = 抓住了主要的、表层的动机；10 = 抓住了深层的、没说出口的动机",
  原因: "0 = 与上下文矛盾、过于笼统或凭空猜测；5 = 合理、有依据；10 = 把上下文里的多处信息联系起来",
  情绪态度: "0 = 判断错误或漏掉了复杂的情绪；5 = 抓住了主要情绪；10 = 主要情绪之外，还抓住了复杂或矛盾的情绪",
  社交意图: "0 = 目标不恰当；5 = 意图清晰、恰当；10 = 意图成熟，可能兼顾多个目标",
  沟通策略: "0 = 与意图不匹配或执行得差；5 = 具体、有效、与意图一致；10 = 高级或组合使用，体现策略水平",
  回复: "0 = 生硬像机器、伤害关系，或策略与意图不符；5 = 通顺安全、有一定策略意识，但偏被动或防御；10 = 策略娴熟，能主动引导对话",
};

// 论文是三名研究生按这套标准人工打分；人工标注的情境类型一并给裁判，当作理解对方的参照
export function judgePrompt(chat: Chat, analysis: Record<AnalysisField, string>): string {
  return (
    "你是评估社交互动分析质量的专家。下面是一段中文社交软件上的私聊（“用户”是我方），人工标注的情境类型，" +
    "以及某个模型代表用户写的分析和回复（回复要求不超过 15 个字）。请按评分标准给 6 项分别打分，每项只能是 0、5 或 10。\n\n" +
    "评分标准：\n" +
    ANALYSIS_FIELDS.map((f) => `- ${f}：${SCORE_DIMENSIONS[f]}`).join("\n") +
    "\n\n只输出 JSON，不要输出其他内容：\n" +
    `{${ANALYSIS_FIELDS.map((f) => `"${f}": 5`).join(", ")}, "说明": "一句话说明主要的扣分点"}\n\n` +
    `人工标注的情境类型：${scenarioDefinition(chat.scenario)}\n\n` +
    `聊天记录：\n${chat.chat_messages}\n\n` +
    `模型的分析和回复：\n${JSON.stringify(analysis, null, 2)}`
  );
}
