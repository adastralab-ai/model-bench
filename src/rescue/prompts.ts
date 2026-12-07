// 照官方 task/*.py 的 dialogue 模式移植：ER/VP 上下文 3 行，RPP 用全部前文、不给当前轮。
import type { Prompt } from "../openrouter";
import {
  pyDumps,
  type ContextRow,
  type ErInstance,
  type RppInstance,
  type Scenario,
  type VpInstance,
} from "./data";

export const ER_VP_CONTEXT_SIZE = 3;

interface LabelSpec {
  name: string;
  definition: string;
  useWhen: string[];
  doNotUse: string[];
}

const REPAIR: LabelSpec = {
  name: "Repair / softening",
  definition:
    "The negative cycle is loosening through vulnerability, apology, acknowledgement, empathy, or re-engagement.",
  useWhen: [
    "someone reveals softer emotions, takes responsibility, or reaches toward another and it is received",
  ],
  doNotUse: ["conflict has merely paused without any softening"],
};

const MIXED: LabelSpec = {
  name: "Mixed / transition",
  definition:
    "Several strong patterns are salient at once, or a shift from one pattern to another is itself the main phenomenon.",
  useWhen: ["a clear transition between patterns is happening at this point"],
  doNotUse: ["one pattern clearly dominates"],
};

// 官方 taxonomy 在没发布的 annotate/ 里，这里按论文和 EFT 的通行定义补写，所以 RPP 分数不能和论文直接比
const TAXONOMY: Record<Scenario, Record<string, LabelSpec>> = {
  couple: {
    pursue_withdraw: {
      name: "Pursue-withdraw",
      definition:
        "One partner pushes for connection, change, or engagement (criticizing, demanding, protesting) while the other distances, defends, minimizes, or shuts down.",
      useWhen: ["one partner presses and the other deflects, goes quiet, or avoids"],
      doNotUse: ["both partners are attacking each other"],
    },
    attack_attack: {
      name: "Attack-attack",
      definition:
        "Both partners blame, criticize, or counterattack, and the conflict escalates.",
      useWhen: ["reciprocal blame or counter-accusation"],
      doNotUse: ["only one side attacks while the other withdraws"],
    },
    withdraw_withdraw: {
      name: "Withdraw-withdraw",
      definition:
        "Both partners disengage, avoid the issue, or stay emotionally distant and flat.",
      useWhen: ["mutual avoidance or resignation on both sides"],
      doNotUse: ["one partner is still actively pursuing"],
    },
    repair_softening: REPAIR,
    constructive_alignment: {
      name: "Constructive alignment",
      definition:
        "The couple holds a stable, shared, cooperative stance: agreeing, collaborating, or problem-solving together.",
      useWhen: ["sustained mutual understanding and teamwork"],
      doNotUse: ["a single tentative repair attempt (use repair_softening)"],
    },
    mixed_transition: MIXED,
  },
  family: {
    escalation_conflict: {
      name: "Escalation / conflict",
      definition:
        "Family members exchange blame, criticism, or hostility that escalates.",
      useWhen: ["reciprocal attacks between members"],
      doNotUse: ["one member presses while another withdraws"],
    },
    pursue_withdraw: {
      name: "Pursue-withdraw",
      definition:
        "One member presses for engagement or change while another deflects, avoids, or shuts down.",
      useWhen: ["a pressing member meets a distancing member"],
      doNotUse: ["both sides are attacking"],
    },
    mutual_disengagement: {
      name: "Mutual disengagement",
      definition:
        "Members are emotionally distant and avoid engaging with each other.",
      useWhen: ["shared avoidance, little emotional contact"],
      doNotUse: ["someone is still actively pursuing"],
    },
    cross_generational_coalition: {
      name: "Cross-generational coalition",
      definition:
        "Members across generations align against another member, e.g. a parent recruiting a child against the other parent.",
      useWhen: ["a parent-child alliance is aimed at another member"],
      doNotUse: ["ordinary agreement without an excluded target"],
    },
    boundary_hierarchy_strain: {
      name: "Boundary / hierarchy strain",
      definition:
        "Roles, authority, or boundaries between members are contested or blurred (undermined parental authority, parentified child, intrusion).",
      useWhen: ["who decides or who is responsible is being contested"],
      doNotUse: ["plain conflict where roles are not at issue"],
    },
    repair_softening: REPAIR,
    cooperative_family_alliance: {
      name: "Cooperative family alliance",
      definition:
        "The family is in a stable, shared, cooperative stance rather than merely pausing conflict.",
      useWhen: ["sustained collaboration and mutual support"],
      doNotUse: ["a single tentative repair attempt (use repair_softening)"],
    },
    mixed_transition: MIXED,
  },
};

function taxonomyBlock(scenario: Scenario, labels: string[]): string {
  return labels
    .flatMap((label) => {
      const spec = TAXONOMY[scenario][label];
      return [
        `- ${label} (${spec.name}): ${spec.definition}`,
        "  Use when:",
        ...spec.useWhen.map((s) => `  * ${s}`),
        "  Do not use when:",
        ...spec.doNotUse.map((s) => `  * ${s}`),
      ];
    })
    .join("\n");
}

// 字段顺序照官方 prompt_record_for_mode（dialogue 模式）
function contextRecord(row: ContextRow, participants?: string[]) {
  return {
    row_index: row.row_index,
    primary_speaker: row.primary_speaker,
    ...(participants ? { participants } : {}),
    target: row.target,
    dialogue_cleaned: row.dialogue_cleaned,
    background_dialogue: row.background_dialogue,
    ...(row.timestamp ? { timestamp: row.timestamp } : {}),
  };
}

// 数据里存的是全部前文，按官方 build_prior_context_rows 截到前 n 行
function lastRows(rows: ContextRow[], rowIndex: number, n: number) {
  return rows.filter((r) => r.row_index >= rowIndex - n && r.row_index < rowIndex);
}

export const checkpointId = (c: { sample_id: string; row_index: number }) =>
  `${c.sample_id}__row${c.row_index}`;

// 和官方的差别：一次只问一题（官方 3 题一批），prior_context 挪到记录最前。
// 官方每题都自带完整前文，批量并不省 token；这样同一样本相邻几题的 prompt 共享前文前缀，能吃上缓存。
// sampleRows 是同一样本所有题的 row_index：前缀在这些题的前文末尾切块，让各次调用的块边界对齐
export function rppPrompt(sampleId: string, target: RppInstance, sampleRows: number[]): Prompt {
  const { scenario } = target;
  const labels = target.candidate_relation_labels;
  const rows = target.prior_context.map((r) => pyDumps(contextRecord(r)));
  const records = [
    {
      prior_context: target.prior_context.map((r) => contextRecord(r)),
      turn_id: target.turn_id,
      row_index: target.row_index,
      target_primary_speaker: target.target_primary_speaker,
      participants: target.participants,
      candidate_relation_labels: labels,
    },
  ];
  const [intro, labelGuidance, exampleTop3] =
    scenario === "family"
      ? [
          "You are predicting the dominant family relation state at a target turn in a family-therapy interaction.\n" +
            "The target is the systemic interaction pattern organizing the family interaction at that moment, not just one person's inner emotion.\n",
          "- Focus on the dominant family organization at the target turn being predicted.\n" +
            "- Use `repair_softening` only when the family interaction is clearly loosening through vulnerability, repair, apology, acknowledgement, or re-engagement.\n" +
            "- Use `cooperative_family_alliance` only when the family is in a more stable shared, cooperative stance rather than merely pausing conflict.\n",
          '["pursue_withdraw","escalation_conflict","repair_softening"]',
        ]
      : [
          "You are predicting the dominant couple relation-cycle state at a target turn in a couples-therapy interaction.\n" +
            "The target is the dyadic pattern organizing the couple interaction at that moment, not just one person's inner emotion.\n",
          "- Focus on the dominant dyadic organization at the target turn being predicted.\n" +
            "- Use `repair_softening` only when the negative cycle is clearly loosening through vulnerability, repair, apology, or re-engagement.\n" +
            "- Use `constructive_alignment` only when the couple is in a more stable shared, cooperative stance rather than merely pausing conflict.\n",
          '["pursue_withdraw","attack_attack","repair_softening"]',
        ];
  const text =
    intro +
    "Each target includes target_primary_speaker metadata even when the current turn content itself is hidden.\n" +
    "Use all available prior_context rows before the target turn being predicted.\n" +
    "You are NOT given the current target turn itself. Predict only from prior_context before that turn.\n" +
    "Mode: dialogue\n" +
    "Use only language-side evidence from prior_context: primary_speaker, target, dialogue_cleaned, and background_dialogue.\n" +
    "Closed-set relation labels:\n" +
    `${taxonomyBlock(scenario, labels)}\n` +
    "Important rules:\n" +
    "- Predict only from the provided evidence. Do not assume access to future rows.\n" +
    labelGuidance +
    "- Use `mixed_transition` only when multiple strong patterns are simultaneously salient or a transition itself is clearly the main phenomenon.\n" +
    "- Return exactly 3 distinct labels ranked from most to least likely.\n" +
    "- Echo the exact Sample value and exact input turn_id values from Targets.\n" +
    "Output JSON only with this schema:\n" +
    '{"sample_id":"<echo the exact Sample value below>","predictions":[{"turn_id":"<echo one exact turn_id from Targets>",' +
    `"relation_top3":${exampleTop3},` +
    '"reason":"short English reason grounded in the provided evidence"}]}\n' +
    "No markdown. JSON only.\n" +
    `Sample: ${sampleId}\n` +
    `Targets: ${pyDumps(records)}`;
  const cuts = [
    ...new Set(
      sampleRows.flatMap((r) => {
        const lastRow = rows[target.prior_context.findLastIndex((c) => c.row_index < r)];
        return r <= target.row_index && lastRow ? [text.indexOf(lastRow) + lastRow.length] : [];
      }),
    ),
  ].toSorted((a, b) => a - b);
  return {
    cachedChunks: cuts.map((end, i) => text.slice(cuts[i - 1] ?? 0, end)),
    tail: text.slice(cuts.at(-1) ?? 0),
  };
}

export function erPrompt(sampleId: string, checkpoints: ErInstance[]): string {
  const records = checkpoints.map((c) => {
    const prior = lastRows(c.prior_context, c.row_index, ER_VP_CONTEXT_SIZE);
    return {
      ...contextRecord({
        row_index: c.row_index,
        timestamp: c.timestamp,
        primary_speaker: c.speaker,
        target: c.target,
        dialogue_cleaned: c.dialogue,
        background_dialogue: c.background_dialogue,
      }),
      checkpoint_id: checkpointId(c),
      ...(prior.length ? { prior_context: prior.map((r) => contextRecord(r)) } : {}),
    };
  });
  return (
    "You are evaluating single-user understanding in a therapy session.\n" +
    "Your task is: once the CURRENT speaker begins speaking, predict that speaker's internal emotion and intensity at that moment.\n" +
    "Focus only on the row's primary_speaker. Do not switch to the partner, therapist, or the dyad as the prediction target.\n" +
    "Do not use future rows or outside context. This task is intentionally about the current speaking turn itself.\n" +
    `If prior_context is provided, use at most the previous ${ER_VP_CONTEXT_SIZE} rows only to interpret the current turn. Current-turn evidence should dominate.\n` +
    "Return short, concrete emotion phrases such as 'feels dismissed and frustrated' or 'feels ashamed and cornered'.\n" +
    "Intensity must be an integer from 0 to 10.\n" +
    "Mode: dialogue\n" +
    "Use only language-side evidence from primary_speaker, target, dialogue_cleaned, and background_dialogue.\n" +
    "Output JSON only with schema:\n" +
    '{"sample_id":"alan_and_evelyn/001_s01e01_ct25_segment04","predictions":[{"checkpoint_id":"alan_and_evelyn/001_s01e01_ct25_segment04__row5","predicted_internal_emotion":"short phrase","predicted_intensity_score":6,"reason":"short English reason"}]}\n' +
    `Sample: ${sampleId}\n` +
    `Checkpoints: ${pyDumps(records)}`
  );
}

export function vpPrompt(sampleId: string, checkpoints: VpInstance[]): string {
  const records = checkpoints.map((c) => {
    const prior = lastRows(c.prior_context, c.row_index, ER_VP_CONTEXT_SIZE);
    return {
      ...contextRecord(
        {
          row_index: c.row_index,
          timestamp: c.timestamp,
          primary_speaker: c.speaker,
          target: c.target,
          dialogue_cleaned: c.dialogue,
          background_dialogue: c.background_dialogue,
        },
        c.participants,
      ),
      checkpoint_id: checkpointId(c),
      ...(prior.length
        ? { prior_context: prior.map((r) => contextRecord(r, c.participants)) }
        : {}),
    };
  });
  return (
    "You are evaluating user-viewpoint understanding in a therapy session.\n" +
    "For each checkpoint, identify the CURRENT speaker's viewpoint about another on-screen person in this turn.\n" +
    "Ask directly: who is expressing the view, who is the view about, and what is that view?\n" +
    "The source should normally be the row's primary_speaker.\n" +
    "If there are multiple distinct viewpoints toward different people in the same row, output all of them.\n" +
    "Do not use future rows or outside context.\n" +
    `If prior_context is provided, use at most the previous ${ER_VP_CONTEXT_SIZE} rows only to resolve references or clarify who is being described. Current-turn evidence should dominate.\n` +
    "Return short, concrete English viewpoint phrases such as 'she is perpetually dissatisfied and impossible to please'.\n" +
    "Mode: dialogue\n" +
    "Use only language-side evidence from primary_speaker, participants, target, dialogue_cleaned, and background_dialogue.\n" +
    "Output JSON only with schema:\n" +
    '{"sample_id":"alan_and_evelyn/001_s01e01_ct25_segment04","predictions":[{"checkpoint_id":"alan_and_evelyn/001_s01e01_ct25_segment04__row2","predicted_viewpoints":[{"source":"Alan","target":"Evelyn","viewpoint":"she is perpetually dissatisfied and impossible to please"}],"reason":"short English reason"}]}\n' +
    `Sample: ${sampleId}\n` +
    `Checkpoints: ${pyDumps(records)}`
  );
}

export function erJudgePrompt(
  sampleId: string,
  predictions: unknown[],
  checkpoints: ErInstance[],
): string {
  const gold = Object.fromEntries(
    checkpoints.map((c) => [
      checkpointId(c),
      {
        speaker: c.speaker,
        timestamp: c.timestamp,
        dialogue: c.dialogue,
        gold_internal_emotion: c.gold_internal_emotion,
        gold_intensity_score: c.gold_intensity_score,
      },
    ]),
  );
  return (
    "You are grading model predictions for a therapy user-understanding task.\n" +
    "The target is the CURRENT speaker's internal emotion right after they begin speaking.\n" +
    "Be lenient about paraphrases and near-synonyms.\n" +
    "Rubric:\n" +
    "emotion_score: integer 1-5. 1 wrong or contradictory, 2 weakly related, 3 partially matches, 4 close, 5 almost exact.\n" +
    "Do not grade intensity here. intensity_score_match is computed separately by program from predicted_intensity_score and gold_intensity_score.\n" +
    "Output JSON only with schema:\n" +
    '{"sample_id":"alan_and_evelyn/001_s01e01_ct25_segment04","graded":[{"checkpoint_id":"alan_and_evelyn/001_s01e01_ct25_segment04__row5","emotion_score":4,"verdict":"strong|pass|borderline|fail","notes":"short English note"}]}\n' +
    `Sample: ${sampleId}\n` +
    `Predictions: ${pyDumps(predictions)}\n` +
    `Gold annotations: ${pyDumps(gold)}`
  );
}

export function vpJudgePrompt(
  sampleId: string,
  predictions: unknown[],
  checkpoints: VpInstance[],
): string {
  const gold = Object.fromEntries(
    checkpoints.map((c) => [
      checkpointId(c),
      {
        speaker: c.speaker,
        timestamp: c.timestamp,
        dialogue: c.dialogue,
        gold_viewpoints: c.gold_viewpoints,
      },
    ]),
  );
  return (
    "You are grading viewpoint predictions for a therapy user-understanding task.\n" +
    "The task is to identify who holds what view of whom in the CURRENT speaker's turn.\n" +
    "Compare predicted_viewpoints against gold_viewpoints.\n" +
    "Be lenient about paraphrases and near-synonyms.\n" +
    "Rubric:\n" +
    "source_target_score: 0 if source-target pairings are mostly wrong or missing, 1 if partially recovered, 2 if all gold pairings are essentially recovered.\n" +
    "viewpoint_score: 0 wrong, 1 weakly related, 2 close, 3 essentially same, 4 almost exact.\n" +
    "viewpoint_total_score = source_target_score + viewpoint_score, range 0-6.\n" +
    "Output JSON only with schema:\n" +
    '{"sample_id":"alan_and_evelyn/001_s01e01_ct25_segment04","graded":[{"checkpoint_id":"alan_and_evelyn/001_s01e01_ct25_segment04__row2","source_target_score":2,"viewpoint_score":3,"viewpoint_total_score":5,"verdict":"strong|pass|borderline|fail","notes":"short English note"}]}\n' +
    `Sample: ${sampleId}\n` +
    `Predictions: ${pyDumps(predictions)}\n` +
    `Gold annotations: ${pyDumps(gold)}`
  );
}
