import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { z, type ZodType } from "zod";

export const DATA_DIR = join(import.meta.dirname, "../../data/rescue");

const contextRowSchema = z.object({
  row_index: z.number(),
  timestamp: z.string(),
  primary_speaker: z.string(),
  target: z.array(z.string()),
  dialogue_cleaned: z.string(),
  background_dialogue: z.array(z.unknown()),
});
export type ContextRow = z.infer<typeof contextRowSchema>;

const scenarioSchema = z.enum(["couple", "family"]);
export type Scenario = z.infer<typeof scenarioSchema>;

const rppSchema = z.object({
  sample_id: z.string(),
  turn_id: z.string(),
  row_index: z.number(),
  participants: z.array(z.string()),
  target_primary_speaker: z.string(),
  gold_relation_state: z.string(),
  prior_context: z.array(contextRowSchema),
  candidate_relation_labels: z.array(z.string()),
  scenario: scenarioSchema,
});
export type RppInstance = z.infer<typeof rppSchema>;

const checkpointFields = {
  sample_id: z.string(),
  row_index: z.number(),
  timestamp: z.string(),
  speaker: z.string(),
  target: z.array(z.string()),
  dialogue: z.string(),
  background_dialogue: z.array(z.unknown()),
  prior_context: z.array(contextRowSchema),
  scenario: scenarioSchema,
};

const erSchema = z.object({
  ...checkpointFields,
  gold_internal_emotion: z.string(),
  gold_intensity_score: z.number(),
});
export type ErInstance = z.infer<typeof erSchema>;

const viewpointSchema = z.object({
  source: z.string(),
  target: z.string(),
  viewpoint: z.string(),
  attitude: z.string(),
});
export type Viewpoint = z.infer<typeof viewpointSchema>;

const vpSchema = z.object({
  ...checkpointFields,
  participants: z.array(z.string()),
  gold_viewpoints: z.array(viewpointSchema),
});
export type VpInstance = z.infer<typeof vpSchema>;

async function loadJsonl<T>(file: string, schema: ZodType<T>): Promise<T[]> {
  const text = await readFile(join(DATA_DIR, file), "utf8");
  return text
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => schema.parse(JSON.parse(line)));
}

export const loadRpp = () => loadJsonl("rpp.jsonl", rppSchema);
export const loadEr = () => loadJsonl("er.jsonl", erSchema);
export const loadVp = () => loadJsonl("vp.jsonl", vpSchema);

export function groupBySample<T extends { sample_id: string; row_index: number }>(
  items: T[],
): Map<string, T[]> {
  const groups = new Map<string, T[]>();
  for (const item of items.toSorted((a, b) => a.row_index - b.row_index)) {
    groups.set(item.sample_id, [...(groups.get(item.sample_id) ?? []), item]);
  }
  return groups;
}

// Python json.dumps(ensure_ascii=False) 的默认分隔符带空格；照抄它，prompt 的 token 数才和官方一致
export function pyDumps(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(pyDumps).join(", ")}]`;
  if (typeof value === "object" && value !== null) {
    const entries = Object.entries(value).map(
      ([k, v]) => `${JSON.stringify(k)}: ${pyDumps(v)}`,
    );
    return `{${entries.join(", ")}}`;
  }
  return JSON.stringify(value);
}
