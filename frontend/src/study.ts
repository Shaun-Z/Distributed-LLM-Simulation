/** Types of the study files and the rules that turn points into verdicts. */
export type Outcome = "favourable" | "unfavourable" | "mixed" | "open";
export type Scale = "log" | "linear" | "category";
export type Coordinate = Record<string, number | string>;
export type Statistic = "mean" | "p05" | "p50" | "p95" | "min" | "max";
export type Variable = {
  key: string;
  label: string;
  unit: string;
  definition?: string | null;
};
export type Metric = Variable & { better: "lower" | "higher" };
export type SeriesInfo = {
  key: string;
  label: string;
  role: "candidate" | "baseline" | "control" | "reference";
  baseline_id?: string | null;
  definition?: string | null;
};
export type Limit = {
  metric: string;
  max?: number | null;
  min?: number | null;
};
export type Threshold = { id: string; label: string; limits: Limit[] };
export type Interval = {
  statistic: string;
  level: number;
  low: number;
  high: number;
  method?: string | null;
};
export type Summary = { n: number; ci?: Interval[] | null } & {
  [key in Statistic]?: number | null;
};
export type StudyRun = {
  seed?: number | null;
  run_dir?: string | null;
  status: string;
  command?: string | null;
  failure_reason?: string | null;
  run_id?: string | null;
  [metric: string]: unknown;
};
export type Point = {
  series: string;
  x: Coordinate;
  n_runs: number;
  n_success: number;
  n_failed: number;
  stochastic: boolean;
  metrics: Record<string, Summary | null>;
  breakdown?: Record<string, number | null> | null;
  runs: StudyRun[];
};
export type Prediction = {
  series: string;
  metric: string;
  x: Coordinate;
  value: number | null;
  source?: string | null;
  label?: string | null;
  formula_ref?: string | null;
};
export type ChartInfo = {
  id: string;
  title: string;
  reading?: string | null;
  kind: "line" | "breakdown" | "heatmap";
  metric?: string | null;
  x: string;
  y?: string | null;
  where: Coordinate;
  series?: string[] | null;
  x_scale: Scale;
  y_scale: "log" | "linear";
};
export type Study = {
  id: string;
  title: string;
  question: string;
  question_ids: string[];
  status: "example" | "pilot" | "final";
  status_note?: string | null;
  synthetic_hardware: boolean;
  synthetic_note?: string | null;
  sample_unit?: string | null;
  provenance: Record<string, unknown>;
  variables: Variable[];
  metrics: Metric[];
  series: SeriesInfo[];
  thresholds: Threshold[];
  threshold_statistic: string;
  fixed: { label: string; value: string | number; unit?: string | null }[];
  assumptions: string[];
  limitations: string[];
  charts: ChartInfo[];
  breakdown_components: {
    key: string;
    label: string;
    definition?: string | null;
  }[];
  breakdown_of?: string | null;
  points: Point[];
  predictions: Prediction[];
};
export type StudyResponse = { study: Study; warnings: string[] };
export type Question = {
  id: string;
  label: string;
  question: string;
  answer?: string | null;
  outcome: Outcome;
  confidence: "high" | "medium" | "low" | "none";
  confidence_note?: string | null;
  evidence: { study: string; chart?: string | null }[];
  assumptions: string[];
  limitations: string[];
};
export type Term = { term: string; name?: string | null; definition: string };
export type StudyIndex = {
  status: "example" | "pilot" | "final";
  question: string;
  answer?: string | null;
  outcome: Outcome;
  synthetic_note?: string | null;
  questions: Question[];
  glossary: Term[];
};
export type StudyCatalog = {
  directory: string;
  index: StudyIndex | null;
  studies: string[];
  problems: { file: string; message: string }[];
};

const digits = (n: number) =>
  n.toLocaleString("en", { maximumSignificantDigits: 3 });
/** Three significant digits: enough to compare, short enough to read in a chart. */
export function quantity(value: unknown, unit = ""): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "N/A";
  if (unit !== "s") return digits(value) + (unit ? " " + unit : "");
  const size = Math.abs(value);
  if (size === 0) return "0 s";
  // Compare the rounded value, so 999.9 ms reads as 1 s.
  if (Number(size.toPrecision(3)) >= 1) return digits(value) + " s";
  if (Number((size * 1e3).toPrecision(3)) >= 1)
    return digits(value * 1e3) + " ms";
  return digits(value * 1e6) + " µs";
}
export const coordinate = (value: number | string | undefined, unit = "") =>
  value === undefined
    ? "any"
    : typeof value === "string"
      ? value
      : quantity(value, unit);

/** The middle of the runs; a deterministic point has one value, stored as p50 or mean. */
export function typical(point: Point, metric: string): number | null {
  const s = point.metrics[metric];
  return s ? (s.p50 ?? s.mean ?? null) : null;
}

/** The value a limit is checked against, or why there is none. */
export function judged(
  point: Point,
  metric: string,
  limit: Limit,
  statistic: string,
): { value: number | null; statistic: string; reason?: string } {
  if (!point.n_success)
    return { value: null, statistic, reason: "no run finished" };
  if (!point.stochastic)
    return { value: typical(point, metric), statistic: "single value" };
  // For a lower limit the bad tail is the low one.
  const tail =
    limit.min != null && statistic === "p95" ? "p05" : (statistic as Statistic);
  const value = point.metrics[metric]?.[tail as Statistic] ?? null;
  return {
    value,
    statistic: tail,
    reason:
      value === null
        ? `${point.n_success} runs are too few for a ${tail}`
        : undefined,
  };
}

export type Verdict = { state: "meets" | "misses" | "unknown"; reason: string };
/**
 * A point meets a threshold only if every limit holds. Runs that did not finish have no
 * value, so they count against what a percentile of the finished runs can show.
 */
export function judge(
  point: Point,
  threshold: Threshold,
  study: Pick<Study, "metrics" | "threshold_statistic">,
): Verdict {
  const open: string[] = [];
  for (const limit of threshold.limits) {
    const info = study.metrics.find((m) => m.key === limit.metric);
    const name = info?.label ?? limit.metric;
    const found = judged(point, limit.metric, limit, study.threshold_statistic);
    if (found.value === null) {
      open.push(`${name}: ${found.reason ?? "not recorded"}`);
      continue;
    }
    const bound = limit.max ?? limit.min;
    if (
      (limit.max != null && found.value > limit.max) ||
      (limit.min != null && found.value < limit.min)
    )
      return {
        state: "misses",
        reason: `${name} ${quantity(found.value, info?.unit)} is ${limit.max != null ? "above" : "below"} ${quantity(bound, info?.unit)}`,
      };
  }
  const share = /^p\d+$/.test(study.threshold_statistic)
    ? Number(study.threshold_statistic.slice(1)) / 100
    : 1;
  if (point.n_failed && point.n_success / point.n_runs < share)
    open.push(`${point.n_failed} of ${point.n_runs} runs did not finish`);
  return open.length
    ? { state: "unknown", reason: open.join("; ") }
    : { state: "meets", reason: "all limits hold" };
}

export type Overrides = Record<string, number>;
export const overrideKey = (threshold: string, metric: string) =>
  threshold + "/" + metric;
export function withOverrides(
  thresholds: Threshold[],
  overrides: Overrides,
): Threshold[] {
  return thresholds.map((t) => ({
    ...t,
    limits: t.limits.map((l) => {
      const value = overrides[overrideKey(t.id, l.metric)];
      if (value === undefined) return l;
      return l.max != null ? { ...l, max: value } : { ...l, min: value };
    }),
  }));
}

/** A variable the point does not name has no effect on it, so it fits any value. */
export const fits = (x: Coordinate, where: Coordinate) =>
  Object.entries(where).every(([k, v]) => x[k] === undefined || x[k] === v);
export function chartPoints(study: Study, chart: ChartInfo): Point[] {
  return study.points.filter(
    (p) =>
      (!chart.series || chart.series.includes(p.series)) &&
      fits(p.x, chart.where),
  );
}
export function order(values: (number | string)[]): (number | string)[] {
  const unique = [...new Set(values)];
  // Text keeps the order of the file, which is the order its author chose.
  return unique.every((v) => typeof v === "number")
    ? (unique as number[]).sort((a, b) => a - b)
    : unique;
}

/** How many times better the median is than the baseline at the same conditions. */
export function againstBaseline(
  study: Study,
  point: Point,
  metric: string,
): { ratio: number; baseline: SeriesInfo } | null {
  const own = study.series.find((s) => s.key === point.series);
  const info = study.metrics.find((m) => m.key === metric);
  if (!info || own?.role === "baseline") return null;
  for (const baseline of study.series.filter((s) => s.role === "baseline")) {
    const base = study.points.find(
      (p) => p.series === baseline.key && fits(p.x, point.x),
    );
    const a = typical(point, metric),
      b = base ? typical(base, metric) : null;
    if (a && b)
      return { ratio: info.better === "lower" ? b / a : a / b, baseline };
  }
  return null;
}
export function ratioText(ratio: number, unit: string): string {
  const words = unit === "s" ? ["faster", "slower"] : ["higher", "lower"];
  const value = ratio >= 1 ? ratio : 1 / ratio;
  return Number(value.toPrecision(3)) === 1
    ? "same"
    : `${digits(value)}× ${words[ratio >= 1 ? 0 : 1]}`;
}

/** Validated with the palette checker against both card surfaces, in this order. */
export const seriesColors = {
  dark: [
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
  ],
  light: [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
  ],
};
/**
 * Parts of a token's time, by position. Found by searching the same eight hues for the
 * order in which parts that touch in practice are easiest to tell apart.
 */
const partOrder = [6, 7, 2, 3, 4, 1];
export function partColor(
  parts: { key: string }[],
  key: string,
  theme: "dark" | "light",
): string {
  const i = parts.findIndex((p) => p.key === key);
  return key.startsWith("other") || i >= partOrder.length
    ? theme === "dark"
      ? "#7d8fa1"
      : "#8b9cad"
    : seriesColors[theme][partOrder[i]];
}
/** One color per series key over the whole page, whatever a chart or filter shows. */
export function colorSlots(studies: Study[]): Record<string, number> {
  const slots: Record<string, number> = {};
  for (const study of studies)
    for (const { key } of study.series)
      slots[key] ??= Object.keys(slots).length;
  return slots;
}

/** Largest relative gap between predictions and the median of the simulated points. */
export function predictionGap(
  study: Study,
  points: Point[],
  metric: string,
): { gap: number; compared: number } | null {
  const gaps = study.predictions.flatMap((prediction) => {
    if (prediction.metric !== metric || prediction.value === null) return [];
    return points
      .filter(
        (p) =>
          p.series === prediction.series &&
          fits(prediction.x, p.x) &&
          fits(p.x, prediction.x),
      )
      .flatMap((p) => {
        const value = typical(p, metric);
        return value ? [Math.abs(prediction.value! - value) / value] : [];
      });
  });
  return gaps.length ? { gap: Math.max(...gaps), compared: gaps.length } : null;
}
