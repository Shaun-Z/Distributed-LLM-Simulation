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
  like?: string | null;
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
  /** Null when the sample is too small to bound this side. */
  low: number | null;
  high: number | null;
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
  /** Only a simulation has runs behind it; a calculation is marked on the page. */
  explanations: { text: string; basis: "simulation" | "calculation" }[];
  evidence: { study: string; chart?: string | null; main?: boolean }[];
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
  if (unit === "share") return `${digits(value * 100)}%`;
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

/** A share of the runs has an interval, but no median and no tail. */
export function shareOfRuns(point: Point, metric: string) {
  const s = point.metrics[metric];
  if (!point.stochastic || s?.p50 != null || s?.mean == null) return null;
  return s.ci?.find((c) => c.statistic === "mean") ?? null;
}

export type Verdict = {
  state: "meets" | "misses" | "unknown";
  reason: string;
  /** What decides a result other than "meets": labels of metrics, or a lack of data. */
  because: string[];
  /** Random points only: runs that met every limit at once, of all that were planned. */
  share?: { met: number; runs: number; low: number; high: number };
};

/** P(X <= k) for X binomial(n, p), summed in logarithms so that large n do not underflow. */
function binomialCdf(k: number, n: number, p: number): number {
  if (k >= n || p <= 0) return 1;
  if (k < 0 || p >= 1) return 0;
  let term = n * Math.log1p(-p),
    total = Math.exp(term);
  for (let i = 1; i <= k; i++) {
    term += Math.log((n - i + 1) / i) + Math.log(p) - Math.log1p(-p);
    total += Math.exp(term);
  }
  return Math.min(1, total);
}
/** Exact (Clopper-Pearson) 95% interval for a share of k out of n. */
export function shareInterval(k: number, n: number): [number, number] {
  const solve = (below: (p: number) => boolean) => {
    let low = 0,
      high = 1;
    for (let i = 0; i < 60; i++) {
      const middle = (low + high) / 2;
      if (below(middle)) low = middle;
      else high = middle;
    }
    return (low + high) / 2;
  };
  return [
    k === 0 ? 0 : solve((p) => 1 - binomialCdf(k - 1, n, p) < 0.025),
    k === n ? 1 : solve((p) => binomialCdf(k, n, p) > 0.025),
  ];
}
/** The share of runs that has to meet every limit at once. */
export const required = 0.95;
export const percentText = (share: number) =>
  `${Number((100 * share).toFixed(1))}%`;

const holds = (value: number, limit: Limit) =>
  (limit.max == null || value <= limit.max) &&
  (limit.min == null || value >= limit.min);
/**
 * A deterministic point is its one run. At a random point each run either meets every limit
 * at once or fails, also when it did not finish; the point is decided only if the interval
 * of that share lies on one side of the required share. Percentiles do not decide it: two
 * of them can hold separately while fewer runs meet both.
 */
export function judge(
  point: Point,
  threshold: Threshold,
  study: Pick<Study, "metrics">,
): Verdict {
  const info = (limit: Limit) =>
    study.metrics.find((m) => m.key === limit.metric);
  const name = (limit: Limit) => info(limit)?.label ?? limit.metric;
  if (!point.stochastic) {
    if (!point.n_success)
      return {
        state: "unknown",
        reason: point.n_runs ? "no run finished" : "there is no run",
        because: [point.n_runs ? "unfinished runs" : "no run"],
      };
    const values = threshold.limits.map((limit) => ({
      limit,
      value: typical(point, limit.metric),
    }));
    const missed = values.filter(
      (v) => v.value !== null && !holds(v.value, v.limit),
    );
    if (missed.length)
      return {
        state: "misses",
        reason: missed
          .map(({ limit, value }) => {
            const upper = limit.max != null;
            const unit = info(limit)?.unit;
            return `${name(limit)} ${quantity(value, unit)} is ${upper ? "above" : "below"} ${quantity(limit.max ?? limit.min, unit)}`;
          })
          .join("; "),
        because: missed.map((v) => name(v.limit)),
      };
    const absent = values.filter((v) => v.value === null);
    return absent.length
      ? {
          state: "unknown",
          reason: absent
            .map((v) => `${name(v.limit)}: not recorded`)
            .join("; "),
          because: absent.map((v) => name(v.limit)),
        }
      : { state: "meets", reason: "all limits hold", because: [] };
  }

  const finished = point.runs.filter((r) => r.status === "SUCCESS");
  const complete =
    point.n_runs > 0 &&
    point.runs.length === point.n_runs &&
    finished.every((r) =>
      threshold.limits.every((l) => typeof r[l.metric] === "number"),
    );
  if (!complete)
    return {
      state: "unknown",
      reason: "the values of the single runs are not recorded",
      because: ["missing values of single runs"],
    };
  const failing = threshold.limits
    .map((limit) => ({
      name: name(limit),
      n: finished.filter((r) => !holds(r[limit.metric] as number, limit))
        .length,
    }))
    .filter((f) => f.n > 0)
    .sort((a, b) => b.n - a.n);
  const met = finished.filter((r) =>
    threshold.limits.every((l) => holds(r[l.metric] as number, l)),
  ).length;
  const runs = point.n_runs;
  const unfinished = runs - finished.length;
  const [low, high] = shareInterval(met, runs);
  const limits =
    threshold.limits.length === 1
      ? "the limit"
      : threshold.limits.length === 2
        ? "both limits"
        : "all limits";
  const detail = [
    ...failing.map((f) => `${f.name} missed in ${f.n}`),
    unfinished > 0 && `${unfinished} did not finish`,
  ].filter(Boolean);
  const state =
    low >= required ? "meets" : high < required ? "misses" : "unknown";
  return {
    state,
    reason:
      `${met} of ${runs} runs met ${limits}` +
      (detail.length ? ` (${detail.join(", ")})` : "") +
      `. The true share lies between ${percentText(low)} and ${percentText(high)} with 95% confidence` +
      (state === "unknown"
        ? `, which leaves open whether it reaches ${percentText(required)}`
        : `; ${percentText(required)} is required`),
    because:
      state === "unknown"
        ? ["too few runs to be sure"]
        : state === "misses"
          ? [
              // A limit missed now and then is not what keeps the point from passing.
              ...failing
                .filter((f) => f.n / runs > 1 - required)
                .map((f) => f.name),
              ...(unfinished / runs > 1 - required ? ["unfinished runs"] : []),
            ]
          : [],
    share: { met, runs, low, high },
  };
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

/** How many times better the median is than a baseline: at its best point, and at each. */
export type Comparison = {
  ratio: number;
  ratios: number[];
  baseline: SeriesInfo;
};
/**
 * Compares with each baseline at the same conditions, strongest baseline first: the gain
 * over a weak one alone would flatter the candidate. If only the baseline depends on a
 * variable, the point is compared with all of its values among the given points.
 */
export function againstBaselines(
  study: Study,
  point: Point,
  metric: string,
  among: Point[] = study.points,
): Comparison[] {
  const own = study.series.find((s) => s.key === point.series);
  const info = study.metrics.find((m) => m.key === metric);
  const value = typical(point, metric);
  if (!info || value === null || own?.role === "baseline") return [];
  return study.series
    .filter((s) => s.role === "baseline")
    .flatMap((baseline) => {
      const ratios = among
        .filter(
          (p) =>
            p.series === baseline.key &&
            // Without a run on either side there is no result to compare.
            (p.n_runs > 0 || point.n_runs > 0) &&
            // One side may leave variables open, not both, or nothing ties them together.
            fits(p.x, point.x) &&
            (covers(p.x, point.x) || covers(point.x, p.x)),
        )
        .flatMap((p) => {
          const base = typical(p, metric);
          if (base === null) return [];
          const [over, under] =
            info.better === "lower" ? [base, value] : [value, base];
          // A share can be zero on both sides, which is no difference.
          return [over === under ? 1 : over / under];
        });
      return ratios.length
        ? [{ ratio: Math.min(...ratios), ratios, baseline }]
        : [];
    })
    .sort((a, b) => a.ratio - b.ratio);
}
const covers = (x: Coordinate, other: Coordinate) =>
  Object.keys(other).every((key) => x[key] !== undefined);
/** Inputs are assumed figures, so a smaller difference than this says nothing. */
export const sameWithin = 0.05;
/** 1 if better than the baseline, -1 if worse, 0 if about the same. */
export const standing = (ratio: number): -1 | 0 | 1 => {
  // Rounded as it is shown, so that a count never contradicts the ratio next to it.
  const apart = Number((ratio >= 1 ? ratio : 1 / ratio).toPrecision(3));
  return apart <= 1 + sameWithin ? 0 : ratio > 1 ? 1 : -1;
};
const words = (unit: string) =>
  unit === "s" ? ["slower", "faster"] : ["lower", "higher"];
const times = (ratio: number) => digits(ratio >= 1 ? ratio : 1 / ratio) + "×";
export function ratioText(ratio: number, unit: string): string {
  const side = standing(ratio);
  const plain = words(unit)[side > 0 ? 1 : 0];
  // Zero has no multiple.
  if (ratio === 0 || ratio === Infinity)
    return `${plain} (one of them is zero)`;
  return side === 0
    ? "about the same"
    : `${times(ratio)} ${words(unit)[side > 0 ? 1 : 0]}`;
}

/** "1.8× faster", or the range when the baseline has several points to compare with. */
export function rangeText(ratios: number[], unit: string): string {
  const ends = [Math.min(...ratios), Math.max(...ratios)];
  const [low, high] = ends.map((r) => ratioText(r, unit));
  if (low === high) return low;
  const [worst, best] = ends.map(standing);
  if (worst !== best || worst === 0 || ends[0] === 0 || ends[1] === Infinity)
    return `${low} to ${high}`;
  const [near, far] = worst > 0 ? ends : [...ends].reverse();
  return `${times(near)} to ${ratioText(far, unit)}`;
}
/** How a series stands against a baseline over several points, count first. */
export function standingText(ratios: number[], unit: string) {
  const n = ratios.length;
  const count = (side: number) =>
    ratios.filter((r) => standing(r) === side).length;
  const [worse, same, better] = [count(-1), count(0), count(1)];
  if (n === 1 || same === n)
    return { headline: rangeText(ratios, unit), range: "" };
  const at = (k: number) => (k === n ? `at all ${n}` : `at ${k} of ${n}`);
  const headline = better
    ? `${words(unit)[1]} ${at(better)}`
    : same
      ? `about the same ${at(same)}, otherwise ${words(unit)[0]}`
      : `${words(unit)[0]} ${at(worse)}`;
  return { headline, range: rangeText(ratios, unit) };
}

/** Labels for a logarithmic axis: powers of ten alone leave a short range almost bare. */
export function logTicks(low: number, high: number): number[] {
  const decades = Math.log10(high / low);
  const steps = decades < 2.5 ? [1, 2, 5] : [1];
  const every = decades < 8 ? 1 : 2;
  const ticks: number[] = [];
  for (let e = Math.floor(Math.log10(low)); 10 ** e <= high; e += every)
    for (const s of steps) {
      const tick = Number((s * 10 ** e).toPrecision(1));
      if (tick >= low && tick <= high) ticks.push(tick);
    }
  return ticks;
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
 * Parts of a token's time. Each keeps its color in every study, whatever other parts that
 * study has. Chosen by searching the same hues for the order in which parts that touch in
 * practice are easiest to tell apart. The first hue is left to the series.
 */
const partColors: Record<string, number> = {
  memory_read_s: 1,
  arithmetic_s: 2,
  operator_launch_s: 3,
  weight_loading_s: 4,
  host_copy_s: 5,
  network_transfer_s: 6,
  network_latency_s: 7,
};
export function partColor(
  parts: { key: string }[],
  key: string,
  theme: "dark" | "light",
): string {
  const taken = parts.map((p) => partColors[p.key]);
  const free = Object.values(partColors).filter((i) => !taken.includes(i));
  const unnamed = parts.filter(
    (p) => !(p.key in partColors) && !p.key.startsWith("other"),
  );
  const index =
    partColors[key] ?? free[unnamed.findIndex((p) => p.key === key)];
  return index === undefined
    ? theme === "dark"
      ? "#7d8fa1"
      : "#8b9cad"
    : seriesColors[theme][index];
}
/**
 * The requests that the runs of a point had to serve, if the runs say so and agree. Runs
 * of machines that work apart give the load of each one.
 */
export function loadBehind(point: Point): string | null {
  const texts = new Set(
    point.runs.map((run) => {
      const { batch_size: size, requests_in_flight: batches } = run;
      if (typeof size !== "number" || typeof batches !== "number") return null;
      const load =
        size === 1
          ? `${batches} separate ${batches === 1 ? "request" : "requests"}`
          : `${batches} ${batches === 1 ? "batch" : "batches"} of ${size} requests`;
      return Number(run.devices_apart) > 1 ? `${load} per machine` : load;
    }),
  );
  return texts.size === 1 ? [...texts][0] : null;
}
/**
 * One color per series key over the whole page, whatever a chart or filter shows. With more
 * series than colors some share one, but never two that appear in the same chart.
 */
export function colorSlots(studies: Study[]): Record<string, number> {
  const charts = studies.flatMap((study) =>
    study.charts?.length
      ? study.charts.map((c) => c.series ?? study.series.map((s) => s.key))
      : [study.series.map((s) => s.key)],
  );
  // "like" names the same devices in another study, unless one chart shows both.
  const same = new Map<string, string>();
  for (const { key, like } of studies.flatMap((s) => s.series))
    if (like && like !== key) same.set(key, like);
  const named = (key: string) => same.get(key) ?? key;
  for (const chart of charts)
    for (const key of chart)
      if (chart.some((other) => other !== key && named(other) === named(key)))
        same.delete(key);
  const together = new Map<string, Set<string>>();
  for (const { key } of studies.flatMap((s) => s.series))
    if (!together.has(named(key))) together.set(named(key), new Set());
  for (const chart of charts)
    for (const key of chart)
      for (const other of chart)
        if (other !== key) together.get(named(key))?.add(named(other));
  const count = seriesColors.dark.length;
  const slots: Record<string, number> = {};
  const uses = Array<number>(count).fill(0);
  const keys = [...together.keys()];
  // With enough colors the order of the files decides; otherwise the most constrained first.
  if (keys.length > count)
    keys.sort((a, b) => together.get(b)!.size - together.get(a)!.size);
  for (const key of keys) {
    const near = [...together.get(key)!].map((k) => slots[k]);
    const clashes = (slot: number) => near.filter((s) => s === slot).length;
    let best = 0;
    for (let slot = 1; slot < count; slot++)
      if (
        clashes(slot) < clashes(best) ||
        (clashes(slot) === clashes(best) && uses[slot] < uses[best])
      )
        best = slot;
    slots[key] = best;
    uses[best]++;
  }
  for (const key of same.keys()) slots[key] = slots[named(key)];
  return slots;
}

/** Groups of series whose values agree everywhere, so that one line hides the others. */
export function hidden(
  study: Study,
  points: Point[],
  metric: string,
): string[][] {
  const keys = study.series
    .map((s) => s.key)
    .filter((k) => points.some((p) => p.series === k));
  const pairs = keys.flatMap((a, i) =>
    keys.slice(i + 1).flatMap((b): [string, string][] => {
      const pairs = points
        .filter((p) => p.series === a)
        .flatMap((p) =>
          points
            .filter((q) => q.series === b && fits(q.x, p.x))
            .map((q) => [typical(p, metric), typical(q, metric)]),
        )
        .filter((v): v is [number, number] => v[0] !== null && v[1] !== null);
      const same = pairs.every(
        ([x, y]) => Math.abs(x - y) <= 0.005 * Math.abs(x),
      );
      return pairs.length && same ? [[a, b]] : [];
    }),
  );
  const groups: string[][] = [];
  for (const [a, b] of pairs) {
    const group = groups.find((g) => g.includes(a) || g.includes(b));
    if (group) group.push(...[a, b].filter((k) => !group.includes(k)));
    else groups.push([a, b]);
  }
  return groups;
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
