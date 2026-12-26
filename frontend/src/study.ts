import type { DeviceFile, Origin } from "./hardware";
import type { LinkFile, LinkMap } from "./connections";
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
  /** How a setting reads in a sentence: "{value} computers in the chain". */
  phrase?: string | null;
  /** Words for text values, put in place of {value}. */
  values?: Record<string, string> | null;
  /** The order of the rows of dots, if it is not that of the points in the file. */
  order?: string[] | null;
};
export type Metric = Variable & { better: "lower" | "higher" };
export type SeriesInfo = {
  key: string;
  label: string;
  role: "candidate" | "baseline" | "control" | "reference";
  baseline_id?: string | null;
  definition?: string | null;
  like?: string | null;
  compare_with?: string | null;
  /** Draws the line dashed, to tell two settings of the same devices apart. */
  dashed?: boolean;
  /** Keys in devices.json of the devices that its runs use. */
  devices?: string[] | null;
  /** Why its settings are a guess, such as a way of working that no known program has. */
  assumed?: string | null;
  /** The mark for it, where "assumed" would not say what is: "not tried here". */
  assumed_short?: string | null;
  /** What was run, if its points are runs of a real program instead of simulated ones. */
  measured?: string | null;
  /** Published pages about this way of working, such as a test of its program. */
  sources?: { title: string; url: string; note?: string | null }[];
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
  /** The same setting on devices as slow as published runs; metrics end in "_slow". */
  slow_runs?: StudyRun[] | null;
  /** Keys of `limiters`: what keeps this setting from being faster. */
  limited_by?: string | null;
  limited_by_slow?: string | null;
  /** Taken from a publication or worked out with a formula, so there is no run. */
  basis?: "published" | "calculated" | null;
  /** How the values were put together, if the runs are parts of one result. */
  composed?: string | null;
  note?: string | null;
  /** How the requests were grouped, for a point without runs that could say so. */
  load?: { batch_size: number; requests_in_flight: number } | null;
  /** The same setting with other figures for the devices or for the link. */
  also?: Variant[];
  /** Which end of an assumed range the main value stands for, such as "7 ms a message". */
  main_name?: string | null;
  /** A choice made for this point, such as how its requests were grouped. */
  setting_name?: string | null;
  /** The same point with the other choices; for the tables, not for the charts. */
  other_settings?: (Omit<Variant, "key"> & { label: string })[];
};
export type Variant = {
  key: "slower_devices" | "link_low" | "link_high" | "link_low_slower";
  /** What differs, if it is not what the key says: in a sentence, and in a table. */
  words?: string | null;
  name?: string | null;
  metrics: Record<string, Summary | null>;
  runs?: StudyRun[];
  basis?: "calculated" | null;
  composed?: string | null;
  note?: string | null;
};
const keyWords: Record<Variant["key"], string> = {
  slower_devices: "with slower devices",
  link_low: "with the slowest published figures of the link",
  link_high: "with the fastest published figures of the link",
  link_low_slower: "with slower devices and the slowest figures of the link",
};
/** How another value of a point differs from the main one. */
export const variantWords = (v: Pick<Variant, "key" | "words">) =>
  v.words || keyWords[v.key];
const keyNames: Record<Variant["key"], string> = {
  slower_devices: "slower devices",
  link_low: "slow end of the link",
  link_high: "fast end of the link",
  link_low_slower: "slower devices, slow end",
};
/** The same in a table, where there is little room. */
export const variantNames = (v: Pick<Variant, "key" | "name">) =>
  v.name || keyNames[v.key];
/**
 * What the thin line on a bar covers besides the main value. Values with a name of their own
 * are named by it, against the end that the main value stands for.
 */
export function rangeWords(
  found: (Pick<Variant, "key" | "name"> & { main?: string | null })[],
) {
  const has = (key: Variant["key"]) =>
    found.some((v) => v.key === key && !v.name);
  const own = found.flatMap((v) =>
    v.name ? [v.main ? `${v.name} instead of ${v.main}` : v.name] : [],
  );
  const both = has("link_low_slower");
  const ends = [
    (has("link_low") || both) && "slowest",
    has("link_high") && "fastest",
  ].filter(Boolean);
  return [
    (has("slower_devices") || both) && "slower devices",
    ends.length && `the ${ends.join(" and ")} published figures of the link`,
    ...new Set(own),
  ]
    .filter(Boolean)
    .join(", and ");
}
/** A setting without a point, and why. */
export type Gap = {
  series: string;
  x: Coordinate;
  why: "impossible" | "not_run";
  /** Short words of its own for the empty place, instead of those for `why`. */
  words?: string | null;
  reason: string;
  /** The best share that was reached and the share that is needed, if none is enough. */
  reached?: number | null;
  needed?: number | null;
  /** False if the setting has no meaning here, which is no failure. */
  applies?: boolean | null;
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
/** A value with a meaning of its own, and what it means to lie on either side of it. */
export type ReferenceLine = {
  y?: number | null;
  /** Only where the horizontal axis is a metric as well. */
  x?: number | null;
  label: string;
  note?: string | null;
  sources?: string[];
  above?: string | null;
  below?: string | null;
};
/** A setting that a reader can switch a chart to. */
export type Choice = {
  where: Coordinate;
  title?: string | null;
  reading?: string | null;
  series?: string[] | null;
  /** Why there is nothing to show for this setting. */
  missing?: string | null;
};
export type ChartInfo = {
  /** The first one is shown at first. */
  choose?: Choice[];
  id: string;
  title: string;
  reading?: string | null;
  kind: "line" | "breakdown" | "heatmap" | "ranking" | "tradeoff" | "map";
  metric?: string | null;
  /** A second time to mark on the bars of a breakdown. */
  mark?: string | null;
  /** The order of the bars of a breakdown: that of the series, or shortest first. */
  sort?: "series" | "value" | null;
  /** A variable, but a metric in a "tradeoff". */
  x: string;
  y?: string | null;
  /** The variable whose values are the curves of a "tradeoff"; without it, the series are. */
  curves?: string | null;
  /** The two metrics of a "tradeoff" on slower devices. */
  slow?: { x: string; metric: string } | null;
  where: Coordinate;
  series?: string[] | null;
  /** Of a "map": one for each group of computers and number of users. */
  maps?: LinkMap[];
  x_scale: Scale;
  y_scale: "log" | "linear";
  reference_lines?: ReferenceLine[];
  /** Two series that are the ends of one bar in each row, such as from which load to which. */
  range?: { start: string; end: string; label: string } | null;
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
  /** Set if the devices stand for real products. */
  hardware_basis?: { kind: string; note: string; devices: string[] } | null;
  /** Keys in links.json of the links between the computers that its runs use. */
  links?: string[];
  sample_unit?: string | null;
  /** The method, if its runs do not come from the engine: they have no page of their own. */
  simulation?: { name: string; note: string } | null;
  provenance: Record<string, unknown>;
  variables: Variable[];
  metrics: Metric[];
  series: SeriesInfo[];
  primary_baseline?: string | null;
  thresholds: Threshold[];
  threshold_statistic: string;
  fixed: ({
    label: string;
    value: string | number;
    unit?: string | null;
  } & Origin)[];
  assumptions: string[];
  limitations: string[];
  charts: ChartInfo[];
  breakdown_components: {
    key: string;
    label: string;
    definition?: string | null;
  }[];
  breakdown_of?: string | null;
  /** What can limit a setting, and how that was found. */
  limiters?: { key: string; label: string; definition?: string | null }[];
  limiters_basis?: "simulation" | "calculation" | null;
  points: Point[];
  gaps?: Gap[];
  predictions: Prediction[];
};
export type StudyResponse = { study: Study; warnings: string[] };
export type Question = {
  id: string;
  label: string;
  group?: string | null;
  question: string;
  answer?: string | null;
  outcome: Outcome;
  confidence: "high" | "medium" | "low" | "none";
  confidence_note?: string | null;
  /** Only a simulation has runs behind it; a calculation is marked on the page. */
  explanations: {
    text: string;
    basis: "simulation" | "calculation" | "program";
  }[];
  evidence: { study: string; chart?: string | null; main?: boolean }[];
  assumptions: string[];
  limitations: string[];
};
export type Term = {
  term: string;
  name?: string | null;
  definition: string;
  /** Where the word has this meaning, if not on the whole page. */
  questions?: string[] | null;
};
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
  devices?: DeviceFile | null;
  links?: LinkFile | null;
  studies: string[];
  problems: { file: string; message: string }[];
};

const digits = (n: number) =>
  n.toLocaleString("en", { maximumSignificantDigits: 3 });
/** Units of one thing are stored in the singular; nearly every value needs the plural. */
export const plural = (unit: string) =>
  unit.replace(/^token(?=\/|$)/, "tokens");
/** Three significant digits: enough to compare, short enough to read in a chart. */
export function quantity(value: unknown, unit = ""): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "N/A";
  if (unit === "share") {
    const percent = value * 100;
    // Closer to none or to all than this, more digits would only look exact.
    if (percent > 0 && percent < 0.01) return "<0.01%";
    if (percent < 100 && percent > 99.99) return ">99.99%";
    // Nearly all is not all: 99.988% must not read as 100%.
    return percent < 100 && Number(percent.toPrecision(3)) === 100
      ? `${Number(percent.toFixed(Math.floor(-Math.log10(2 * (100 - percent))) + 1))}%`
      : `${digits(percent)}%`;
  }
  if (unit === "×") return digits(value) + unit;
  if (unit !== "s")
    // "1 token/s", but "1.5 tokens/s".
    return (
      digits(value) +
      (unit ? " " + (digits(value) === "1" ? unit : plural(unit)) : "")
    );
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
      : unit === "s"
        ? quantity(value, unit)
        : // What was set is shown as it was set, not rounded like a result.
          value.toLocaleString("en", { maximumSignificantDigits: 6 }) +
          (unit ? " " + (value === 1 ? unit : plural(unit)) : "");

/** In the middle of a sentence, but "SSD" and "TPOT" stay as they are. */
export const lower = (label: string) =>
  /^[A-Z][a-z]/.test(label) ? label[0].toLowerCase() + label.slice(1) : label;

/** A setting in the middle of a sentence: "one-way delay 30 ms", or as the study words it. */
export const phrase = (
  variable: Pick<Variable, "label" | "unit" | "phrase" | "values">,
  value: number | string | undefined,
) => {
  const shown =
    (typeof value === "string" && variable.values?.[value]) ||
    coordinate(value, variable.unit);
  return variable.phrase
    ? variable.phrase.replaceAll("{value}", shown)
    : `${lower(variable.label)} ${shown}`;
};

/** "1×: Equally fast (above: sharing is faster)", for the legend and for screen readers. */
export const referenceText = (line: ReferenceLine, unit = "") => {
  const sides = [
    line.above && `above: ${line.above}`,
    line.below && `below: ${line.below}`,
  ].filter(Boolean);
  return (
    `${quantity(line.y ?? line.x, unit)}: ${line.label}` +
    (sides.length ? ` (${sides.join("; ")})` : "")
  );
};

/** The middle of the runs; a deterministic point has one value, stored as p50 or mean. */
export function typical(point: Point, metric: string): number | null {
  const s = point.metrics[metric];
  return s ? (s.p50 ?? s.mean ?? null) : null;
}

/** What two results are compared by: the middle of the runs, or the slow end of them. */
export type Compared = "p50" | "p95";
const comparedNames: Record<Compared, string> = {
  p50: "Median",
  p95: "95th percentile",
};
/** What the first of them is called: some studies give the mean of the runs instead. */
export const comparedName = (by: Compared, points: Point[], metric: string) =>
  by === "p50" && points.some((p) => meanOfRuns(p, metric))
    ? "Mean"
    : comparedNames[by];
/**
 * One value found from all runs together, such as the highest load at which enough requests
 * are answered: it has an interval, but no run has a value of its own.
 */
export function fromAllRuns(point: Point, metric: string) {
  const s = point.metrics[metric];
  return (
    !!meanOfRuns(point, metric) &&
    !rangeOfRuns(point, metric) &&
    s?.min == null &&
    s?.max == null
  );
}
/** The value a comparison uses. A single run without chance is its own median and tail. */
const compared = (point: Point, metric: string, by: Compared) =>
  by === "p95" && point.stochastic
    ? (point.metrics[metric]?.p95 ?? null)
    : typical(point, metric);
/** Whether a chart shows a tail next to the median, so that each needs its own comparison. */
export const hasTail = (points: Point[], metric: string) =>
  points.some((p) => p.stochastic && p.metrics[metric]?.p95 != null);

/**
 * How far each label moves up so that none lies on another, in pixels. They keep the order of
 * their lines, and the lowest stays level with its own.
 */
export function stacked(labels: { at: number; size: number }[]) {
  const moves = labels.map(() => 0);
  const order = labels.map((_, i) => i).sort((a, b) => labels[a].at - labels[b].at); // prettier-ignore
  order.slice(1).forEach((i, k) => {
    const below = order[k];
    const least =
      labels[below].at + moves[below] + (labels[below].size + labels[i].size) / 2; // prettier-ignore
    moves[i] = Math.max(0, least - labels[i].at);
  });
  return moves;
}

/** Only the engine splits models; other simulations and formulas can be about anything. */
export const hasEngineRuns = (study: Study) =>
  !study.simulation && study.points.some((p) => p.n_runs > 0);

/** A value that was worked out from the results, so there is no run that produced it. */
export const calculated = (point: Point, metric: string) =>
  point.n_runs > 0 &&
  point.metrics[metric]?.n === 0 &&
  typical(point, metric) !== null;

/** How far above its bar a number stands, in pixels, so that no line runs through it. */
export function liftOver(
  value: number,
  lines: number[],
  pixel: (v: number) => number,
) {
  let distance = 5;
  for (const y of [...lines].sort((a, b) => a - b)) {
    const gap = pixel(y) - pixel(value);
    if (y >= value && gap > distance - 3 && gap < distance + 16)
      distance = gap + 5;
  }
  return distance;
}

/** The interval of a mean that a study gives instead of a median. */
function intervalOfMean(point: Point, metric: string) {
  const s = point.metrics[metric];
  if (!point.stochastic || s?.p50 != null || s?.mean == null) return null;
  return s.ci?.find((c) => c.statistic === "mean") ?? null;
}
const countsRuns = (metric: string) => metric.startsWith("within_");
/** A share of the runs has an interval, but no median and no tail. */
export const shareOfRuns = (point: Point, metric: string) =>
  countsRuns(metric) ? intervalOfMean(point, metric) : null;
/** Any other metric whose study wants its runs to be read by their mean. */
export const meanOfRuns = (point: Point, metric: string) =>
  countsRuns(metric)
    ? null
    : (rangeOfRuns(point, metric) ?? intervalOfMean(point, metric));
/**
 * The range that holds most of the runs around their mean, if the study gives it. A single
 * run is to be seen next to this one, not next to the much narrower interval of the mean.
 */
export function rangeOfRuns(point: Point, metric: string) {
  const s = point.metrics[metric];
  const range = s?.ci?.find((c) => c.statistic === "runs");
  return point.stochastic && s?.p50 == null && s?.mean != null && range
    ? range
    : null;
}
/** "95% interval" of the mean, or "95% of runs". */
export const intervalName = (i: Interval) =>
  `${Math.round(i.level * 100)}% ${i.statistic === "runs" ? "of runs" : "interval"}`;

/** An interval in words; a value found from few runs may have no upper end. */
export const intervalWords = (
  i: { low?: number | null; high?: number | null },
  unit: string,
) =>
  i.high == null
    ? i.low == null
      ? "no bounds"
      : `${quantity(i.low, unit)} or more`
    : i.low == null
      ? `${quantity(i.high, unit)} or less`
      : `${quantity(i.low, unit)} to ${quantity(i.high, unit)}`;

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

/** What the verdicts need to know of a study. */
type Judged = Pick<Study, "metrics"> & Partial<Pick<Study, "charts">>;
/**
 * The calculated time that the bar charts of a study mark beside the simulated time per
 * token. The decode speed is the inverse of that time, so it has the same second value.
 */
export const secondOf = (study: Partial<Pick<Study, "charts">>, key: string) =>
  key === "tpot_s" || key === "decode_tokens_per_s"
    ? (study.charts?.find((c) => c.mark)?.mark ?? undefined)
    : undefined;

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
  study: Judged,
): Verdict {
  const info = (limit: Limit) =>
    study.metrics.find((m) => m.key === limit.metric);
  const name = (limit: Limit) => info(limit)?.label ?? limit.metric;
  if (!point.stochastic) {
    if (!point.n_success && !point.basis)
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
    // Where another value of the same setting lies on the other side of a limit, the main
    // value alone does not decide.
    const split = threshold.limits.flatMap((limit) => {
      const value = typical(point, limit.metric);
      const other =
        value !== null &&
        variantsOf(point, limit.metric).find(
          (v) => holds(v.value, limit) !== holds(value, limit),
        );
      return other ? [{ limit, value, other }] : [];
    });
    if (
      split.length &&
      missed.every((m) => split.some((s) => s.limit === m.limit))
    )
      return {
        state: "unknown",
        reason: split
          .map(({ limit, value, other }) => {
            const unit = info(limit)?.unit;
            const main = point.main_name ? `with ${point.main_name} ` : "";
            const side = (v: number) => (holds(v, limit) ? "within" : "outside"); // prettier-ignore
            return `${name(limit)} ${quantity(value, unit)} ${main}is ${side(value)} the limit, but ${side(other.value)} it at ${quantity(other.value, unit)} ${variantWords(other)}`;
          })
          .join("; "),
        because: split.map((s) => name(s.limit)),
      };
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
    const unsure = threshold.limits.filter((limit) => {
      const second = secondOf(study, limit.metric);
      const value =
        second && limit.metric === "tpot_s" && typical(point, second);
      return typeof value === "number" && !holds(value, limit);
    });
    if (!absent.length && unsure.length)
      return {
        state: "unknown",
        reason: unsure
          .map((limit) => {
            const second = { ...limit, metric: secondOf(study, limit.metric)! };
            const unit = info(limit)?.unit;
            return `The simulated ${quantity(typical(point, limit.metric), unit)} is within the limit, but ${name(second)} is ${quantity(typical(point, second.metric), unit)}`;
          })
          .join("; "),
        because: unsure.map(name),
      };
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

/** What the limits ask of one metric, in words that follow the reader's own limits. */
export function limitSentence(
  original: Threshold[],
  overrides: Overrides,
  metric: Metric,
): string | null {
  const parts = withOverrides(original, overrides).flatMap((t) =>
    t.limits
      .filter((l) => l.metric === metric.key)
      .map((l) => {
        const own = overrides[overrideKey(t.id, l.metric)] !== undefined;
        return `${t.label} needs at ${l.max != null ? "most" : "least"} ${quantity(l.max ?? l.min, metric.unit)}${own ? " (your limit)" : ""}`;
      }),
  );
  return parts.length ? parts.join(", ") + "." : null;
}
/** The author's reading hints, without sentences that repeat limits the reader can change. */
export const readingWithoutLimits = (
  reading: string,
  thresholds: Threshold[],
) =>
  reading
    .split(/(?<=\.)\s+/)
    .filter((sentence) => !thresholds.some((t) => sentence.includes(t.label)))
    .join(" ");
/** Whether a question rests on limits that the reader has changed. */
export const answeredOtherwise = (
  question: Question,
  studies: Study[],
  overrides: Overrides,
) =>
  studies
    .filter((s) => question.evidence.some((e) => e.study === s.id))
    .some((s) =>
      s.thresholds.some((t) =>
        t.limits.some(
          (l) => overrides[overrideKey(t.id, l.metric)] !== undefined,
        ),
      ),
    );
/** Metrics for which a later, laxer set of limits has become stricter than an earlier one. */
export function swapped(original: Threshold[], overrides: Overrides) {
  const now = withOverrides(original, overrides);
  const found: { strict: string; lax: string; metric: string }[] = [];
  original.forEach((a, i) =>
    original.slice(i + 1).forEach((b, k) =>
      a.limits.forEach((l, n) => {
        const m = b.limits.findIndex((other) => other.metric === l.metric);
        if (m < 0 || (l.max == null) !== (b.limits[m].max == null)) return;
        const apart = (x: Limit, y: Limit) =>
          x.max != null ? y.max! - x.max : x.min! - y.min!;
        if (
          apart(l, b.limits[m]) >= 0 &&
          apart(now[i].limits[n], now[i + 1 + k].limits[m]) < 0
        )
          found.push({ strict: a.label, lax: b.label, metric: l.metric });
      }),
    ),
  );
  return found;
}

/** "Time to first token at most 10 s, …", with the limits that apply now. */
export const limitWords = (
  { id, limits }: Threshold,
  overrides: Overrides,
  metrics: Metric[],
) =>
  limits
    .map((l) => {
      const info = metrics.find((m) => m.key === l.metric);
      const text = (v?: number | null) => quantity(v, info?.unit);
      const own = overrides[overrideKey(id, l.metric)];
      return (
        `${info?.label ?? l.metric} ${l.max != null ? "at most" : "at least"} ` +
        (own == null
          ? text(l.max ?? l.min)
          : `${text(own)} (your limit; the written answers use ${text(l.max ?? l.min)})`)
      );
    })
    .join(", ");

/** A variable the point does not name has no effect on it, so it fits any value. */
export const fits = (x: Coordinate, where: Coordinate) =>
  Object.entries(where).every(([k, v]) => x[k] === undefined || x[k] === v);
export const version = (chart: ChartInfo, c: Choice): ChartInfo => ({
  ...chart,
  title: c.title ?? chart.title,
  reading: c.reading ?? chart.reading,
  series: c.series ?? chart.series,
  where: { ...chart.where, ...c.where },
});
/** The chart itself, or one for each setting with values that it can be switched to. */
export const versions = (chart: ChartInfo): ChartInfo[] =>
  chart.choose?.length
    ? chart.choose.flatMap((c) => (c.missing ? [] : version(chart, c)))
    : [chart];
/** The choice with exactly these settings; not every combination has to be studied. */
export const chosen = (choices: Choice[], where: Coordinate) =>
  choices.findIndex((c) =>
    Object.entries(c.where).every(([k, v]) => where[k] === v),
  );
/** If every value comes from a formula, that is said once and not at each of them. */
export const allCalculated = (points: Point[]) =>
  points.length > 0 && points.every((p) => p.basis === "calculated");
export function chartPoints(study: Study, chart: ChartInfo): Point[] {
  return study.points.filter(
    (p) =>
      (!chart.series || chart.series.includes(p.series)) &&
      fits(p.x, chart.where),
  );
}
export const gapWords = {
  impossible: "not possible",
  not_run: "not simulated",
};
/** What stands in the empty place. */
export const gapText = (gap: Gap) => gap.words || gapWords[gap.why];
/** How near a setting without a value came: a near miss is not a clear failure. */
export const gapReached = (gap: Gap) =>
  gap.reached == null || gap.needed == null
    ? null
    : `at best ${quantity(gap.reached, "share")}, ${quantity(gap.needed, "share")} needed`;
/**
 * The settings of a chart that have a reason instead of a point. Named settings of random
 * runs keep a row in which nothing has a value: that nothing works there is a result.
 */
export const chartGaps = (study: Study, chart: ChartInfo, points: Point[]) =>
  (study.gaps ?? []).filter(
    (g) =>
      (!chart.series || chart.series.includes(g.series)) &&
      fits(g.x, chart.where) &&
      ((chart.kind === "line" &&
        typeof g.x[chart.x] === "string" &&
        points.length > 0 &&
        !drawnAsBars(chart, points)) ||
        points.some((p) => p.x[chart.x] === g.x[chart.x])),
  );
/** What is to be said beside a value that is not from one run. */
export const madeFrom = (p: Point) =>
  p.composed
    ? `from ${p.n_runs === 2 ? "two" : p.n_runs} runs`
    : p.basis === "calculated"
      ? "calculated"
      : "";
export function order(values: (number | string)[]): (number | string)[] {
  const unique = [...new Set(values)];
  // Text keeps the order of the file, which is the order its author chose.
  return unique.every((v) => typeof v === "number")
    ? (unique as number[]).sort((a, b) => a - b)
    : unique;
}

/** How many lines a text takes that wraps between words, at so many letters a line. */
export function linesOf(text: string, letters: number) {
  let lines = 1,
    used = 0;
  for (const { length } of text.split(" ")) {
    if (used && used + 1 + length > letters) {
      lines += 1;
      used = length;
    } else used += (used ? 1 : 0) + length;
  }
  return lines;
}

/** The other values of a point for one metric, as points of their own. */
export const variantsOf = (point: Point, metric: string) =>
  (point.also ?? []).flatMap((v) => {
    const own: Point = {
      ...point,
      metrics: v.metrics,
      runs: v.runs ?? [],
      n_runs: v.runs?.length ?? 0,
      basis: v.basis,
      composed: v.composed,
      note: v.note,
      also: undefined,
      main_name: undefined,
    };
    const value = typical(own, metric);
    return value === null
      ? []
      : [{ key: v.key, words: v.words, name: v.name, value, point: own }];
  });
/** The mark of a series that nobody has seen work this way, or nothing. */
export const assumedMark = (
  s?: Pick<SeriesInfo, "assumed" | "assumed_short">,
) => (s?.assumed ? s.assumed_short || "assumed" : "");
/** The end of an assumed range that all points of a series stand for, if they agree. */
export function sharedMain(points: Point[]): string | null {
  const names = new Set(points.map((p) => p.main_name ?? null));
  return names.size === 1 ? [...names][0] : null;
}
/** From the lowest to the highest value of a point, if it has more than one. */
export function rangeOf(point: Point, metric: string) {
  const main = typical(point, metric);
  const others = variantsOf(point, metric).map((v) => v.value);
  return main === null || !others.length
    ? null
    : { low: Math.min(main, ...others), high: Math.max(main, ...others) };
}
/**
 * Where to cut the bars of a metric that is better when it is low, or null. A few bars many
 * times as long as the rest would leave no room for the short ones, which are the good ones.
 */
export function cutOff(lengths: number[]): number | null {
  const sorted = lengths.filter((v) => v > 0).sort((a, b) => a - b);
  if (sorted.length < 3) return null;
  const middle = sorted[Math.floor((sorted.length - 1) / 2)];
  const kept = sorted.filter((v) => v <= 4 * middle).at(-1)!;
  return sorted.at(-1)! > 3 * kept ? kept : null;
}
/** The points that a breakdown has bars for, in the order it draws them. */
export function barsOf(study: Study, chart: ChartInfo, points: Point[]) {
  const xs = order(points.flatMap((p) => p.x[chart.x] ?? []));
  const place = (p: Point) =>
    p.x[chart.x] === undefined ? -1 : xs.indexOf(p.x[chart.x]);
  const turn = (p: Point) => study.series.findIndex((s) => s.key === p.series);
  const length = (p: Point) =>
    Object.values(p.breakdown ?? {}).reduce<number>((a, v) => a + (v ?? 0), 0);
  return points
    .filter((p) => Object.values(p.breakdown ?? {}).some((v) => v != null))
    .sort(
      (a, b) =>
        (chart.sort === "value" ? length(a) - length(b) : 0) ||
        place(a) - place(b) ||
        turn(a) - turn(b),
    );
}

/** The baseline that a series is compared with first. */
export const mainBaseline = (study: Study, key: string) =>
  study.series.find((s) => s.key === key)?.compare_with ??
  study.primary_baseline;

/** How many times better the median is than a baseline: at its best point, and at each. */
export type Comparison = {
  ratio: number;
  ratios: number[];
  /** The same ratios from the calculated times, where the study has them. */
  second: number[];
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
  by: Compared = "p50",
): Comparison[] {
  const own = study.series.find((s) => s.key === point.series);
  const info = study.metrics.find((m) => m.key === metric);
  const value = compared(point, metric, by);
  if (!info || value === null || own?.role === "baseline") return [];
  const main = mainBaseline(study, point.series);
  const other = secondOf(study, metric);
  const slower = other
    ? againstBaselines(study, point, other, among, by)
    : undefined;
  return study.series
    .filter((s) => s.role === "baseline")
    .flatMap((baseline) => {
      const ratios = among
        .filter(
          (p) =>
            p.series === baseline.key &&
            // Without a run on either side there is no result to compare, unless both
            // were calculated the same way.
            (p.n_runs > 0 ||
              point.n_runs > 0 ||
              (p.basis === "calculated" && point.basis === "calculated")) &&
            // One side may leave variables open, not both, or nothing ties them together.
            fits(p.x, point.x) &&
            (covers(p.x, point.x) || covers(point.x, p.x)),
        )
        .flatMap((p) => {
          const base = compared(p, metric, by);
          if (base === null) return [];
          const [over, under] =
            info.better === "lower" ? [base, value] : [value, base];
          // A share can be zero on both sides, which is no difference.
          return [over === under ? 1 : over / under];
        });
      const second =
        slower?.find((c) => c.baseline.key === baseline.key)?.ratios ?? [];
      return ratios.length
        ? [
            {
              ratio: Math.min(...ratios),
              ratios,
              second: second.length === ratios.length ? second : [],
              baseline,
            },
          ]
        : [];
    })
    .sort(
      (a, b) =>
        Number(b.baseline.key === main) - Number(a.baseline.key === main) ||
        a.ratio - b.ratio,
    );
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
/** The worse one first. Costs and electricity are better where they are lower. */
const words = (unit: string) =>
  unit === "s"
    ? ["slower", "faster"]
    : ["USD", "kWh"].includes(unit)
      ? ["higher", "lower"]
      : ["lower", "higher"];
/**
 * The unit whose words fit a metric: a share of failures is better where it is lower, as a
 * cost is, though its unit does not tell.
 */
export const wordedAs = ({ unit, better }: Pick<Metric, "unit" | "better">) =>
  better === "lower" && unit === "share" ? "USD" : unit;
/** Zero stands for a search that found nothing only where a speed was searched for. */
export const searched = ({ unit, better }: Pick<Metric, "unit" | "better">) =>
  better === "higher" && unit !== "share";
/** "faster", or "faster than one desktop": the baseline named after the word it belongs to. */
const beside = (side: number, unit: string, than?: string) =>
  side === 0
    ? "about the same" + (than ? ` as ${than}` : "")
    : words(unit)[side > 0 ? 1 : 0] + (than ? ` than ${than}` : "");
const times = (ratio: number) => digits(ratio >= 1 ? ratio : 1 / ratio) + "×";
export function ratioText(ratio: number, unit: string, than?: string): string {
  const side = standing(ratio);
  const plain = beside(side, unit, than);
  // Zero has no multiple.
  if (ratio === 0 || ratio === Infinity)
    return `${plain} (one of them is zero)`;
  return side === 0 ? plain : `${times(ratio)} ${plain}`;
}

/** "1.8× faster", or the range when the baseline has several points to compare with. */
export function rangeText(
  ratios: number[],
  unit: string,
  than?: string,
): string {
  const finite = ratios.filter((r) => r > 0 && r < Infinity);
  if (finite.length && finite.length < ratios.length)
    return `${rangeText(finite, unit, than)}; elsewhere one of them is zero`;
  const ends = [Math.min(...ratios), Math.max(...ratios)];
  const [low, high] = ends.map((r) => ratioText(r, unit, than));
  if (low === high) return low;
  const [worst, best] = ends.map(standing);
  if (worst !== best || worst === 0)
    return `${ratioText(ends[0], unit)} to ${high}`;
  const [near, far] = worst > 0 ? ends : [...ends].reverse();
  return `${times(near)} to ${ratioText(far, unit, than)}`;
}
/** Whether the simulated and the calculated times disagree on which side is ahead. */
export const unsettled = (ratio: number, second?: number) =>
  second !== undefined && standing(ratio) !== standing(second);
function unsettledText(
  ratios: number[],
  unit: string,
  than: string | undefined,
  second: number[],
) {
  const open = "cannot tell" + (than ? ` against ${than}` : "");
  const n = ratios.length;
  if (n === 1)
    return {
      headline: open,
      range: `${ratioText(ratios[0], unit)} as simulated, ${ratioText(second[0], unit)} with the calculated times`,
    };
  const sure = ratios.filter((r, i) => !unsettled(r, second[i]));
  if (!sure.length)
    return {
      headline: `${open} ${n === 2 ? "at both" : `at all ${n}`} tested points`,
      range: "",
    };
  const sides = [1, 0, -1].flatMap((side) => {
    const k = sure.filter((r) => standing(r) === side).length;
    return k ? [{ side, k }] : [];
  });
  return {
    headline:
      sides
        .map(({ side, k }, i) => `${beside(side, unit, i ? "" : than)} at ${k}`)
        .join(", ") +
      ` and cannot tell at ${n - sure.length} of ${n} tested points`,
    range: `${rangeText(sure, unit)} ${sure.length === 1 ? "at the 1 point that is decided" : `at the ${sure.length} points that are decided`}`,
  };
}
/**
 * How a series stands against a baseline over several tested points, count first. With the
 * name of the baseline the headline can be read alone, without taking it for the faster one.
 */
export function standingText(
  ratios: number[],
  unit: string,
  than?: string,
  second: number[] = [],
) {
  const n = ratios.length;
  if (ratios.some((r, i) => unsettled(r, second[i])))
    return unsettledText(ratios, unit, than, second);
  const count = (side: number) =>
    ratios.filter((r) => standing(r) === side).length;
  const [worse, same, better] = [count(-1), count(0), count(1)];
  if (n === 1 || same === n)
    return { headline: rangeText(ratios, unit, than), range: "" };
  const at = (k: number) =>
    `at ${k < n ? `${k} of ${n}` : n === 2 ? "both" : `all ${n}`} tested points`;
  const headline = better
    ? `${beside(1, unit, than)} ${at(better)}`
    : same
      ? `${beside(0, unit, than)} ${at(same)}, otherwise ${words(unit)[0]}`
      : `${beside(-1, unit, than)} ${at(worse)}`;
  return { headline, range: rangeText(ratios, unit) };
}

/** Where points stand for a search, one that found nothing has no value to compare. */
export const nothingFound = "None within the limits";
export function searchText(
  ratios: number[],
  unit: string,
  than?: string,
  second: number[] = [],
) {
  const some = (r: number) => r > 0 && r < Infinity;
  const found = ratios.filter(some);
  const alone = "only one of them has a load within the limits";
  if (!found.length)
    return {
      headline: (than ? `cannot be compared with ${than}: ` : "") + alone,
      range: "",
    };
  const { headline, range } = standingText(
    found,
    unit,
    than,
    second.filter((_, i) => some(ratios[i])),
  );
  return found.length === ratios.length
    ? { headline, range }
    : {
        headline,
        range: [range, `elsewhere ${alone}`].filter(Boolean).join("; "),
      };
}

/**
 * Where the straight line between two tested points meets a value, or the line of another
 * series over the same two points. Lines that are straight on logarithmic axes meet at
 * another place; if that differs, both are given as a range. A range too wide to be of use
 * is left out: then the crossing only lies somewhere between the points.
 */
export function crossing(
  [x0, y0]: [number, number],
  [x1, y1]: [number, number],
  other: number | [number, number],
): [number, number] | null {
  const [z0, z1] = typeof other === "number" ? [other, other] : other;
  const [d0, d1] = [y0 - z0, y1 - z1];
  if (d0 === d1 || d0 * d1 > 0) return null;
  /** Where a difference that changes evenly from one end to the other is zero. */
  const zero = (a: number, b: number, from: number, to: number) =>
    a + (from / (from - to)) * (b - a);
  const plain = zero(x0, x1, d0, d1);
  if ([x0, x1, y0, y1, z0, z1].every((v) => v > 0)) {
    const bent = Math.exp(
      zero(Math.log(x0), Math.log(x1), Math.log(y0 / z0), Math.log(y1 / z1)),
    );
    const [low, high] = [Math.min(bent, plain), Math.max(bent, plain)];
    if (high > 2 * low) return null;
    if (high > 1.1 * low) return [low, high];
  }
  return [plain, plain];
}
/** "about 34 ms", or "about 40 to 45 ms": two digits are all that a straight line gives. */
const aboutText = ([low, high]: [number, number], unit: string) => {
  const [a, b] = [low, high].map((v) => Number(v.toPrecision(2)));
  return (
    "about " +
    (a === b
      ? coordinate(a, unit)
      : `${coordinate(a, unit).replace(` ${plural(unit)}`, "")} to ${coordinate(b, unit)}`)
  );
};
/** Why one crossing is a range and the next one a single value. */
const rangeReason = ([low, high]: [number, number], second = false) =>
  low === high
    ? ""
    : second
      ? " (a range, because the simulated and the slower calculated times meet there at different places)"
      : " (a range, because straight lines on plain and on logarithmic axes meet there more than 10% apart)";
/** There is nothing between two numbers of requests, and more of them queue in steps. */
const smooth = (variable: Variable) => !!variable.unit;
/** The points of one series along a numeric axis, if every one of them has its own place. */
function along(points: Point[], variable: Variable) {
  const placed = points
    .map((p) => ({ p, x: p.x[variable.key] }))
    .filter((v): v is { p: Point; x: number } => typeof v.x === "number")
    .sort((a, b) => a.x - b.x);
  const distinct = new Set(placed.map((v) => v.x)).size;
  return placed.length > 1 &&
    placed.length === points.length &&
    distinct === placed.length
    ? placed
    : null;
}
export type Reach = { headline: string; detail: string };
/** The name of a cause, marked if it is a metric that the chart does not draw. */
export const causeIn = (
  { metrics }: Pick<Study, "metrics">,
  name: string,
  drawn?: Metric,
) =>
  // A share of runs within the limits is drawn from all metrics that have one.
  drawn &&
  drawn.unit !== "share" &&
  name !== drawn.label &&
  metrics.some((m) => m.label === name)
    ? `${name} (not in this chart)`
    : name;
/**
 * In which part of a tested range a series meets a set of limits, if the limits hold up to
 * or from one place only. Null if the points follow no such order. A cause that is not the
 * drawn metric is marked, or the chart would seem to contradict it.
 */
export function reach(
  study: Judged,
  points: Point[],
  variable: Variable,
  threshold: Threshold,
  drawn?: Metric,
): Reach | null {
  const placed = along(points, variable);
  if (!placed) return null;
  const at = (x: number) => coordinate(x, variable.unit);
  const found = placed.map((v) => {
    const verdict = judge(v.p, threshold, study);
    const because = verdict.because.map((n) => causeIn(study, n, drawn));
    return { ...v, verdict: { ...verdict, because } };
  });
  const states = found.map((f) => f.verdict.state);
  /** Too few runs are a reason of their own; two disagreeing times need the word. */
  const undecided = (open: typeof found) => {
    const why = listed(open.flatMap((f) => f.verdict.because));
    const places = listed(open.map((f) => at(f.x)));
    return open.some((f) => f.verdict.share)
      ? `${why} at ${places}`
      : `undecided at ${places} because of ${why}`;
  };
  const range = `tested from ${at(found[0].x)} to ${at(found.at(-1)!.x)}`;
  if (states.every((s) => s === "meets"))
    return { headline: "At every tested point", detail: range };
  if (states.every((s) => s === "misses"))
    return {
      headline: "At no tested point",
      detail: `${range}; limited by ${listed(found.flatMap((f) => f.verdict.because))}`,
    };
  if (!states.includes("meets")) {
    const misses = found.filter((f) => f.verdict.state === "misses");
    const open = found.filter((f) => f.verdict.state === "unknown");
    const unclear = undecided(open);
    return {
      headline: "At no tested point for certain",
      detail: misses.length
        ? `${unclear}; otherwise limited by ${listed(misses.flatMap((f) => f.verdict.because))}`
        : unclear,
    };
  }
  // Read from the side on which the limits hold: meets, then cannot tell, then misses.
  const rising = states[0] === "meets";
  const path = rising ? found : [...found].reverse();
  const stage = { meets: 0, unknown: 1, misses: 2 };
  if (
    path[0].verdict.state !== "meets" ||
    path.some(
      (f, i) =>
        i > 0 && stage[f.verdict.state] < stage[path[i - 1].verdict.state],
    )
  )
    return null;
  const last = path.filter((f) => f.verdict.state === "meets").at(-1)!;
  const next = path[path.indexOf(last) + 1];
  const miss = path.find((f) => f.verdict.state === "misses");
  /** How many random runs passed there, so that the verdict can be found in the chart. */
  const tally = ({ x, verdict: { share } }: (typeof found)[number]) =>
    share && `${share.met} of ${share.runs} runs pass at ${at(x)}`;
  const why = miss ? `limited by ${listed(miss.verdict.because)}` : "";
  if (
    smooth(variable) &&
    next === miss &&
    !last.p.stochastic &&
    !next!.p.stochastic
  ) {
    const meetings = (key: (metric: string) => string | undefined) =>
      threshold.limits.flatMap((limit) => {
        const metric = key(limit.metric);
        if (!metric) return [];
        const ends = [last, next!].map(
          (f) => [f.x, typical(f.p, metric)] as [number, number | null],
        );
        if (ends.some(([, y]) => y === null)) return [];
        const [a, b] = ends as [number, number][];
        const level = (limit.max ?? limit.min)!;
        return holds(b[1], limit) ? [] : [crossing(a, b, level)];
      });
    const places = meetings((metric) => metric);
    // The calculated time is the longer one, so it meets the limit earlier.
    const earlier = meetings((metric) =>
      metric === "tpot_s" ? secondOf(study, metric) : undefined,
    );
    const ends = [last.x, next!.x].sort((a, b) => a - b).map(at);
    const between = `between ${ends[0]} and ${ends[1]}`;
    const sure = places.filter((x) => x !== null);
    // Two digits for one series and only the tested points for the next would not compare.
    if (
      !places.length ||
      sure.length < places.length ||
      earlier.some((x) => x === null)
    )
      return {
        headline: `${rising ? "Up to" : "From"} a point ${between}`,
        detail: `nothing was tested in between; ${why}`,
      };
    const strictest = rising ? Math.min : Math.max;
    const ahead = earlier.filter((x) => x !== null).flat();
    const simulated: [number, number] = [
      strictest(...sure.map((s) => s[0])),
      strictest(...sure.map((s) => s[1])),
    ];
    const reached = [...simulated, strictest(...simulated, ...ahead)];
    const x: [number, number] = ahead.length
      ? [Math.min(...reached), Math.max(...reached)]
      : simulated;
    return {
      headline: `${rising ? "Up to" : "From"} ${aboutText(x, variable.unit)}`,
      detail: `interpolated ${between.replace("between", "between the tested")}${rangeReason(x, ahead.length > 0)}; ${why}`,
    };
  }
  const open = path.filter((f) => f.verdict.state === "unknown");
  if (miss && open.length && !open.some((f) => f.verdict.share)) {
    const [one, other] = [open, [miss]].map((of) =>
      listed(of.flatMap((f) => f.verdict.because)),
    );
    return {
      headline: `${rising ? "Up to" : "From"} ${at(last.x)}, cannot tell at ${at(open[0].x)}`,
      detail:
        one === other
          ? `undecided at ${listed(open.map((f) => at(f.x)))} and fails at ${at(miss.x)} because of ${one}`
          : `${undecided(open)}; fails at ${at(miss.x)} because of ${other}`,
    };
  }
  return {
    headline:
      `${rising ? "Up to" : "From"} ${at(last.x)}, ` +
      `${next === miss ? "not" : "cannot tell"} at ${at(next.x)}`,
    detail: [
      tally(next),
      next !== miss &&
        (next.verdict.share ? listed(next.verdict.because) : undecided(open)),
      next !== miss && miss && (tally(miss) ?? `not at ${at(miss.x)}`),
      why,
    ]
      .filter(Boolean)
      .join(", "),
  };
}
/** The first sentence of a written answer, which carries the conclusion, and the others. */
export function sentences(text: string): [string, string[]] {
  const [first, ...rest] = text.split(/(?<=[.!?])\s+(?=[A-Z])/);
  return [first, rest];
}
/**
 * A written answer in parts: its first sentence, and the others in groups. A blank line begins
 * a group, whose first line is its heading if it ends with a colon.
 */
export function answerParts(text: string): {
  first: string;
  groups: { heading: string | null; sentences: string[] }[];
} {
  const every = (words: string) => {
    const [first, rest] = sentences(words.trim().replace(/\s+/g, " "));
    return [first, ...rest].filter(Boolean);
  };
  const [lead, ...others] = text.trim().split(/\n\s*\n/);
  const [first, ...rest] = every(lead);
  return {
    first,
    groups: [
      { heading: null, sentences: rest },
      ...others.map((group) => {
        const [, heading, body] = /^([^\n]+):[ \t]*\n([^]*)$/.exec(group.trim()) ?? []; // prettier-ignore
        return {
          heading: heading ?? null,
          sentences: every(body ?? group),
        };
      }),
    ].filter((g) => g.sentences.length > 0),
  };
}
/** "TPOT", or "TPOT and TTFT" if both occur. */
const listed = (names: string[]) => [...new Set(names)].join(" and ");
/** Between which two points a series passes a baseline, and where, if it does so once. */
function passing(
  study: Study,
  points: Point[],
  key: string,
  variable: Variable,
  baseline: string,
  among: Point[],
) {
  const lower = study.metrics.find((m) => m.key === key)?.better === "lower";
  const compared = along(points, variable)?.map((v) => {
    const against = againstBaselines(study, v.p, key, among).find(
      (c) => c.baseline.key === baseline,
    );
    return { ...v, ratios: against?.ratios ?? [], second: against?.second };
  });
  if (
    !compared?.every(
      (c) => c.ratios.length === 1 && c.ratios[0] > 0 && c.ratios[0] < Infinity,
    )
  )
    return null;
  const sides = compared.map((c) => c.ratios[0] >= 1);
  const turns = sides.flatMap((s, i) => (i > 0 && s !== sides[i - 1] ? i : []));
  const ends = [compared[0], compared.at(-1)!].map((c) =>
    standing(c.ratios[0]),
  );
  if (turns.length !== 1 || ends[0] * ends[1] !== -1) return null;
  const [a, b] = [compared[turns[0] - 1], compared[turns[0]]];
  // The baseline can change along the axis too, so its own line counts, not the ratio.
  const own = [a, b].map((c) => typical(c.p, key)!);
  const base = [a, b].map((c, i) =>
    lower ? own[i] * c.ratios[0] : own[i] / c.ratios[0],
  );
  const x =
    !smooth(variable) || a.p.stochastic || b.p.stochastic
      ? null
      : crossing([a.x, own[0]], [b.x, own[1]], [base[0], base[1]]);
  return { compared, ends, a, b, x };
}
/** Up to or from where a series beats a baseline, if it passes it once. */
export function overtaking(
  study: Study,
  points: Point[],
  metric: Metric,
  variable: Variable,
  baseline: string,
  among: Point[],
): Reach | null {
  const pass = (key: string) =>
    passing(study, points, key, variable, baseline, among);
  const found = pass(metric.key);
  if (!found) return null;
  const { a, b, ends } = found;
  let x = found.x;
  const other = secondOf(study, metric.key);
  const slower = other && pass(other);
  if (other && found.compared.some((c) => c.second?.length)) {
    // Both have to pass between the same points, or the count says where one cannot tell.
    if (
      !slower ||
      slower.a.x !== a.x ||
      slower.ends[0] !== ends[0] ||
      found.compared.some((c) => unsettled(c.ratios[0], c.second?.[0]))
    )
      return null;
    x = x &&
      slower.x && [Math.min(x[0], slower.x[0]), Math.max(x[1], slower.x[1])];
  }
  const than = study.series.find((s) => s.key === baseline)?.label ?? baseline;
  const first = beside(ends[0], wordedAs(metric), than);
  const then = beside(ends[1], wordedAs(metric));
  const at = (value: number) => coordinate(value, variable.unit);
  return x === null
    ? {
        headline: `${first} up to ${at(a.x)}, ${then} from ${at(b.x)}`,
        detail: "",
      }
    : {
        headline: `${first} up to ${aboutText(x, variable.unit)}, then ${then}`,
        detail: `interpolated between the tested ${at(a.x)} and ${at(b.x)}${rangeReason(x, !!slower)}`,
      };
}

/** Labels for a logarithmic axis: powers of ten alone leave a short range almost bare. */
export function logTicks(low: number, high: number): number[] {
  const decades = Math.log10(high / low);
  const every = decades < 8 ? 1 : 2;
  const within = (steps: number[]) => {
    const ticks: number[] = [];
    for (let e = Math.floor(Math.log10(low)); 10 ** e <= high; e += every)
      for (const s of steps) {
        const tick = Number((s * 10 ** e).toPrecision(2));
        if (tick >= low && tick <= high) ticks.push(tick);
      }
    return ticks;
  };
  const ticks = within(decades < 2.5 ? [1, 2, 5] : [1]);
  // Within less than a decade one number alone would not show the scale.
  return ticks.length >= 2
    ? ticks
    : within([1, 1.5, 2, 3, 4, 5, 6, 7, 8]).filter(
        (_, i, all) => all.length <= 6 || i % 2 === 0,
      );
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
 * practice are easiest to tell apart.
 */
const partColors: Record<string, number> = {
  memory_read_s: 1,
  arithmetic_s: 2,
  operator_launch_s: 3,
  weight_loading_s: 4,
  // For weights that do not fit on the card as well: they are streamed or computed in place.
  processor_s: 4,
  host_copy_s: 5,
  network_transfer_s: 6,
  network_latency_s: 7,
  software_s: 0,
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
/** The marked time of a bar, if it lies beyond its end: "17.9 ms (30.3 ms)". */
export const markOf = (point: Point, chart: ChartInfo) =>
  chart.mark ? typical(point, chart.mark) : null;
export const withMark = (total: number, mark: number | null, gap = " ") =>
  quantity(total, "s") +
  (mark === null ? "" : `${gap}(${quantity(mark, "s")})`);
/** Best first; what has no value, or no run behind it, comes last. */
export function ranked(points: Point[], metric: Study["metrics"][number]) {
  const value = (p: Point) => (p.n_runs ? typical(p, metric.key) : null);
  const sign = metric.better === "lower" ? 1 : -1;
  return [...points].sort((a, b) => {
    const [x, y] = [value(a), value(b)];
    return x === null || y === null
      ? Number(x === null) - Number(y === null)
      : sign * (x - y);
  });
}
/** The variable has no effect: every point stands for the same simulated runs. */
export const sameRuns = (points: Point[]) => {
  const runs = points.map((p) => p.runs.map((r) => r.run_dir ?? "").join());
  return /[^,]/.test(runs[0]) && runs.every((r) => r === runs[0]);
};
/** The runs of a point, or the load that was recorded for a point without a run. */
const loadedRuns = (point: Point): Partial<StudyRun>[] =>
  !point.runs.length && point.load ? [point.load] : point.runs;
/** All requests that were in progress at once, over all machines, as the runs record it. */
export function requestsAtOnce(point: Point): number | null {
  const totals = new Set(
    loadedRuns(point).map((run) => {
      const { batch_size: size, requests_in_flight: batches } = run;
      return typeof size === "number" && typeof batches === "number"
        ? size * batches * (Number(run.devices_apart) || 1)
        : null;
    }),
  );
  return totals.size === 1 ? [...totals][0] : null;
}
/** The other choices for a point, each as a point of its own. */
export const otherSettings = (point: Point): Point[] =>
  (point.other_settings ?? []).map(({ label, ...other }) => {
    const runs = other.runs ?? [];
    const done = runs.filter((r) => r.status === "SUCCESS").length;
    return {
      ...point,
      note: undefined,
      breakdown: undefined,
      load: undefined,
      basis: undefined,
      composed: undefined,
      also: undefined,
      other_settings: undefined,
      ...other,
      runs,
      n_runs: runs.length,
      n_success: done,
      n_failed: runs.length - done,
      setting_name: label,
    };
  });
/** The choice that all points of a series share, so that it needs to be said only once. */
export function sharedSetting(points: Point[], series: string) {
  const names = new Set(
    points.filter((p) => p.series === series).map((p) => p.setting_name),
  );
  return names.size === 1 ? ([...names][0] ?? null) : null;
}
/** The requests at once of each series of a chart, as a number or a range. */
export function loadsOf(study: Study, chart: ChartInfo) {
  const points = chartPoints(study, chart);
  return study.series.flatMap((s) => {
    const all = points
      .filter((p) => p.series === s.key)
      .flatMap((p) => requestsAtOnce(p) ?? []);
    const [low, high] = [Math.min(...all), Math.max(...all)];
    return all.length
      ? [
          {
            label: s.label,
            text: low === high ? `${low}` : `${low} to ${high}`,
          },
        ]
      : [];
  });
}
/**
 * The requests that the runs of a point had to serve, if the runs say so and agree. Runs
 * of machines that work apart give the load of each one.
 */
export function loadBehind(point: Point): string | null {
  if (point.setting_name) return point.setting_name;
  const texts = new Set(
    loadedRuns(point).map((run) => {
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
 * A line has a color, a marker and a line style, a bar a color and a pattern. The line style
 * says what the series is for, or that its study marks it as "dashed", so the markers tell
 * lines of one style apart.
 */
export type Look = {
  slot: number;
  variant: number;
  marker: number;
  stroke: "solid" | "dashed" | "dashdot";
};
const strokes = {
  candidate: "solid",
  baseline: "dashed",
  control: "dashdot",
  reference: "dashdot",
} as const;
/** How many patterns of one color, and how many markers, can be told apart. */
const patterns = 3;
/**
 * Published curves have these colors in every chart: beside curves of a variable, whose own
 * colors run from green to purple, they stand out.
 */
export const publishedSlots = [1, 4, 3];
export const markerCount = 8;
/**
 * One look per series over the whole page, whatever a chart or filter shows. Series that
 * are "like" another one take its color; inside one chart they differ by marker or pattern.
 * Different devices never share a color in one chart, and only share one within a question
 * or among the charts shown first if there are more of them than colors.
 */
export function seriesLooks(
  studies: Study[],
  questions: Question[] = [],
): Record<string, Look> {
  // The bars of a ranking and of a breakdown are colored by something else.
  const colored = (c: { kind?: string; curves?: string | null }) =>
    c.kind !== "ranking" && c.kind !== "breakdown" && !c.curves;
  const keysOf = (study: Study, id?: string | null) =>
    (study.charts?.length
      ? study.charts.filter(colored).flatMap(versions)
      : [{ id: null, series: null }]
    )
      .filter((c) => !id || c.id === id)
      .map((c) => c.series ?? study.series.map((s) => s.key));
  const charts = studies.flatMap((study) => keysOf(study));
  const shown = (evidence: Question["evidence"]) =>
    evidence.flatMap((e) => {
      const study = studies.find((s) => s.id === e.study);
      return study ? keysOf(study, e.chart).flat() : [];
    });
  const main = questions.flatMap((q) =>
    shown(q.evidence.filter((e) => e.main)),
  );

  const like = new Map<string, string>();
  for (const { key, like: other } of studies.flatMap((s) => s.series))
    if (other && other !== key) like.set(key, other);
  const named = (key: string) => {
    const seen = new Set([key]);
    for (
      let next = like.get(key);
      next && !seen.has(next);
      next = like.get(key)
    )
      seen.add((key = next));
    return key;
  };
  const all = [...new Set(studies.flatMap((s) => s.series.map((x) => x.key)))];
  // Patterns: the series that others are like stays plain.
  const variant = new Map<string, number>();
  for (const key of [...all].sort(
    (a, b) => Number(like.has(a)) - Number(like.has(b)),
  )) {
    const taken = charts
      .filter((chart) => chart.includes(key))
      .flat()
      .filter((other) => other !== key && named(other) === named(key))
      .map((other) => variant.get(other));
    let free = 0;
    while (taken.includes(free)) free++;
    if (free >= patterns) {
      like.delete(key);
      free = 0;
    }
    variant.set(key, free);
  }

  const names = [...new Set(all.map(named))];
  const beside = (groups: string[][]) => {
    const found = new Map(names.map((n) => [n, new Set<string>()]));
    for (const group of groups.map((g) => [...new Set(g.map(named))]))
      for (const a of group)
        for (const b of group) if (a !== b) found.get(a)?.add(b);
    return found;
  };
  // Most important first: the same chart, the charts shown first, the same question.
  const near = [
    beside(charts),
    beside([main]),
    beside(questions.map((q) => shown(q.evidence))),
  ];
  const count = seriesColors.dark.length;
  const slots = new Map<string, number>();
  const uses = Array<number>(count).fill(0);
  // With enough colors the order of the files decides; otherwise the most constrained first.
  const weight = (name: string) =>
    (main.some((key) => named(key) === name) ? 1000 : 0) +
    near.reduce((sum, n) => sum + n.get(name)!.size, 0);
  const sorted =
    names.length > count
      ? [...names].sort((a, b) => weight(b) - weight(a))
      : names;
  const outside = names.filter((name) => {
    const own = studies.flatMap((s) =>
      (s.points ?? []).filter((p) => p.series === name),
    );
    return own.length > 0 && own.every((p) => p.basis === "published");
  });
  for (const name of [...new Set([...outside, ...sorted])]) {
    const given = publishedSlots[outside.indexOf(name)];
    if (given !== undefined) {
      slots.set(name, given);
      uses[given]++;
      continue;
    }
    const cost = (slot: number) => [
      ...near.map(
        (n) => [...n.get(name)!].filter((k) => slots.get(k) === slot).length,
      ),
      uses[slot],
    ];
    let best = 0;
    for (let slot = 1; slot < count; slot++) {
      const [a, b] = [cost(slot), cost(best)];
      const i = a.findIndex((v, k) => v !== b[k]);
      if (i >= 0 && a[i] < b[i]) best = slot;
    }
    slots.set(name, best);
    // If a color must serve twice, take it from what the reader meets least.
    uses[best] +=
      1 + charts.filter((c) => c.some((k) => named(k) === name)).length;
  }
  const role = new Map(
    studies.flatMap((s) => s.series.map((x) => [x.key, x.role] as const)),
  );
  const dashed = new Set(
    studies.flatMap((s) => s.series.flatMap((x) => (x.dashed ? x.key : []))),
  );
  const looks: Record<string, Look> = Object.fromEntries(
    all.map((key) => [
      key,
      {
        slot: slots.get(named(key))!,
        variant: variant.get(key)!,
        marker: -1,
        stroke: dashed.has(key)
          ? "dashed"
          : strokes[role.get(key) ?? "candidate"],
      },
    ]),
  );
  /** How often the series of `key` stand in one chart with others that match. */
  const clashes = (key: string, match: (other: Look) => boolean) =>
    charts
      .filter((chart) => chart.includes(key))
      .flat()
      .filter((other) => other !== key && match(looks[other])).length;
  const least = (count: number, cost: (option: number) => number[]) =>
    [...Array(count).keys()]
      .map((option) => [...cost(option), option])
      .sort((a, b) => {
        const i = a.findIndex((v, k) => v !== b[k]);
        return a[i] - b[i];
      })[0]
      .at(-1)!;
  // More devices in a chart than colors: those that share one differ by their pattern.
  for (const key of all) {
    const { slot, variant } = looks[key];
    const taken = (v: number) =>
      clashes(key, (o) => o.slot === slot && o.variant === v);
    if (taken(variant)) looks[key].variant = least(patterns, (v) => [taken(v)]);
  }
  // Color alone never tells two lines apart. Those that meet the most others choose first.
  const met = (key: string) =>
    new Set(charts.filter((c) => c.includes(key)).flat()).size;
  for (const key of [...all].sort((a, b) => met(b) - met(a))) {
    const { slot, stroke } = looks[key];
    looks[key].marker = least(markerCount, (m) => [
      clashes(key, (o) => o.marker === m && o.stroke === stroke),
      clashes(key, (o) => o.marker === m && o.slot === slot),
      clashes(key, (o) => o.marker === m),
    ]);
  }
  return looks;
}

/**
 * Nothing lies between separate cases, so they get bars: a line would suggest values that
 * do not exist. Random points keep their dots, which can show a spread.
 */
export const separateCases = (chart: ChartInfo, points: Point[]) => {
  const xs = points.flatMap((p) => p.x[chart.x] ?? []);
  return (
    chart.x_scale === "category" ||
    xs.some((x) => typeof x === "string") ||
    (chart.x_scale === "log" && xs.some((x) => Number(x) <= 0))
  );
};
/** A search without a run found nothing; a calculated point has no runs but a value. */
export const withoutResult = (p: Point) => !p.n_runs && !p.basis;
/**
 * Bars lie on their side if their names are long or many. On a narrow screen also if there
 * are limits, whose names would otherwise stand on the bars.
 */
export function sideways(
  study: Study,
  chart: ChartInfo,
  points: Point[],
  thresholds: Threshold[],
  narrow: boolean,
) {
  if (
    !drawnAsBars(chart, points) ||
    points.some((p) => p.x[chart.x] === undefined || offAxis(study, chart, p))
  )
    return false;
  const names = [...new Set(points.map((p) => String(p.x[chart.x])))];
  return (
    !!study.gaps?.length ||
    points.some((p) => p.composed || p.also?.length) ||
    names.length > 5 ||
    names.some((n) => n.length > 14) ||
    (narrow &&
      ((chart.reference_lines ?? []).length > 0 ||
        thresholds.some((t) =>
          t.limits.some((l) => l.metric === chart.metric),
        )))
  );
}
export const drawnAsBars = (chart: ChartInfo, points: Point[]) =>
  separateCases(chart, points) &&
  chart.y_scale !== "log" &&
  points.every((p) => !p.stochastic);
/**
 * Random runs keep their dots. With many named settings these get a row each, because their
 * names would overlap below the plot, and with words in the place of a value or a bar from
 * one value to another, because these need the room. Whatever only the upright chart can draw keeps it.
 */
export const dotsSideways = (
  study: Study,
  chart: ChartInfo,
  points: Point[],
  thresholds: Threshold[],
) =>
  chart.kind === "line" &&
  chart.y_scale !== "log" &&
  points.length > 0 &&
  !drawnAsBars(chart, points) &&
  points.every(
    (p) =>
      typeof p.x[chart.x] === "string" &&
      !shareOfRuns(p, chart.metric!) &&
      !withoutResult(p),
  ) &&
  (new Set(points.map((p) => p.x[chart.x])).size > 5 ||
    !!chart.range ||
    chartGaps(study, chart, points).length > 0) &&
  !thresholds.some((t) => t.limits.some((l) => l.metric === chart.metric)) &&
  !study.predictions.some(
    (p) => p.metric === chart.metric && fits(p.x, chart.where),
  );
/**
 * The delay of a run is stored as one number. A study may name the software time in it, and
 * the delay of the network; both are given only if they add up to that number.
 */
export function delayParts(study: Study, point: Point, seconds: number) {
  const milliseconds = (value: unknown, unit?: string | null) =>
    typeof value === "number" && unit === "ms" ? value : null;
  const fixed = (label: RegExp) => {
    const f = study.fixed.find((f) => label.test(f.label));
    return f ? milliseconds(f.value, f.unit) : null;
  };
  const varied = study.variables.find((v) => v.key === "one_way_latency_ms");
  const network = varied
    ? milliseconds(point.x[varied.key], varied.unit)
    : fixed(/^One-way delay/);
  const software = fixed(/^Software time/);
  return network !== null &&
    software !== null &&
    Math.abs(network + software - seconds * 1e3) < 1e-6
    ? `${coordinate(network, "ms")} network + ${coordinate(software, "ms")} software`
    : null;
}

/** A control with its own fixed setup has no place on the axis of the chart. */
export const offAxis = (study: Study, chart: ChartInfo, point: Point) =>
  point.x[chart.x] === undefined &&
  study.series.find((s) => s.key === point.series)?.role === "control";
/** Whether a series is a line: among bars, only one that does not depend on the axis is. */
export const drawnAsLine = (
  study: Study,
  chart: ChartInfo,
  points: Point[],
  key: string,
) =>
  chart.kind === "line" &&
  (!drawnAsBars(chart, points) ||
    points.some(
      (p) =>
        p.series === key &&
        p.x[chart.x] === undefined &&
        !offAxis(study, chart, p),
    ));
/**
 * Groups of series that lie so close together everywhere that one line hides the others.
 * Two lines need about two pixels between them, on a plot about 270 pixels high. Points
 * beside the axis hide nothing.
 */
export function hidden(
  study: Study,
  chart: ChartInfo,
  points: Point[],
  metric: string,
): string[][] {
  // Bars stand side by side, and dots in rows one below the other.
  if (drawnAsBars(chart, points) || dotsSideways(study, chart, points, []))
    return [];
  const onAxis = points.filter((p) => !offAxis(study, chart, p));
  const keys = study.series
    .map((s) => s.key)
    .filter((k) => onAxis.some((p) => p.series === k));
  const values = points.flatMap((p) => typical(p, metric) ?? []);
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const log = chart.y_scale === "log" && low > 0;
  const gap = 2 / 270;
  const close = (x: number, y: number) =>
    log
      ? Math.abs(Math.log(x / y)) <= Math.max(0.005, gap * Math.log(high / low))
      : Math.abs(x - y) <= Math.max(0.005 * Math.abs(x), gap * high);
  const pairs = keys.flatMap((a, i) =>
    keys.slice(i + 1).flatMap((b): [string, string][] => {
      const pairs = onAxis
        .filter((p) => p.series === a)
        .flatMap((p) =>
          onAxis
            .filter((q) => q.series === b && fits(q.x, p.x))
            .map((q) => [typical(p, metric), typical(q, metric)]),
        )
        .filter((v): v is [number, number] => v[0] !== null && v[1] !== null);
      return pairs.length && pairs.every(([x, y]) => close(x, y))
        ? [[a, b]]
        : [];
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

export const figureId = (study: string, chart: string) =>
  `figure-${study}-${chart}`;
export type Placed = { study: string; chart: string; main: boolean };
export type Layout = {
  main: Placed[];
  more: Placed[];
  /** Evidence that is shown under another question. */
  elsewhere: (Placed & { question: string })[];
  missing: string[];
};
/**
 * Which charts each question shows. A chart that serves several questions is drawn once:
 * where it first is a main chart, or else where it first appears. The others link to it.
 */
export function layout(
  questions: Question[],
  studies: Study[],
): Record<string, Layout> {
  const cited = questions.map((q) => {
    const missing: string[] = [];
    const found = q.evidence.flatMap((e): Placed[] => {
      const charts = studies
        .find((s) => s.id === e.study)
        ?.charts.filter((c) => !e.chart || c.id === e.chart);
      if (!charts?.length)
        missing.push(e.study + (e.chart ? " / " + e.chart : ""));
      return (charts ?? []).map((c) => ({
        study: e.study,
        chart: c.id,
        main: e.main ?? false,
      }));
    });
    const unique = found.filter(
      (f, i) =>
        found.findIndex((o) => o.study === f.study && o.chart === f.chart) ===
        i,
    );
    // The author marks what carries the answer. More open charts would hide the next answer.
    const marked = unique.filter((f) => f.main);
    const main = marked.length ? marked.slice(0, 3) : unique.slice(0, 2);
    return {
      id: q.id,
      missing,
      found: unique.map((f) => ({ ...f, main: main.includes(f) })),
    };
  });
  const homes = new Map<string, string>();
  for (const main of [true, false])
    for (const q of cited)
      for (const f of q.found) {
        const id = figureId(f.study, f.chart);
        if (f.main === main && !homes.has(id)) homes.set(id, q.id);
      }
  return Object.fromEntries(
    cited.map(({ id, found, missing }) => {
      const home = (f: Placed) => homes.get(figureId(f.study, f.chart))!;
      const own = found.filter((f) => home(f) === id);
      return [
        id,
        {
          missing,
          main: own.filter((f) => f.main),
          more: own.filter((f) => !f.main),
          elsewhere: found
            .filter((f) => home(f) !== id)
            .map((f) => ({ ...f, question: home(f) })),
        },
      ];
    }),
  );
}
/** The element a link to a study leads to: its most important chart on the page. */
export function studyTarget(
  study: string,
  placed: Record<string, Layout>,
  studies: Study[],
): string | null {
  const all = Object.values(placed);
  const best =
    all.flatMap((l) => l.main).find((f) => f.study === study) ??
    all.flatMap((l) => l.more).find((f) => f.study === study);
  const chart =
    best?.chart ?? studies.find((s) => s.id === study)?.charts[0]?.id;
  return chart ? figureId(study, chart) : null;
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
          // A calculated point says nothing about a simulation.
          !p.basis &&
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
