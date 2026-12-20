/** The logic of a chart with one metric against another: which settings are the best tested. */
import {
  coordinate,
  fits,
  loadBehind,
  lower,
  phrase,
  order,
  plural,
  quantity,
  standing,
  typical,
  type ChartInfo,
  type Limit,
  type Metric,
  type Point,
  type SeriesInfo,
  type Study,
  type Threshold,
} from "./study";

/** Simulated results closer than this are the same for the question of which is better. */
export const tie = 1e-3;
export type Curve = {
  key: string;
  label: string;
  series: SeriesInfo;
  /** From a publication; its points have no run. */
  published: boolean;
  /** Worked out with a formula instead of simulated; its points have no run either. */
  calculated: boolean;
  points: Point[];
  /** Of the variable that tells the curves apart. */
  value?: number | string;
  /** Which of the simulated series it belongs to; -1 without one. */
  source: number;
  /** What else differs between the curves and is the same along this one. */
  along: string;
};
export type Axis = {
  metric: Metric;
  better: 1 | -1;
  of: (p: Point) => number | null;
};
/** Published figures have no run with slower devices, so they stay the same there. */
const keyOf = (study: Study, key: string, slow: boolean) =>
  slow && study.metrics.some((m) => m.key === key + "_slow")
    ? key + "_slow"
    : key;
export const valueOf = (
  study: Study,
  point: Point,
  key: string,
  slow: boolean,
): number | null => {
  const published = point.basis === "published";
  const runs = slow ? point.slow_runs : point.runs;
  if (!point.basis && !runs?.some((r) => r.status === "SUCCESS")) return null;
  return typical(point, published ? key : keyOf(study, key, slow));
};
export function axesOf(
  study: Study,
  chart: ChartInfo,
  slow: boolean,
): [Axis, Axis] {
  return [chart.x, chart.metric!].map((key): Axis => {
    const metric = study.metrics.find((m) => m.key === key)!;
    const other =
      slow && (key === chart.x ? chart.slow?.x : chart.slow?.metric);
    return {
      metric,
      better: metric.better === "higher" ? 1 : -1,
      of: (p) => {
        const value =
          other && p.basis !== "published"
            ? p.basis || p.slow_runs?.some((r) => r.status === "SUCCESS")
              ? typical(p, other)
              : null
            : valueOf(study, p, key, false);
        return value !== null && Number.isFinite(value) ? value : null;
      },
    };
  }) as [Axis, Axis];
}

const loadKeys = ["concurrent_requests", "batch_size"];
/**
 * Variables that stay the same along each curve but differ between the curves: what a reader
 * would take for the effect of the curve's own variable may come from them.
 */
function alongOf(study: Study, chart: ChartInfo, curves: Curve[]) {
  const own = curves.filter((c) => !c.published);
  return study.variables.filter((v) => {
    // The load belongs to each point, even where a curve has only one.
    if ([chart.curves, "groups", ...loadKeys].includes(v.key)) return false;
    const each = own.map((c) => new Set(c.points.map((p) => p.x[v.key])));
    return (
      each.every((values) => values.size === 1) &&
      own.every((c) => c.points[0].x[v.key] !== undefined) &&
      new Set(each.flatMap((values) => [...values])).size > 1
    );
  });
}

/** One curve for each value of the variable that tells them apart, or for each series. */
export function curvesOf(
  study: Study,
  chart: ChartInfo,
  points: Point[],
): Curve[] {
  const variable = study.variables.find((v) => v.key === chart.curves);
  const valued = (p: Point) => (variable ? p.x[variable.key] : undefined);
  const series = study.series.filter((s) =>
    points.some((p) => p.series === s.key),
  );
  const calculated = (p: Point) => p.basis === "calculated";
  const named = series.filter((s) =>
    points.some((p) => p.series === s.key && valued(p) !== undefined),
  );
  const simulated = named.filter((s) =>
    points.some((p) => p.series === s.key && !p.basis),
  );
  const all = order(points.flatMap((p) => valued(p) ?? []));
  /** Whether a value alone does not say which curve is meant. */
  const shared = all.some((v) =>
    [false, true].some(
      (kind) =>
        new Set(
          points
            .filter((p) => valued(p) === v && calculated(p) === kind)
            .map((p) => p.series),
        ).size > 1,
    ),
  );
  /** Names begin with what they have in common: "8 desktops, runs", "8 desktops, calculated". */
  const parts = named.map((s) => s.label.split(", "));
  const common = parts[0]?.findIndex((part, i) =>
    parts.some((other) => other[i] !== part || i === other.length - 1),
  );
  const nameOf = (s: SeriesInfo, v: number | string) => {
    const value =
      variable!.phrase || variable!.values
        ? phrase(variable!, v)
        : variable!.unit
          ? coordinate(v, variable!.unit)
          : `${coordinate(v)} ${lower(variable!.label)}`;
    return shared
      ? `${value}, ${lower(s.label.split(", ").slice(common).join(", "))}`
      : value;
  };
  const curves = series
    // A series can hold both, but a line never joins what was simulated and what was not.
    .flatMap((s) => [false, true].map((kind) => ({ s, kind })))
    .flatMap(({ s, kind }) => {
      const own = points.filter(
        (p) => p.series === s.key && calculated(p) === kind,
      );
      const values = order(own.flatMap((p) => valued(p) ?? []));
      const rest = own.filter((p) => valued(p) === undefined);
      const curve = (
        label: string,
        points: Point[],
        value?: number | string,
      ): Curve => ({
        key: `${s.key}/${label}${kind ? "/calculated" : ""}`,
        label,
        series: s,
        published: points.every((p) => p.basis === "published"),
        calculated: kind,
        points,
        value,
        source: simulated.indexOf(s),
        along: "",
      });
      return [
        ...values.map((v) =>
          curve(
            nameOf(s, v),
            own.filter((p) => valued(p) === v),
            v,
          ),
        ),
        ...(rest.length ? [curve(s.label, rest)] : []),
      ];
    })
    .sort(
      (a, b) =>
        Number(a.published) - Number(b.published) ||
        Number(a.calculated) - Number(b.calculated) ||
        (a.value === undefined || b.value === undefined
          ? 0
          : all.indexOf(a.value) - all.indexOf(b.value)),
    );
  const same = alongOf(study, chart, curves);
  return curves.map((c) => ({
    ...c,
    along: c.published
      ? ""
      : same.map((v) => phrase(v, c.points[0].x[v.key])).join(", "),
  }));
}

/**
 * The points than which no other one is better in one metric without being worse in the
 * other, from the worst to the best on the horizontal axis.
 */
export function frontier<T>(
  points: T[],
  [x, y]: { better: 1 | -1; of: (p: T) => number | null }[],
): T[] {
  const known = points.flatMap((point) => {
    const [a, b] = [x.of(point), y.of(point)];
    return a === null || b === null ? [] : [{ point, a, b }];
  });
  /** 1 if the first value is better, -1 if it is worse, 0 if they are the same. */
  const ahead = (p: number, q: number, better: number) =>
    Math.abs(p - q) <= tie * Math.max(Math.abs(p), Math.abs(q))
      ? 0
      : Math.sign(p - q) * better;
  return known
    .filter(
      (p) =>
        !known.some((q) => {
          const sides = [ahead(q.a, p.a, x.better), ahead(q.b, p.b, y.better)];
          return Math.min(...sides) >= 0 && Math.max(...sides) > 0;
        }),
    )
    .sort((p, q) => x.better * (p.a - q.a) || y.better * (q.b - p.b))
    .map((p) => p.point);
}

/**
 * The line through the boundary in steps: between two tested points, the better one on the
 * horizontal axis is the best that is known to reach that far.
 */
export const stairs = (points: [number, number][]): [number, number][] =>
  points.flatMap(([x, y], i): [number, number][] =>
    i
      ? [
          [points[i - 1][0], y],
          [x, y],
        ]
      : [[x, y]],
  );

/** What limits the best tested setting, along the horizontal axis. `from` null: its edge. */
export type Stretch = { from: number | null; to: number; limit: string | null };
export function stretches(
  boundary: Point[],
  x: Axis,
  slow: boolean,
): Stretch[] {
  const found: Stretch[] = [];
  for (const p of boundary) {
    const limit = (slow ? p.limited_by_slow : p.limited_by) ?? null;
    const to = x.of(p)!;
    const last = found.at(-1);
    if (last && last.limit === limit) last.to = to;
    else found.push({ from: last?.to ?? null, to, limit });
  }
  return found;
}

/** The best point in the vertical metric among those that meet every limit of a set. */
export function bestWithin(
  study: Study,
  points: Point[],
  threshold: Threshold,
  [x, y]: [Axis, Axis],
  slow: boolean,
) {
  const of = (p: Point, l: Limit) =>
    l.metric === x.metric.key
      ? x.of(p)
      : l.metric === y.metric.key
        ? y.of(p)
        : valueOf(study, p, l.metric, slow);
  const meets = (p: Point, l: Limit) => {
    const value = of(p, l);
    return (
      value !== null &&
      (l.max == null || value <= l.max) &&
      (l.min == null || value >= l.min)
    );
  };
  const known = points.filter((p) => x.of(p) !== null && y.of(p) !== null);
  // A published curve may not give every metric that has a limit.
  const open = threshold.limits.filter(
    (l) => known.length > 0 && known.every((p) => of(p, l) === null),
  );
  const asked = threshold.limits.filter((l) => !open.includes(l));
  const usable = known.filter((p) => asked.every((l) => meets(p, l)));
  /** Limits that no point meets even on their own, with the closest value. */
  const missed = asked.flatMap((l) => {
    const values = known.flatMap((p) => of(p, l) ?? []);
    if (!values.length || known.some((p) => meets(p, l))) return [];
    return [
      {
        limit: l,
        closest: l.max != null ? Math.min(...values) : Math.max(...values),
      },
    ];
  });
  return {
    best: frontier(usable, [x, y])[0] as Point | undefined,
    missed,
    /** Limits that none of these points has a value for. */
    open,
    tested: known.length,
  };
}

/** What a point without a run stands for, in a few words. */
export const originOf = (point: Pick<Point, "basis">) =>
  point.basis === "published"
    ? "published, no run"
    : point.basis === "calculated"
      ? "calculated, not simulated"
      : null;

/** "12 batches of 4 requests", from the runs or else from what was set. */
export function loadSet(point: Point): string | null {
  const { concurrent_requests: all, batch_size: size } = point.x;
  return (
    loadBehind(point) ??
    (typeof all !== "number"
      ? null
      : typeof size === "number" && size > 1 && all % size === 0
        ? `${all / size} ${all === size ? "batch" : "batches"} of ${size} requests`
        : `${all} ${all === 1 ? "request" : "requests"} at once`)
  );
}

/**
 * "12 batches of 4 requests, upload 100 Mbit/s": what was set, where the points differ. What
 * is the same along each curve stands with its name.
 */
export function setting(
  study: Study,
  chart: ChartInfo,
  point: Point,
  among: Point[],
): string {
  const same = alongOf(study, chart, curvesOf(study, chart, among));
  const load = loadSet(point);
  const others = study.variables.filter(
    (v) =>
      v.key !== chart.curves &&
      !loadKeys.includes(v.key) &&
      // The load already says how many batches there are.
      !(v.key === "groups" && load) &&
      !same.includes(v) &&
      point.x[v.key] !== undefined &&
      among.some(
        (p) => p.x[v.key] !== undefined && p.x[v.key] !== point.x[v.key],
      ),
  );
  return [
    load,
    ...others.map((v) => `${v.label} ${coordinate(point.x[v.key], v.unit)}`),
  ]
    .filter(Boolean)
    .join(", ");
}

/** "2.1× that of …": without "more" or "less", which would not say what is better. */
export function against(value: number, other: number, name: string) {
  const ratio = value / other;
  return standing(ratio) === 0
    ? `about the same as ${name}`
    : `${quantity(ratio, "×")} that of ${name}`;
}

/** "Speed per user at least 5 token/s", with the limits that apply now. */
export const askedOf = (threshold: Threshold, study: Study) =>
  threshold.limits
    .map((l) => {
      const metric = study.metrics.find((m) => m.key === l.metric);
      return `${metric?.label ?? l.metric} ${l.max != null ? "≤" : "≥"} ${quantity(l.max ?? l.min, metric?.unit)}`;
    })
    .join(", ");

export const axisTitle = (axis: Axis, arrows: [string, string]) => {
  const { label, unit, better } = axis.metric;
  return `${label}${unit ? ` (${plural(unit)})` : ""}, ${better === "higher" ? `more is better ${arrows[0]}` : `less is better ${arrows[1]}`}`;
};

/** The predicted boundary of a curve, from pairs of predictions for one setting. */
export function predictedBoundary(
  study: Study,
  chart: ChartInfo,
  curve: Curve,
  slow: boolean,
) {
  if (curve.calculated) return [];
  const keys =
    slow && chart.slow
      ? [chart.slow.x, chart.slow.metric]
      : [chart.x, chart.metric!];
  const own = study.predictions.filter(
    (p) =>
      p.series === curve.series.key &&
      p.value !== null &&
      fits(p.x, chart.where) &&
      (!chart.curves || p.x[chart.curves] === curve.points[0].x[chart.curves]),
  );
  const settings = new Map<
    string,
    { x?: number; y?: number; label?: string | null }
  >();
  for (const p of own) {
    const i = keys.indexOf(p.metric);
    if (i < 0) continue;
    const id = JSON.stringify(Object.entries(p.x).sort());
    const pair = settings.get(id) ?? { label: p.label };
    pair[i ? "y" : "x"] = p.value!;
    settings.set(id, pair);
  }
  const [x, y] = axesOf(study, chart, false);
  return frontier(
    [...settings.values()].filter(
      (s) => s.x !== undefined && s.y !== undefined,
    ),
    [
      { better: x.better, of: (s) => s.x! },
      { better: y.better, of: (s) => s.y! },
    ],
  );
}
