import { useEffect, useMemo, useState } from "react";
import * as echarts from "echarts/core";
import { BarChart, CustomChart, LineChart } from "echarts/charts";
import { MarkLineComponent } from "echarts/components";
import type { EChartsOption } from "echarts";
import { Chart } from "./Charts";
import { palettes, useTheme } from "./theme";
import { TableWrap } from "./ui";
import {
  chartGaps,
  coordinate,
  barsOf,
  linesOf,
  drawnAsBars,
  drawnAsLine,
  fits,
  fromAllRuns,
  gapText,
  judge,
  liftOver,
  loadBehind,
  markOf,
  logTicks,
  offAxis,
  order,
  partColor,
  plural,
  quantity,
  ranked,
  referenceText,
  required,
  seriesColors,
  separateCases,
  withoutResult,
  intervalName,
  intervalWords,
  meanOfRuns,
  rangeOfRuns,
  stacked,
  shareOfRuns,
  typical,
  withMark,
  type ChartInfo,
  type Look,
  type Point,
  type ReferenceLine,
  type SeriesInfo,
  type Study,
  type Threshold,
} from "./study";
echarts.use([BarChart, CustomChart, LineChart, MarkLineComponent]);
export const text = echarts.format.encodeHTML;

export type ChartProps = {
  study: Study;
  chart: ChartInfo;
  points: Point[];
  thresholds: Threshold[];
  slots: Record<string, Look>;
  selected?: Point;
  onSelect: (point: Point) => void;
};
export function useSeriesColor(slots: Record<string, Look>) {
  const { theme } = useTheme();
  return (key: string) => seriesColors[theme][slots[key]?.slot ?? 0];
}
export const dashes = {
  solid: "solid",
  dashed: [9, 5],
  dashdot: [6, 3, 2, 3],
  dotted: [2, 3],
};
/** Breaks a name into lines of at most so many characters. */
export const wrapped = (name: string, width: number) =>
  name.split(" ").reduce((text, word) => {
    const line = text.slice(text.lastIndexOf("\n") + 1);
    return text + (line.length + word.length < width ? " " : "\n") + word;
  });
/** A number stays on one line with its unit, and a short remark such as "(on 80%)" in one piece. */
export const kept = (name: string) =>
  name
    .replace(/(\d) (?=\S*(bit|GB|ms))/g, "$1\u00a0")
    .replace(/(\(\w{1,3}) (?=\d+%\))/g, "$1\u00a0");
/** Stripes for a value that is assumed or not from one run; an outlined series keeps its empty look. */
export function hatch(color: string, surface: string, outlined: boolean) {
  const image = document.createElement("canvas");
  image.width = image.height = 8;
  const pen = image.getContext("2d");
  if (!pen) return outlined ? surface : color;
  pen.fillStyle = outlined ? surface : color;
  pen.fillRect(0, 0, 8, 8);
  pen.strokeStyle = outlined ? color : surface;
  pen.lineWidth = 2;
  for (const from of [-8, 0, 8]) {
    pen.moveTo(from - 1, 9);
    pen.lineTo(from + 9, -1);
  }
  pen.stroke();
  return { image, repeat: "repeat" as const };
}
/** Beside or on a line there is no room for a remark in brackets; the legend has it. */
export const shortName = (line: ReferenceLine) =>
  line.label.replace(/ \([^)]*\)/g, "");
/** The name of a line level with it, and what each side means above and below. */
const besideLine = (line: ReferenceLine, name: string) => {
  const lines = (text: string) => wrapped(text, 20).split("\n");
  const up = line.above ? lines(`↑ ${line.above}`) : [];
  const down = line.below ? lines(`↓ ${line.below}`) : [];
  const blank = (n: number) => Array<string>(Math.max(0, n)).fill(" ");
  // As many lines on both sides, or the name would not be level with its line.
  return [
    ...blank(down.length - up.length),
    ...up,
    ...lines(name),
    ...down,
    ...blank(up.length - down.length),
  ].join("\n");
};
/** The shapes of the points, in a box of 14 by 14. */
export const markers = [
  "M7 1a6 6 0 1 1 0 12a6 6 0 1 1 0-12Z",
  "M7 1 13.5 13H.5Z",
  "M1.5 1.5h11v11h-11Z",
  "M7 0 14 7 7 14 0 7Z",
  "M.5 1h13L7 13Z",
  "M5 1h4v4h4v4H9v4H5V9H1V5h4Z",
  "M7 0 8.9 4.8 14 5.2 10.1 8.6 11.3 13.6 7 10.9 2.7 13.6 3.9 8.6 0 5.2 5.1 4.8Z",
  "M1 1h12L8.5 7 13 13H1L5.5 7Z",
];
/** What the line styles of a chart mean, if it has more than one. */
export function LineStyles({
  series,
  slots,
  splits = true,
}: {
  series: Pick<SeriesInfo, "key" | "label" | "role" | "dashed">[];
  slots: Record<string, Look>;
  /** Whether the solid lines are machines that share a model, as in the runs of the engine. */
  splits?: boolean;
}) {
  // A line that its study marks as dashed is no baseline; its name says what it is.
  const marked = series.filter((s) => s.dashed && s.role !== "baseline");
  const means = {
    solid: splits ? "machines that share one model" : "the options compared",
    dashed: splits ? "a baseline, which does not share" : "the baseline",
    dashdot: "a control or a reference",
  };
  const used = Object.entries(means).filter(([stroke]) =>
    series.some((s) => !marked.includes(s) && slots[s.key]?.stroke === stroke),
  );
  // "Two RTX 3090, 32 bits": what the dashed lines have in common, unlike the solid ones.
  const setting = (list: typeof series) => {
    const ends = new Set(list.map((s) => s.label.split(", ").at(-1)!));
    return ends.size === 1 && list.every((s) => s.label.includes(", "))
      ? [...ends][0]
      : null;
  };
  const [solid, dashed] = [
    setting(series.filter((s) => !s.dashed && s.role === "candidate")),
    setting(marked),
  ];
  if (used.length < 2)
    return used[0]?.[0] === "solid" && solid && dashed && solid !== dashed ? (
      <p className="line-styles">
        <strong>Line styles:</strong> solid: {solid}; dashed: {dashed}.
      </p>
    ) : null;
  if (marked.length) {
    const baseline = used.find(([stroke]) => stroke === "dashed");
    const other = "another setting, which its name says";
    if (baseline) baseline[1] += `, or ${other}`;
    else used.splice(1, 0, ["dashed", other]);
  }
  const names = { solid: "Solid", dashed: "dashed", dashdot: "dash-dotted" };
  const text = used
    .map(([stroke, what]) => `${names[stroke as keyof typeof names]}: ${what}`)
    .join("; ");
  return (
    <p className="line-styles">
      <strong>Line styles:</strong> {text[0].toLowerCase() + text.slice(1)}. The
      shape on a line tells set-ups apart.
    </p>
  );
}
/** A piece of the line of a series with its marker, as it stands in the chart. */
export const lineMark = (
  color: string,
  look:
    | { marker: number; stroke: keyof typeof dashes; hollow?: boolean }
    | undefined,
  text = "",
) => {
  const dash = dashes[look?.stroke ?? "solid"];
  return `<svg width="36" height="14" viewBox="0 0 36 14" aria-hidden="true" ${text}><path d="M0 7H36" stroke="${color}" stroke-width="2"${typeof dash === "string" ? "" : ` stroke-dasharray="${dash.join(" ")}"`}/><path transform="translate(12.5 1.5) scale(.79)" d="${markers[look?.marker ?? 0]}" fill="${look?.hollow ? "var(--panel)" : color}"${look?.hollow ? ` stroke="${color}" stroke-width="2.5"` : ""}/></svg>`;
};
/** The edge of an empty bar: a second series like the same one has a broken edge. */
export const outline = (variant: number) =>
  variant > 1 ? ("dashed" as const) : ("solid" as const);
/** The CSS background of a box in the pattern of its series. */
export const pattern = (color: string, variant = 0) =>
  variant === 0
    ? color
    : `repeating-linear-gradient(90deg, ${color} 0 ${variant === 1 ? 8 : 4}px, transparent ${variant === 1 ? 8 : 4}px ${variant === 1 ? 11 : 7}px)`;
/** The mark that stands for a series in legends and tables. */
export function SeriesMark({
  series,
  slots,
  line = false,
}: {
  series: string;
  slots: Record<string, Look>;
  line?: boolean;
}) {
  const color = useSeriesColor(slots)(series);
  const variant = slots[series]?.variant ?? 0;
  if (line)
    return (
      <i
        className="line-mark"
        dangerouslySetInnerHTML={{ __html: lineMark(color, slots[series]) }}
      />
    );
  return (
    <i
      className="swatch"
      style={
        variant === 0
          ? { background: color }
          : { border: `${variant > 1 ? 2 : 3}px ${outline(variant)} ${color}` }
      }
    />
  );
}
/** The marker of a series without its line, for charts and places that draw none. */
export function PointMark({
  series,
  slots,
}: {
  series: string;
  slots: Record<string, Look>;
}) {
  const color = useSeriesColor(slots)(series);
  return (
    <svg width="14" height="14" fill={color} aria-hidden>
      <path d={markers[slots[series]?.marker ?? 0]} />
    </svg>
  );
}
export function useNarrow(below = 700) {
  const query = `(max-width: ${below}px)`;
  const [narrow, setNarrow] = useState(
    () => window.matchMedia?.(query).matches ?? false,
  );
  useEffect(() => {
    const media = window.matchMedia?.(query);
    const update = () => setNarrow(media.matches);
    media?.addEventListener("change", update);
    return () => media?.removeEventListener("change", update);
  }, []);
  return narrow;
}
/**
 * The range drawn around a dot: the tail when there is one, otherwise all there is. Around a
 * mean it is always all runs, because a tail would show one side only.
 */
export function spread(point: Point, metric: string) {
  const s = point.metrics[metric];
  const middle = typical(point, metric);
  if (!point.stochastic || !s || middle === null) return null;
  const most = rangeOfRuns(point, metric);
  if (most?.low != null && most.high != null)
    return {
      low: most.low,
      high: most.high,
      tail: false,
      mean: true,
      label: intervalName(most),
    };
  const mean = !!meanOfRuns(point, metric);
  if (s.p95 != null && !mean)
    return { low: middle, high: s.p95, tail: true, label: "95% of runs" };
  if (s.min != null && s.max != null)
    return {
      low: s.min,
      high: s.max,
      tail: false,
      mean,
      label: mean ? "lowest–highest run" : "fastest–slowest run",
    };
  return null;
}

export function SweepChart({
  study,
  chart,
  points,
  thresholds,
  slots,
  selected,
  onSelect,
}: ChartProps) {
  const { theme } = useTheme();
  const color = useSeriesColor(slots);
  const variant = (key: string) => slots[key]?.variant ?? 0;
  const symbol = (key: string) => "path://" + markers[slots[key]?.marker ?? 0];
  const stroke = (key: string) => dashes[slots[key]?.stroke ?? "solid"];
  const narrow = useNarrow();
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  const variable = study.variables.find((v) => v.key === chart.x)!;
  const { option, height, hidden } = useMemo(() => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const xs = order(
      points.flatMap((p) => (p.x[chart.x] === undefined ? [] : [p.x[chart.x]])),
    );
    const category = separateCases(chart, points);
    const bars = drawnAsBars(chart, points);
    const separate = xs.some((x) => typeof x === "string");
    const aside = points.some((p) => offAxis(study, chart, p));
    const [left, right] = [
      Math.min(...(xs as number[])),
      Math.max(...(xs as number[])),
    ];
    // Controls with their own fixed setup stand in a strip of their own, left of the axis.
    const room = narrow ? [0.14, 0.24] : [0.07, 0.125];
    const [place, edge] = room.map((share) =>
      category
        ? 0
        : chart.x_scale === "log"
          ? left / (xs.length > 1 ? right / left : 4) ** share
          : Math.min(0, left) - share * (right - Math.min(0, left) || 1),
    );
    const at = (x: number | string) =>
      category ? xs.indexOf(x) + Number(aside) : Number(x);
    const keys = study.series
      .map((s) => s.key)
      .filter((key) => points.some((p) => p.series === key));
    const name = (key: string) =>
      study.series.find((s) => s.key === key)?.label ?? key;
    // Points beside the axis have no horizontal position, so they can stand side by side.
    const fixed = keys.filter((key) =>
      points.some((p) => p.series === key && offAxis(study, chart, p)),
    );
    const step = (key: string) =>
      (fixed.indexOf(key) - (fixed.length - 1) / 2) * (narrow ? 9 : 18);
    const spreading = keys.filter((key) =>
      points.some((p) => p.series === key && spread(p, metric.key)),
    );
    const lines: any[] = [];
    const drawn: number[] = [];
    // Values listed in the tooltip at each x, including the lines that span all of them.
    const rows: Record<string, string[]> = {};
    const note = (
      x: number | string | null,
      key: string,
      value: string,
      load?: string | null,
    ) =>
      (rows[String(x === null ? place : at(x))] ??= []).push(
        `${!drawnAsLine(study, chart, points, key) ? `<span style="display:inline-block;width:22px;height:3px;vertical-align:middle;background:${pattern(color(key), variant(key))}"></span>` : lineMark(color(key), slots[key], 'style="vertical-align:middle"')} <b>${text(value)}</b> ${text(name(key) + (load ? `, with ${load}` : ""))}`,
      );
    for (const key of keys) {
      const own = points.filter((p) => p.series === key);
      const flat = own.find((p) => p.x[chart.x] === undefined);
      const varying = own
        .filter((p) => p.x[chart.x] !== undefined)
        .sort((a, b) => at(a.x[chart.x]) - at(b.x[chart.x]));
      const shift =
        spreading.length > 1 && spreading.includes(key)
          ? // Twelve pixels in all, or a point would stand too far from its place.
            (spreading.indexOf(key) / (spreading.length - 1) - 0.5) * 12
          : 0;
      const beside = !!flat && offAxis(study, chart, flat);
      if (flat) {
        const value = typical(flat, metric.key);
        if (value !== null && beside) {
          drawn.push(value);
          note(null, key, quantity(value, metric.unit), loadBehind(flat));
          lines.push({
            name: name(key),
            z: 4,
            ...(bars
              ? { type: "bar", barMaxWidth: 44 }
              : {
                  type: "line",
                  symbol: symbol(key),
                  symbolOffset: [step(key), 0],
                }),
            data: [
              {
                value: [place, value],
                point: flat,
                symbolSize: flat === selected ? 16 : 13,
                itemStyle: {
                  color: color(key),
                  borderColor: flat === selected ? palette.text : color(key),
                  borderWidth: flat === selected ? 2 : 0,
                },
              },
            ],
          });
        } else if (value !== null) {
          drawn.push(value);
          xs.forEach((x) => note(x, key, quantity(value, metric.unit)));
          lines.push({
            name: name(key),
            type: "line",
            symbol: symbol(key),
            lineStyle: {
              width: 2,
              color: color(key),
              type: stroke(key),
            },
            itemStyle: { color: color(key) },
            // One run for the whole line, so only its ends are marked.
            data: xs.map((x, i) => ({
              value: [at(x), value],
              point: flat,
              symbolSize: i && i < xs.length - 1 ? 0 : 12,
            })),
            triggerLineEvent: true,
          });
        }
      }
      const known = varying.filter((p) => typical(p, metric.key) !== null);
      // Zero without a run stands for a search that found nothing. A line must not lead there.
      const visible = known.filter((p) => bars || !withoutResult(p));
      const nothing = known.filter((p) => !visible.includes(p));
      if (nothing.length)
        lines.push({
          name: name(key) + " nothing found",
          type: "line",
          symbol: symbol(key),
          symbolSize: 10,
          lineStyle: { width: 0 },
          z: 4,
          itemStyle: {
            color: surface,
            borderColor: color(key),
            borderWidth: 2,
          },
          label: {
            show: true,
            position: "top",
            color: palette.text,
            fontSize: 12,
            formatter: "none",
          },
          data: nothing.map((p) => ({
            value: [at(p.x[chart.x]), typical(p, metric.key)],
            point: p,
          })),
        });
      for (const p of varying) {
        const value = typical(p, metric.key);
        const range = spread(p, metric.key);
        if (value === null) {
          note(p.x[chart.x], key, "no finished run");
          continue;
        }
        const share = shareOfRuns(p, metric.key);
        const mean = meanOfRuns(p, metric.key);
        drawn.push(value, ...(range ? [range.low, range.high] : []));
        note(
          p.x[chart.x],
          key,
          (withoutResult(p)
            ? "none within the limits"
            : quantity(value, metric.unit)) +
            (mean
              ? `${fromAllRuns(p, metric.key) ? "" : " mean"} (${intervalWords(mean, metric.unit)}, ${intervalName(mean)}),`
              : range
                ? range.tail
                  ? ` median, ${quantity(range.high, metric.unit)} p95,`
                  : ` median (${quantity(range.low, metric.unit)}–${quantity(range.high, metric.unit)}, too few runs for a p95),`
                : share
                  ? ` (${quantity(share.low, metric.unit)} to ${quantity(share.high, metric.unit)}, ${Math.round(share.level * 100)}% interval),`
                  : "") +
            (p.n_failed ? ` ${p.n_failed} of ${p.n_runs} unfinished,` : ""),
          loadBehind(p),
        );
      }
      if (visible.length)
        lines.push({
          name: name(key),
          ...(bars
            ? { type: "bar", barMaxWidth: 44, barMinHeight: 1 }
            : {
                type: "line",
                symbol: symbol(key),
                symbolOffset: [shift, 0],
                lineStyle: {
                  width: separate ? 0 : 2,
                  color: color(key),
                  type: stroke(key),
                },
              }),
          z: 4,
          data: visible.map((p) => {
            const few =
              p.stochastic &&
              p.metrics[metric.key]?.p95 == null &&
              !shareOfRuns(p, metric.key) &&
              !meanOfRuns(p, metric.key);
            return {
              value: [at(p.x[chart.x]), typical(p, metric.key)],
              point: p,
              symbolSize: p === selected ? 16 : 13,
              label: bars
                ? {
                    show: true,
                    position: "top",
                    color: palette.text,
                    fontSize: narrow ? 10 : 12,
                    // Keeps the number readable where a line passes behind it.
                    textBorderColor: surface,
                    textBorderWidth: 3,
                    // On a narrow screen the word would run into its neighbors. Both cases
                    // are spelled out, or a resized chart keeps the old one.
                    ...(narrow && withoutResult(p)
                      ? { rotate: 90, align: "left", verticalAlign: "middle" }
                      : {
                          rotate: 0,
                          align: "center",
                          verticalAlign: "bottom",
                        }),
                    // Without a run behind it, zero stands for a search that found nothing.
                    formatter: !withoutResult(p)
                      ? quantity(
                          typical(p, metric.key),
                          // Longer units stand at the axis only.
                          ["s", "×", "share"].includes(metric.unit)
                            ? metric.unit
                            : "",
                        )
                      : "none",
                  }
                : {
                    show: p.n_failed > 0,
                    position: "bottom",
                    color: palette.text,
                    fontSize: 12,
                    formatter: `${p.n_failed} of ${p.n_runs} unfinished`,
                  },
              itemStyle: bars
                ? {
                    color: variant(key) ? surface : color(key),
                    borderColor:
                      p === selected
                        ? palette.text
                        : variant(key)
                          ? color(key)
                          : surface,
                    borderWidth: p === selected || variant(key) ? 3 : 1,
                    borderType: outline(variant(key)),
                    borderRadius: [4, 4, 0, 0],
                  }
                : few
                  ? { color: surface, borderColor: color(key), borderWidth: 2 }
                  : { color: color(key), borderColor: surface, borderWidth: 1 },
            };
          }),
        });
      const ranged = visible.filter(
        (p) =>
          spread(p, metric.key) ??
          shareOfRuns(p, metric.key) ??
          meanOfRuns(p, metric.key),
      );
      if (ranged.length)
        lines.push({
          name: name(key) + " spread",
          type: "custom",
          silent: true,
          z: 3,
          data: ranged.map((p) => {
            const share = shareOfRuns(p, metric.key);
            const middle = typical(p, metric.key)!;
            // A share has only its interval, so there is no bar to draw.
            const mean = meanOfRuns(p, metric.key);
            const around = spread(p, metric.key);
            const range = around ?? {
              low: middle,
              high: middle,
              tail: true,
            };
            const ci =
              share ??
              // The bar itself shows the range of the runs.
              (rangeOfRuns(p, metric.key) ? null : mean) ??
              p.metrics[metric.key]?.ci?.find((c) => c.statistic === "p95");
            if (ci)
              drawn.push(
                ...[ci.low, ci.high].filter((v): v is number => v !== null),
              );
            return [
              at(p.x[chart.x]),
              range.low,
              range.high,
              range.tail ? 1 : 0,
              ci ? 1 : 0,
              ci?.low ?? NaN,
              ci?.high ?? NaN,
              share || !around ? 1 : 0,
              mean ? 1 : 0,
            ];
          }),
          encode: { x: 0, y: [1, 2] },
          renderItem: (params: any, api: any) => {
            const [x, low] = api.coord([api.value(0), api.value(1)]);
            const high = api.coord([api.value(0), api.value(2)])[1];
            const ink = color(key);
            const line = (x1: number, y1: number, x2: number, y2: number) => ({
              type: "line",
              shape: { x1, y1, x2, y2 },
              style: {
                stroke: ink,
                lineWidth: 2,
                lineDash: api.value(3) || api.value(8) ? undefined : [3, 3],
              },
            });
            const c = x + shift;
            const children: any[] = api.value(7)
              ? []
              : [line(c, low, c, high), line(c - 6, high, c + 6, high)];
            if (!api.value(3)) children.push(line(c - 6, low, c + 6, low));
            if (api.value(4)) {
              // A side the sample cannot bound runs to the edge of the plot.
              const edge = (i: number, open: number) =>
                Number.isFinite(api.value(i))
                  ? api.coord([api.value(0), api.value(i)])[1]
                  : open;
              const bottom = edge(
                5,
                params.coordSys.y + params.coordSys.height,
              );
              const top = edge(6, params.coordSys.y);
              children.push({
                type: "rect",
                shape: { x: c - 5, y: top, width: 10, height: bottom - top },
                style: { fill: ink, opacity: 0.3 },
              });
            }
            return { type: "group", children };
          },
        });
      const predicted = study.predictions
        .filter(
          (p) =>
            p.series === key &&
            p.metric === metric.key &&
            p.value !== null &&
            fits(p.x, chart.where),
        )
        .flatMap((p) =>
          p.x[chart.x] === undefined
            ? beside
              ? [[place, p.value!]]
              : xs.map((x) => [at(x), p.value!])
            : [[at(p.x[chart.x]), p.value!]],
        )
        .filter(([x]) => !category || x >= Number(aside && !beside))
        .sort((a, b) => a[0] - b[0]);
      if (predicted.length) {
        drawn.push(...predicted.map((p) => p[1]));
        predicted.forEach(([x, value]) =>
          (rows[String(x)] ??= []).push(
            `<span style="opacity:.8">··· <b>${text(quantity(value, metric.unit))}</b> ${text(name(key))}, predicted</span>`,
          ),
        );
        lines.push({
          name: name(key) + " predicted",
          type: "line",
          // A ring around the simulated point, where there is no line to draw.
          symbol: predicted.length === 1 ? "circle" : "none",
          symbolSize: 19,
          symbolOffset: [beside ? step(key) : 0, 0],
          silent: true,
          z: 5,
          lineStyle: { width: 2, type: [2, 5], color: palette.text },
          itemStyle: {
            color: "transparent",
            borderColor: palette.text,
            borderWidth: 1.5,
            borderType: "dotted",
          },
          data: predicted,
        });
      }
    }
    const limits = thresholds.flatMap((t) =>
      t.limits
        .filter((l) => l.metric === metric.key)
        .map((l) => ({
          label: t.label,
          value: (l.max ?? l.min)!,
          upper: l.max != null,
        })),
    );
    if (points.some((p) => shareOfRuns(p, metric.key)))
      limits.push({ label: "Needed", value: required, upper: false });
    const references = (chart.reference_lines ?? []).flatMap((l) =>
      l.y == null ? [] : [{ ...l, y: l.y }],
    );
    const log =
      chart.y_scale === "log" &&
      [...drawn, ...references.map((l) => l.y)].every((v) => v > 0);
    const top = Math.max(...drawn, 0);
    // On a linear axis a distant limit would flatten the data, so it is named instead.
    const inside = limits.filter(
      (l) => l.value > 0 && (log || l.value <= top * 2.5),
    );
    // A reference line is always drawn: which side the data lies on is the message.
    const all = [
      ...drawn,
      ...inside.map((l) => l.value),
      ...references.map((l) => l.y),
    ].filter((v) => v > 0);
    const range =
      log && all.length
        ? ([Math.min(...all) / 1.6, Math.max(...all) * 1.6] as const)
        : null;
    const ticks = range && { customValues: logTicks(...range) };
    if (bars) {
      // A number above its bar moves over a line that would otherwise strike it through.
      const across = [
        ...points
          .filter(
            (p) => p.x[chart.x] === undefined && !offAxis(study, chart, p),
          )
          .map((p) => typical(p, metric.key)),
        ...inside.map((l) => l.value),
        ...references.map((l) => l.y),
      ].filter((v) => v !== null);
      for (const bar of lines.flatMap((l) => (l.type === "bar" ? l.data : [])))
        if (bar.label)
          bar.label.distance = liftOver(bar.value[1], across, (v) =>
            range
              ? (Math.log(v) * 260) / Math.log(range[1] / range[0])
              : (v * 240) / Math.max(...all),
          );
    }
    const pad = xs.length > 1 && !category ? (right / left) ** 0.06 : 1.5;
    const axisText = { color: palette.text, fontSize: 12 };
    // Values close together keep their tick, but only as many labels as can be read.
    const ends = aside ? [place, ...(xs as number[])] : (xs as number[]);
    const scale = (v: number) => (chart.x_scale === "log" ? Math.log(v) : v);
    const [low, high] = [
      scale(aside ? edge : chart.x_scale === "log" ? left / pad : 0),
      scale(chart.x_scale === "log" ? right * pad : right),
    ];
    // Roughly: the real width is not known here.
    const pixel = (v: number) =>
      ((scale(v) - low) / (high - low)) * (narrow ? 215 : 780);
    const axisLabel = (v: number) =>
      aside && v < left ? "Fixed" : coordinate(v);
    const clear = (a: number, b: number) =>
      pixel(b) - pixel(a) >
      3.5 * (axisLabel(a).length + axisLabel(b).length) + 4;
    // A label without room beside the last one moves to the line below it.
    const last = new Map<number, number>();
    const line = new Map<number, number>();
    for (const v of category ? [] : ends)
      for (let i = 0; i < 3 && !line.has(v); i++)
        if (!last.has(i) || clear(last.get(i)!, v)) {
          last.set(i, v);
          line.set(v, i);
        }
    const labelled = [...line.keys()];
    const deeper = 15 * Math.max(0, last.size - 1);
    const title = wrapped(
      metric.label + (log ? " (log scale)" : ""),
      narrow ? 42 : 120,
    );
    const height = 360;
    const margin = {
      top: 20 + 14 * title.split("\n").length,
      bottom: (narrow ? 70 : 52) + deeper,
    };
    /** Whether points lie where a label would stand: at one end, above or below a line. */
    const crowded = (
      y: number,
      right: boolean,
      above: boolean,
      /** How much of the width counts, from that end. */
      share = 0.5,
    ) =>
      points.some((p) => {
        const x = p.x[chart.x];
        const v = typical(p, metric.key);
        if (x === undefined || v === null) return false;
        const along = category
          ? xs.indexOf(x) / Math.max(1, xs.length - 1)
          : (scale(Number(x)) - low) / (high - low);
        const up = range
          ? Math.log(v / y) / Math.log(range[1] / range[0])
          : (v - y) / (Math.max(...all) || 1);
        const away = above ? up : -up;
        const near = right ? along > 1 - share : along <= share;
        return near && away > -0.02 && away < 0.1;
      });
    const plot = height - margin.top - margin.bottom;
    const ceiling = all.length ? Math.max(...all) * 1.1 : 1;
    const level = (y: number) =>
      range
        ? (Math.log(y / range[0]) / Math.log(range[1] / range[0])) * plot
        : (y / ceiling) * plot;
    // Below the lowest lines there may be no room for their names above the axis.
    const lowest = [
      ...inside.map((l) => l.value),
      ...references.map((l) => l.y),
    ];
    const under = (y: number) =>
      level(y) >= 15 * lowest.filter((v) => level(v) <= level(y) + 15).length;
    /** The part of the width of a phone that a name takes. */
    const nameShare = (name: string) => (name.length * 5.8 + 12) / 215;
    // Beside the plot, or on the line itself where the plot takes the whole width.
    const standing = (y: number, name: string) =>
      !narrow
        ? ("end" as const)
        : !crowded(y, true, true)
          ? ("insideEndTop" as const)
          : !crowded(y, false, true)
            ? ("insideStartTop" as const)
            : under(y) && !crowded(y, true, false)
              ? ("insideEndBottom" as const)
              : under(y) && !crowded(y, false, false)
                ? ("insideStartBottom" as const)
                : // Neither half is free, but the room for the name itself may be.
                  !crowded(y, true, true, nameShare(name))
                  ? ("insideEndTop" as const)
                  : !crowded(y, false, true, nameShare(name))
                    ? ("insideStartTop" as const)
                    : ("insideEndTop" as const);
    /** The legend has the whole name; what follows a comma goes if the rest tells them apart. */
    const starts = references.map((l) => shortName(l).split(",")[0]);
    const nameOf = (i: number) =>
      new Set(starts).size === starts.length
        ? starts[i]
        : shortName(references[i]);
    const words = [
      ...inside.map((l) => {
        // A line break may stand before the value but not inside it.
        const value =
          `${l.upper ? "≤" : "≥"} ${quantity(l.value, metric.unit)}`.replaceAll(
            " ",
            "\u00a0",
          );
        const name = `${l.label} ${value}`;
        return { y: l.value, text: narrow ? name : wrapped(name, 20) };
      }),
      ...references.map((l, i) => ({
        y: l.y,
        // What each side means is in the legend.
        text: narrow ? nameOf(i) : besideLine(l, nameOf(i)),
      })),
    ].map((l) => ({ ...l, position: standing(l.y, l.text) }));
    // The names of close lines stand one above the other, or one could be read as the other's.
    const groups: (typeof words)[] = [];
    for (const l of [...words].sort((a, b) => b.y - a.y)) {
      const above = groups.at(-1)?.at(-1);
      if (above && level(above.y) - level(l.y) < 15) {
        l.position = above.position;
        groups.at(-1)!.push(l);
      } else groups.push([l]);
    }
    // Labels in the same place of their lines keep clear of each other and, where they stand
    // on the lines, of all lines of their group.
    const moves = new Map<(typeof words)[number], number>();
    for (const position of new Set(words.map((l) => l.position))) {
      const up = position.endsWith("Bottom") ? -1 : 1;
      const own = groups.filter((g) => g[0].position === position).flat();
      const from = own.map((l) => {
        const ends = narrow ? groups.find((g) => g.includes(l))! : [l];
        return Math.max(...ends.map((o) => up * level(o.y)));
      });
      stacked(
        own.map((l, i) => ({
          // Lines in the same place keep their order.
          at: from[i] + (up * level(l.y)) / 1e6,
          size: 15 * l.text.split("\n").length,
        })),
      ).forEach((move, i) => {
        const away = Math.round(from[i] - up * level(own[i].y) + move);
        if (away) moves.set(own[i], -up * away);
      });
    }
    const labelOf = (i: number) => ({
      // Where points cover every place, the legend is enough to name a single line.
      show: !(
        narrow &&
        words.length === 1 &&
        [true, false].every(
          (right) =>
            crowded(words[i].y, right, true, nameShare(words[i].text)) &&
            (crowded(words[i].y, right, false) || !under(words[i].y)),
        )
      ),
      position: words[i].position,
      ...(moves.has(words[i]) ? { offset: [0, moves.get(words[i])!] } : {}),
      formatter: () => words[i].text,
      color: palette.text,
      // Between points there is little room, and one of them would hide the last letter.
      fontSize: !narrow
        ? 12
        : words[i].position === "insideStartTop" &&
            crowded(words[i].y, false, true)
          ? 10
          : 11,
      distance: narrow ? 2 : 10,
      textBorderColor: surface,
      textBorderWidth: 3,
    });
    const option: EChartsOption = {
      animation: false,
      backgroundColor: "transparent",
      textStyle: { color: palette.text, fontFamily: "DM Sans, sans-serif" },
      grid: {
        left: 70,
        right: narrow || !(inside.length + references.length) ? 20 : 150,
        ...margin,
      },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: bars ? "shadow" : "line", snap: true },
        extraCssText: "max-width:100%;white-space:normal;",
        confine: true,
        backgroundColor: palette.tooltip,
        borderColor: palette.border,
        textStyle: { color: palette.text },
        formatter: (found: any) => {
          const x = found[0]?.value?.[0] ?? found[0]?.data?.value?.[0];
          const where =
            aside && x === place
              ? "Fixed setup, not on this axis"
              : `${variable.label}: ${coordinate(category ? xs[x - Number(aside)] : x, variable.unit)}`;
          return `${text(where)}<br/>${(rows[String(x)] ?? []).join("<br/>")}`;
        },
      },
      xAxis: {
        type: category ? "category" : chart.x_scale === "log" ? "log" : "value",
        ...(category
          ? {
              data: [
                ...(aside ? ["Fixed"] : []),
                ...xs.map((x) => coordinate(x, variable.unit)),
              ],
            }
          : chart.x_scale === "log"
            ? { min: aside ? edge : left / pad, max: right * pad }
            : aside
              ? { min: edge }
              : {}),
        name: wrapped(
          variable.label +
            (variable.unit && !category ? ` (${plural(variable.unit)})` : ""),
          narrow ? 36 : 99,
        ),
        nameLocation: "middle",
        nameGap: (narrow && separate ? 46 : 30) + deeper,
        nameTextStyle: axisText,
        axisLabel: {
          ...axisText,
          ...(category
            ? {
                // A name left out would leave its values without a meaning.
                interval: 0,
                ...(narrow
                  ? { width: 220 / xs.length - 8, overflow: "break" as const }
                  : {}),
              }
            : {
                // Label the values that were simulated, not round numbers between them.
                customValues: labelled,
                formatter: (v: number) =>
                  "\n".repeat(line.get(v) ?? 0) + axisLabel(v),
                lineHeight: 15,
                verticalAlign: "top",
              }),
        },
        axisTick: category ? {} : { customValues: ends },
        axisLine: { lineStyle: { color: palette.border } },
        splitLine: { show: false },
      } as any,
      yAxis: {
        type: log ? "log" : "value",
        ...(range
          ? { min: range[0], max: range[1] }
          : { min: 0, max: all.length ? Math.max(...all) * 1.1 : undefined }),
        name: title,
        nameLocation: "end",
        nameTextStyle: { ...axisText, align: "left", padding: [0, 0, 0, -58] },
        axisTick: { ...ticks },
        // Zero is not the left edge when there is a strip beside the axis.
        axisLine: { onZero: false },
        splitLine: { lineStyle: { color: palette.grid } },
        axisLabel: {
          ...axisText,
          ...ticks,
          showMinLabel: true,
          showMaxLabel: log,
          formatter: (v: number) => quantity(v, metric.unit),
        },
      },
      series: [
        ...lines,
        ...inside.map((l, i) => ({
          name: l.label,
          type: "line",
          // An empty series is dropped together with its line, so this one has a value
          // at a position that exists, drawn without a symbol.
          data: [[at(xs[0]), l.value]],
          symbol: "none",
          silent: true,
          markLine: {
            silent: true,
            symbol: "none",
            animation: false,
            // The default rounds the position to two decimals, which moves small limits.
            precision: 20,
            data: [{ yAxis: l.value }],
            lineStyle: { color: palette.text, width: 1.5, type: [6, 4] },
            label: labelOf(i),
          },
        })),
        ...references.map((l, i) => ({
          name: l.label,
          type: "line",
          data: [[at(xs[0]), l.y]],
          symbol: "none",
          silent: true,
          // Behind the data, so that it hides no point.
          z: 2,
          markLine: {
            silent: true,
            symbol: "none",
            animation: false,
            precision: 20,
            z: 2,
            data: [{ yAxis: l.y }],
            // Solid: dashes are limits and dots are predictions.
            lineStyle: { color: palette.text, width: 2, type: "solid" },
            label: { ...labelOf(inside.length + i), lineHeight: 15 },
          },
        })),
      ],
    } as EChartsOption;
    return {
      option,
      height,
      hidden: limits.filter((l) => !inside.includes(l)),
    };
  }, [study, chart, points, thresholds, slots, selected, theme, narrow]);
  return (
    <>
      <Chart
        option={option}
        height={height}
        label={[
          `${chart.title}.`,
          ...(chart.reference_lines ?? []).map(
            (l) => `Reference line at ${referenceText(l, metric.unit)}.`,
          ),
          "The same values are in the table below.",
        ].join(" ")}
        onClick={(data) => {
          const hit = (data as { point?: Point } | undefined)?.point;
          if (hit) onSelect(hit);
        }}
      />
      {hidden.map((l) => (
        <p className="hint" key={l.label}>
          Outside this chart: {l.label} limit, {quantity(l.value, metric.unit)}.
        </p>
      ))}
    </>
  );
}

/** What a bar stands for; fourteen devices cannot be told apart by color. */
const roleOf = (study: Study, key: string) => {
  const role = study.series.find((s) => s.key === key)?.role;
  return role === "candidate" || role === "baseline" ? role : "reference";
};
const roles = {
  candidate: "Candidate: what is being assessed",
  baseline: "Baseline: what it has to beat",
  reference: "For reference",
};
/** One metric, one bar for each series, the best at the top. */
export function RankingChart({
  study,
  chart,
  points,
  selected,
  onSelect,
}: ChartProps) {
  const { theme } = useTheme();
  const narrow = useNarrow();
  const palette = palettes[theme];
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  const rows = useMemo(() => ranked(points, metric), [points, metric]);
  const fill = {
    candidate: palette.accent,
    baseline: theme === "dark" ? "#7d8fa1" : "#8b9cad",
    reference: "transparent",
  };
  const used = (Object.keys(roles) as (keyof typeof roles)[]).filter((role) =>
    points.some((p) => roleOf(study, p.series) === role),
  );
  const option = useMemo(() => {
    const name = (p: Point) =>
      study.series.find((s) => s.key === p.series)?.label ?? p.series;
    const value = (p: Point) =>
      withoutResult(p) ? null : typical(p, metric.key);
    const words = (p: Point) =>
      withoutResult(p)
        ? "none within the limits"
        : value(p) === null
          ? "no finished run"
          : quantity(value(p), metric.unit);
    const longest = Math.max(...rows.map((p) => value(p) ?? 0)) || 1;
    // Units written as words take too much room at every tick.
    const apart = metric.unit.length > 1 && metric.unit !== "share";
    // A name wider than the page would squeeze the bars.
    const title = wrapped(
      metric.label + (apart ? ` (${plural(metric.unit)})` : ""),
      narrow ? 30 : 99,
    );
    return {
      animation: false,
      textStyle: { color: palette.text, fontFamily: "DM Sans, sans-serif" },
      grid: {
        left: narrow ? 118 : 250,
        right: narrow ? 84 : 110,
        top: 10,
        bottom: 32 + 14 * title.split("\n").length,
      },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        confine: true,
        extraCssText: "max-width:100%;white-space:normal;",
        backgroundColor: palette.tooltip,
        borderColor: palette.border,
        textStyle: { color: palette.text },
        formatter: (found: any) => {
          const p = rows[found[0]?.dataIndex];
          const load = p && loadBehind(p);
          return p
            ? `${text(name(p))}<br/><b>${text(words(p))}</b>${load ? ` ${text(`with ${load}`)}` : ""}`
            : "";
        },
      },
      xAxis: {
        type: "value",
        min: 0,
        // The longest bar fills the plot; its value has a margin of its own.
        max: longest,
        name: title,
        nameLocation: "middle",
        nameGap: 28,
        nameTextStyle: { color: palette.text, fontSize: 12 },
        splitNumber: narrow ? 2 : 5,
        axisLabel: {
          color: palette.text,
          hideOverlap: true,
          showMaxLabel: false,
          formatter: (v: number) => quantity(v, apart ? "" : metric.unit),
        },
        splitLine: { showMaxLine: false, lineStyle: { color: palette.grid } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: rows.map(name),
        axisTick: { show: false },
        axisLine: { lineStyle: { color: palette.border } },
        axisLabel: {
          color: palette.text,
          interval: 0,
          width: narrow ? 106 : 235,
          overflow: "break",
        },
      },
      series: [
        {
          name: metric.label,
          type: "bar",
          barMaxWidth: 22,
          data: rows.map((p) => {
            const role = roleOf(study, p.series);
            return {
              // Without a value there is no bar, but the words still need a place.
              value: value(p) ?? 0,
              point: p,
              itemStyle: {
                color: fill[role],
                borderColor:
                  p === selected || role === "reference"
                    ? palette.text
                    : fill[role],
                // Nothing to outline where there is no value.
                borderWidth: value(p) === null ? 0 : p === selected ? 2 : 1,
                borderRadius: [0, 4, 4, 0],
              },
            };
          }),
          label: {
            show: true,
            position: "right",
            color: palette.text,
            width: narrow ? 78 : undefined,
            overflow: "break",
            formatter: (item: any) => words(rows[item.dataIndex]),
          },
        },
      ],
    } as EChartsOption;
  }, [study, rows, metric, palette, theme, narrow, selected]);
  return (
    <>
      {used.length > 1 && (
        <div className="chart-key">
          {used.map((role) => (
            <span key={role}>
              <i
                className="swatch"
                style={{
                  background: fill[role],
                  border:
                    role === "reference"
                      ? `1px solid ${palette.text}`
                      : undefined,
                }}
              />
              {roles[role]}
            </span>
          ))}
        </div>
      )}
      <Chart
        option={option}
        height={rows.length * (narrow ? 52 : 36) + (narrow ? 84 : 56)}
        label={`${chart.title}. The same values are in the table below.`}
        onClick={(data) => {
          const hit = (data as { point?: Point } | undefined)?.point;
          if (hit) onSelect(hit);
        }}
      />
    </>
  );
}

/** A line of a breakdown: the name of a group, a bar, or the reason why there is none. */
type Place = { name: string; head?: boolean; point?: Point; word?: string };
/** The bars under the name of their setting, if the settings have names and several bars. */
function groupsOf(
  study: Study,
  chart: ChartInfo,
  points: Point[],
  bars: Point[],
): Place[] | null {
  const xs = order(bars.flatMap((p) => p.x[chart.x] ?? []));
  const gaps = chartGaps(study, chart, bars);
  const shown = study.series.filter((s) =>
    [...bars, ...gaps].some((p) => p.series === s.key),
  );
  if (
    chart.sort === "value" ||
    xs.length < 2 ||
    shown.length < 2 ||
    bars.some((p) => typeof p.x[chart.x] !== "string")
  )
    return null;
  return xs.flatMap((x) => [
    { name: String(x), head: true },
    ...shown.flatMap((s): Place[] => {
      const at = (p: { series: string; x: Point["x"] }) =>
        p.series === s.key && p.x[chart.x] === x;
      const point = bars.find(at);
      if (point) return [{ name: s.label, point }];
      const gap = gaps.find(at);
      const word = points.some(at)
        ? "time not split up"
        : gap
          ? gapText(gap)
          : "no data";
      return study.gaps?.length ? [{ name: s.label, word }] : [];
    }),
  ]);
}

export function BreakdownChart({ study, chart, points, onSelect }: ChartProps) {
  const { theme } = useTheme();
  const [picked, setShare] = useState<boolean | null>(null);
  const narrow = useNarrow();
  const variable = study.variables.find((v) => v.key === chart.x)!;
  // Subtracting times leaves rounding residue; below a millionth of a bar it is nothing.
  const parts = study.breakdown_components.filter((part) =>
    points.some((p) => {
      const values = Object.values(p.breakdown ?? {}).map((v) => v ?? 0);
      const all = values.reduce((a, b) => a + b, 0);
      return (p.breakdown?.[part.key] ?? 0) > all * 1e-6;
    }),
  );
  const unused = study.breakdown_components.filter((c) => !parts.includes(c));
  const rows = useMemo(
    () => barsOf(study, chart, points),
    [study, chart, points],
  );
  const groups = useMemo(
    () => groupsOf(study, chart, points, rows),
    [study, chart, points, rows],
  );
  // By link one bar can last a thousand times as long as the next: the shares are readable
  // for all of them, with the time beside each.
  const share = picked ?? (chart.x === "link" && !chart.mark);
  // On a narrow screen the names in a group stand over the bars, which get the whole width.
  const over = !!groups && narrow;
  // The longest name needs all its lines, or it would run into the next one.
  const lines = Math.max(
    0,
    ...rows.map((p) =>
      linesOf(
        study.series.find((s) => s.key === p.series)?.label ?? "",
        narrow ? 16 : 33,
      ),
    ),
  );
  const rowHeight = over
    ? 42
    : Math.max(narrow ? 58 : groups ? 32 : 40, lines * 12 + 8);
  // A second time has no share of the first one.
  const marked = study.metrics.find((m) => m.key === chart.mark);
  const marks =
    !!marked && !share && rows.some((p) => markOf(p, chart) !== null);
  const option = useMemo(() => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const mark = (p: Point) => (marks ? markOf(p, chart) : null);
    const several = new Set(rows.map((p) => p.series)).size > 1;
    // What is the same for every bar stands above the chart, not at each of them.
    const varies =
      !several ||
      typeof chart.where[chart.x] !== "number" ||
      new Set(rows.map((p) => p.x[chart.x])).size > 1;
    const value = (p: Point, key: string) =>
      Math.max(0, p.breakdown?.[key] ?? 0);
    const total = (p: Point) =>
      parts.reduce((sum, part) => sum + value(p, part.key), 0);
    const reach = (p: Point) => Math.max(total(p), mark(p) ?? 0);
    const longest = Math.max(...rows.map(reach)) || 1;
    const places: Place[] = groups ?? rows.map((p) => ({ name: "", point: p }));
    const label = (p: Point) =>
      [
        several && study.series.find((s) => s.key === p.series)?.label,
        varies &&
          p.x[chart.x] !== undefined &&
          coordinate(p.x[chart.x], variable.unit),
      ]
        .filter(Boolean)
        .join(", ") || p.series;
    return {
      animation: false,
      textStyle: { color: palette.text, fontFamily: "DM Sans, sans-serif" },
      grid: {
        left: over ? 8 : several ? (narrow ? 118 : 230) : 90,
        right: narrow ? 62 : marks ? 130 : 80,
        top: groups ? 4 : 30,
        bottom: 46,
        // The name of the axis is wider than the names on it and would shrink the plot.
        outerBoundsMode: "none",
      },
      tooltip: {
        trigger: "item",
        confine: true,
        extraCssText: "max-width:100%;white-space:normal;",
        backgroundColor: palette.tooltip,
        borderColor: palette.border,
        textStyle: { color: palette.text },
        formatter: (item: any) => {
          const p = places[item.dataIndex].point;
          if (!p) return "";
          const all = total(p);
          return `${text(label(p))}<br/>${parts
            .map(
              (part) =>
                `<b>${text(quantity(p.breakdown?.[part.key], "s"))}</b> ${p.breakdown?.[part.key] == null ? "" : `(${((value(p, part.key) / all) * 100).toFixed(0)}%) `}${text(part.label)}`,
            )
            .join(
              "<br/>",
            )}${mark(p) === null ? "" : `<br/>${text(marked!.label)}: <b>${text(quantity(mark(p), "s"))}</b>`}`;
        },
      },
      xAxis: {
        type: "value",
        // The longest bar fills the plot; its value has a margin of its own.
        max: share ? 100 : longest,
        name: share ? "Share of the time per token (%)" : "Time per token",
        nameLocation: "middle",
        nameGap: 28,
        nameTextStyle: { color: palette.text, fontSize: 12 },
        splitNumber: narrow ? 2 : 5,
        axisLabel: {
          color: palette.text,
          hideOverlap: true,
          showMaxLabel: share,
          formatter: (v: number) => (share ? `${v}%` : quantity(v, "s")),
        },
        splitLine: { showMaxLine: share, lineStyle: { color: palette.grid } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: places.map((r, i) =>
          groups ? (over || r.head ? "" : r.name) : label(rows[i]),
        ),
        name:
          varies && !groups
            ? variable.label + (several ? " of each option" : "")
            : "",
        nameLocation: "start",
        nameGap: 12,
        nameTextStyle: {
          color: palette.text,
          fontSize: 12,
          align: "left",
          // From the edge of a narrow chart, where it would not fit beside the axis.
          padding: narrow && several ? [0, 0, 0, -110] : 0,
        },
        axisTick: { show: false },
        axisLine: { lineStyle: { color: palette.border } },
        axisLabel: {
          interval: 0,
          color: palette.text,
          width: several ? (narrow ? 106 : 215) : 80,
          overflow: "break",
        },
      },
      series: [
        ...parts.map((part) => ({
          name: part.label,
          type: "bar",
          stack: "token",
          barMaxWidth: over ? 14 : 22,
          itemStyle: {
            color: partColor(study.breakdown_components, part.key, theme),
            borderColor: surface,
            borderWidth: 1,
          },
          data: places.map(({ point: p }) => {
            if (!p) return { value: null };
            return {
              // A sum that rounds to more than the axis holds would lose its label.
              value:
                (1 - 1e-9) *
                (share
                  ? (value(p, part.key) / total(p)) * 100
                  : value(p, part.key)),
              point: p,
              // The gap between parts would cover a part of a few pixels.
              itemStyle:
                value(p, part.key) / (share ? total(p) : longest) <
                (narrow ? 0.03 : 0.006)
                  ? { borderWidth: 0 }
                  : { borderWidth: 1 },
            };
          }),
        })),
        {
          // Of its own: a part that is missing from a bar would take the label with it.
          name: "Total",
          type: "line",
          silent: true,
          lineStyle: { width: 0 },
          symbolSize: 0.1,
          showAllSymbol: true,
          data: places.flatMap(({ point: p }, i) =>
            p ? [[share ? 100 : (1 - 1e-9) * reach(p), i]] : [],
          ),
          label: {
            show: true,
            position: "right",
            color: palette.text,
            formatter: (item: any) => {
              const p = places[item.value[1]].point!;
              return withMark(total(p), mark(p), narrow ? "\n" : " ");
            },
          },
        },
        {
          // A line from the end of the bar to the marked time, with a tick at its end.
          name: marked?.label,
          type: "custom",
          silent: true,
          z: 5,
          data: places.flatMap(({ point: p }, i) =>
            !p || mark(p) === null ? [] : [[total(p), i, mark(p)!]],
          ),
          renderItem: (_: unknown, api: any) => {
            const [from, y] = api.coord([api.value(0), api.value(1)]);
            const [to] = api.coord([api.value(2), api.value(1)]);
            const line = (shape: object, lineWidth: number) => ({
              type: "line",
              shape,
              style: { stroke: palette.text, lineWidth },
            });
            return {
              type: "group",
              children: [
                line({ x1: from, y1: y, x2: to, y2: y }, 1),
                line({ x1: to, y1: y - 9, x2: to, y2: y + 9 }, 3),
              ],
            };
          },
        },
        {
          // The names over the groups, and why a bar is missing.
          name: "words",
          type: "custom",
          silent: true,
          clip: false,
          z: 6,
          data: groups ? places.map((_, i) => [0, i]) : [],
          renderItem: (_: unknown, api: any) => {
            const { name, head, word } = places[api.value(1)];
            const [start, y] = api.coord([0, api.value(1)]);
            const write = (
              text: string,
              x: number,
              y: number,
              bold = false,
            ) => ({
              type: "text",
              x,
              y,
              style: {
                text,
                fill: palette.text,
                opacity: text === word ? 0.75 : 1,
                font: `${bold ? "600 13" : over ? "11" : "12"}px DM Sans, sans-serif`,
                verticalAlign: "middle",
                stroke: surface,
                lineWidth: 3,
              },
            });
            return {
              type: "group",
              children: head
                ? [write(name, 4, y + (over ? 8 : 4), true)]
                : [
                    ...(over ? [write(name, start + 2, y - 15)] : []),
                    ...(word ? [write(word, start + 7, y)] : []),
                  ],
            };
          },
        },
      ],
    } as EChartsOption;
  }, [study, chart, rows, groups, over, share, theme, narrow, marks]);
  if (!rows.length)
    return <p className="hint">No breakdown was recorded for these points.</p>;
  return (
    <>
      <div className="chart-key">
        {parts.map((part) => (
          <span key={part.key} title={part.definition ?? undefined}>
            <i
              className="swatch"
              style={{
                background: partColor(
                  study.breakdown_components,
                  part.key,
                  theme,
                ),
              }}
            />
            {part.label}
          </span>
        ))}
        {marks && <span>Bar and first number: simulated</span>}
        {marks && (
          <span title={marked!.definition ?? undefined}>
            <i className="tick" />
            {marked!.label}: value in brackets, not an error bar
          </span>
        )}
        {marked && share && (
          <span>
            The marks and the values in brackets are in the Time view.
          </span>
        )}
        <div className="segmented">
          <button
            className={share ? "" : "selected"}
            aria-pressed={!share}
            onClick={() => setShare(false)}
          >
            Time
          </button>
          <button
            className={share ? "selected" : ""}
            aria-pressed={share}
            onClick={() => setShare(true)}
          >
            Share
          </button>
        </div>
      </div>
      <Chart
        option={option}
        height={
          groups ? groups.length * rowHeight + 50 : rows.length * rowHeight + 70
        }
        label={`${chart.title}. The same values are in the table below.`}
        onClick={(data) => {
          const hit = (data as { point?: Point } | undefined)?.point;
          if (hit) onSelect(hit);
        }}
      />
      {unused.length > 0 && (
        <p className="figure-note">
          No measurable time in any of these bars:{" "}
          {unused.map((c) => c.label).join(", ")}.
        </p>
      )}
      <dl className="part-definitions">
        {parts
          .filter((part) => part.definition)
          .map((part) => (
            <div key={part.key}>
              <dt>{part.label}</dt>
              <dd>{part.definition}</dd>
            </div>
          ))}
        {marks && marked!.definition && (
          <div className="full-row">
            <dt>{marked!.label}</dt>
            <dd>{marked!.definition}</dd>
          </div>
        )}
      </dl>
    </>
  );
}

/** A grid of buttons rather than a canvas: the numbers stay readable and focusable. */
export function VerdictMap({
  study,
  chart,
  points,
  thresholds,
  selected,
  onSelect,
}: ChartProps) {
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  const [vx, vy] = [chart.x, chart.y!].map((key) =>
    study.variables.find((v) => v.key === key)!,
  );
  const axis = (key: string) => order(points.flatMap((p) => p.x[key] ?? []));
  const xs = axis(vx.key),
    ys = axis(vy.key).reverse();
  const groups = study.series.filter((s) =>
    points.some((p) => p.series === s.key),
  );
  const level = (p: Point) => {
    const found = thresholds.map((t) => judge(p, t, study));
    const met = found.findIndex((v) => v.state === "meets");
    return met >= 0
      ? {
          name: `level-${Math.min(met, 2)}`,
          words: `Meets ${thresholds[met].label}`,
        }
      : found.some((v) => v.state === "unknown")
        ? {
            name: "level-unknown",
            words:
              "Cannot tell: " +
              found.find((v) => v.state === "unknown")!.reason,
          }
        : { name: "level-none", words: "Meets no limit" };
  };
  return (
    <>
      <div className="chart-key">
        {thresholds.map((t, i) => (
          <span key={t.id}>
            <i className={`swatch level-${Math.min(i, 2)}`} />
            Meets {t.label}
          </span>
        ))}
        <span>
          <i className="swatch level-none" /> Meets no limit
        </span>
        {points.some((p) => level(p).name === "level-unknown") && (
          <span>
            <i className="swatch level-unknown" /> Cannot tell
          </span>
        )}
      </div>
      {groups.map((group) => (
        <TableWrap key={group.key}>
          <table className="verdict-map">
            <caption>
              {group.label}: {metric.label} in each cell
              {points.some(
                (p) => p.stochastic && p.metrics[metric.key]?.p50 != null,
              ) && " (median of the runs)"}
            </caption>
            <thead>
              <tr>
                <th scope="col">
                  <div>{vy.label} ↓</div>
                  <div>{vx.label} →</div>
                </th>
                {xs.map((x) => (
                  <th scope="col" key={x}>
                    {coordinate(x, vx.unit)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ys.map((y) => (
                <tr key={y}>
                  <th scope="row">{coordinate(y, vy.unit)}</th>
                  {xs.map((x) => {
                    const p = points.find(
                      (p) =>
                        p.series === group.key &&
                        fits(p.x, { [vx.key]: x, [vy.key]: y }),
                    );
                    if (!p) return <td key={x}>not run</td>;
                    const found = level(p);
                    return (
                      <td key={x}>
                        <button
                          className={found.name}
                          aria-pressed={p === selected}
                          title={found.words}
                          aria-label={`${coordinate(x, vx.unit)}, ${coordinate(y, vy.unit)}: ${quantity(typical(p, metric.key), metric.unit)}. ${found.words}`}
                          onClick={() => onSelect(p)}
                        >
                          {quantity(typical(p, metric.key), metric.unit)}
                          {p.n_failed > 0 && p.n_success > 0 && (
                            <small>{p.n_failed} unfinished</small>
                          )}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      ))}
    </>
  );
}
