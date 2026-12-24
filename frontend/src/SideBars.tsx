import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { Chart } from "./Charts";
import { SideDots } from "./SideDots";
import {
  hatch,
  outline,
  kept,
  shortName,
  SweepChart,
  text,
  useNarrow,
  useSeriesColor,
  wrapped,
  type ChartProps,
} from "./StudyCharts";
import {
  allCalculated,
  chartGaps,
  coordinate,
  cutOff,
  dotsSideways,
  fits,
  gapWords,
  loadBehind,
  madeFrom,
  order,
  plural,
  quantity,
  assumedMark,
  rangeOf,
  sharedSetting,
  referenceText,
  sideways,
  typical,
  variantsOf,
  variantWords,
  type Point,
} from "./study";
import { palettes, useTheme } from "./theme";

/** One metric along a setting: lines, or bars where nothing lies between the settings. */
export function SettingsChart(props: ChartProps) {
  const { study, chart, points, thresholds } = props;
  const narrow = useNarrow();
  if (dotsSideways(study, chart, points, thresholds))
    return <SideDots {...props} />;
  return sideways(study, chart, points, thresholds, narrow) ? (
    <SideBars {...props} />
  ) : (
    <SweepChart {...props} />
  );
}

const thick = 14;
const gap = 4;
/** A group of bars for each setting, one below the other, so that long names have room. */
function SideBars({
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
  const narrow = useNarrow();
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  const variable = study.variables.find((v) => v.key === chart.x)!;
  const { option, height, outside, cut } = useMemo(() => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const xs = order(points.map((p) => p.x[chart.x]));
    const origin = allCalculated(points) ? () => "" : madeFrom;
    const gaps = chartGaps(study, chart, points);
    const shown = study.series.filter((s) =>
      [...points, ...gaps].some((p) => p.series === s.key),
    );
    const value = (p: Point) => (p.n_runs || p.basis ? typical(p, metric.key) : null); // prettier-ignore
    const words = (p: Point) =>
      value(p) !== null
        ? quantity(value(p), metric.unit)
        : p.n_runs
          ? "no finished run"
          : p.basis
            ? "no value"
            : "none within the limits";
    const guess = (key: string) => !!shown.find((s) => s.key === key)?.assumed;
    const predictions = study.predictions.filter(
      (p) =>
        p.metric === metric.key &&
        p.value !== null &&
        p.x[chart.x] !== undefined &&
        fits(p.x, chart.where) &&
        xs.includes(p.x[chart.x]) &&
        shown.some((s) => s.key === p.series),
    );
    const drawn = [
      ...points.map((p) => rangeOf(p, metric.key)?.high ?? value(p) ?? 0),
      ...predictions.map((p) => p.value!),
    ];
    const cutAt = metric.better === "lower" ? cutOff(drawn) : null;
    const longest = cutAt ?? (Math.max(...drawn) || 1);
    const limits = thresholds.flatMap((t) =>
      t.limits
        .filter((l) => l.metric === metric.key)
        .map((l) => ({
          name: `${t.label} ${l.max != null ? "≤" : "≥"} ${quantity(l.max ?? l.min, metric.unit)}`,
          at: (l.max ?? l.min)!,
          type: [6, 4] as number[] | "solid",
        })),
    );
    // On this axis a distant limit would flatten the data, so it is named instead.
    const inside = limits.filter((l) => l.at <= longest * 2.5);
    const marks = [
      ...inside,
      ...(chart.reference_lines ?? []).flatMap((l) =>
        l.y == null
          ? []
          : [
              {
                name: referenceText(
                  {
                    y: l.y,
                    // A phone has room for the first words; the legend has them all.
                    label: narrow ? shortName(l).split(",")[0] : shortName(l),
                  },
                  metric.unit,
                ),
                at: l.y,
                type: "solid",
              },
            ],
      ),
    ].sort((a, b) => b.at - a.at);
    const end = Math.max(longest, ...marks.map((m) => m.at)) * 1.02;
    const step = thick + gap;
    const band = shown.length * step + 16;
    const axis = wrapped(
      `${metric.label}${metric.unit && !["s", "×", "share"].includes(metric.unit) ? ` (${plural(metric.unit)})` : ""}`,
      narrow ? 30 : 99,
    );
    const top = marks.length * 16 + 8;
    const bottom = 34 + 14 * axis.split("\n").length;
    const names = xs.map((x) => {
      const name = coordinate(x, variable.unit);
      return narrow ? wrapped(kept(name), 16) : name;
    });
    const longName = Math.max(
      ...names.flatMap((n) => n.split("\n").map((line) => line.length)),
    );
    const left = narrow
      ? Math.min(112, 14 + longName * 6.3)
      : Math.min(260, 24 + longName * 7);
    const unit = ["s", "×", "share"].includes(metric.unit) ? metric.unit : "";
    // Roughly the width of the chart, to keep the names of the lines inside it.
    const wide = Math.min(window.innerWidth - (narrow ? 110 : 340), 1080);
    const place = (p: { series: string; x: Point["x"] }) => ({
      row: xs.indexOf(p.x[chart.x]),
      slot: shown.findIndex((s) => s.key === p.series),
    });
    // What exactly is assumed stands once, in the legend.
    const remarks = (p: Point) =>
      value(p) === null
        ? ""
        : [origin(p), guess(p.series) && "assumed"].filter(Boolean).join(", ");
    /** The legend names a choice that a whole series shares. */
    const choice = (p: Point) =>
      value(p) !== null && !sharedSetting(points, p.series)
        ? `, ${p.setting_name ?? ""}`.replace(/^, $/, "")
        : "";
    /** "4.7 to 7.1", unless both ends read like the value itself. */
    const between = (p: Point) => {
      const range = rangeOf(p, metric.key);
      if (!range) return "";
      const [low, high] = [range.low, range.high].map((v) => quantity(v, unit));
      return low === high ? "" : `${low} to ${high}`;
    };
    const spread = (p: Point) => (between(p) ? ` (${between(p)})` : "");
    /**
     * The words beside a bar, with less of them at each level of `brief`. The tooltip and the
     * table have the choice and the name of the main value; the stripes and the legend tell
     * the origin and what is assumed. Last, a value that is an end of its range is not told twice,
     * "19.3 (from 12.9)", and of the remarks only "assumed" stays.
     */
    const beside = (p: Point, brief: number) => {
      const found = remarks(p);
      const remark =
        !found || (brief > 1 && spread(p))
          ? ""
          : brief < 3
            ? ` ${found}`
            : guess(p.series)
              ? " assumed"
              : "";
      const more = brief > 0 ? "" : choice(p);
      if (p.main_name && spread(p) && brief === 0)
        return `${between(p)}${remark}, ${quantity(value(p), unit)} with ${p.main_name}${more}`;
      const number = value(p) === null ? words(p) : quantity(value(p), unit);
      const [low, high] = between(p).split(" to ");
      if (brief > 2 && low === number) return `${number} (to ${high})`;
      if (brief > 2 && high === number) return `${number} (from ${low})`;
      return `${number}${spread(p)}${remark}${more}`;
    };
    /** Room right of the plot for these words: a short bar leaves some of the plot for them. */
    const need = (
      n: {
        value: number;
        told: number | null;
        range: { high: number } | null;
        text: string;
      },
      letter: number,
    ) => {
      const share =
        Math.min(end, Math.max(n.value, n.told ?? 0, n.range?.high ?? 0)) / end;
      const size = n.text.length * letter + 16;
      return share && size / share - (wide - left) * (1 / share - 1);
    };
    const most = (wide - left) * (narrow ? 0.68 : 0.5);
    const numbersAt = (brief: number) => [
      ...points.map((p) => ({
        ...place(p),
        value: value(p) ?? 0,
        told:
          predictions.find(
            (q) => q.series === p.series && q.x[chart.x] === p.x[chart.x],
          )?.value ?? null,
        range: rangeOf(p, metric.key),
        text: beside(p, brief),
        muted: false,
      })),
      // An empty place could be taken for a zero.
      ...(study.gaps?.length ? xs : []).flatMap((x) =>
        shown
          .filter(
            (s) => !points.some((p) => p.series === s.key && p.x[chart.x] === x), // prettier-ignore
          )
          .map((s) => {
            const at = { series: s.key, x: { [chart.x]: x } };
            const gap = gaps.find(
              (g) => g.series === s.key && g.x[chart.x] === x,
            );
            const text = gap ? gapWords[gap.why] : "no data";
            return {
              ...place(at),
              value: 0,
              told: null,
              range: null,
              text,
              muted: true,
            };
          }),
      ),
    ];
    // All bars say as much as the longest text has room for, so that none is cut off.
    const brief =
      (narrow ? [2] : [0, 1, 2]).find((level) =>
        numbersAt(level).every((n) => need(n, 5.8) <= most),
      ) ?? 3;
    const numbers = numbersAt(brief);
    const right = Math.min(
      // On a phone the last words may take some more of the plot: a cut number is a wrong one.
      narrow ? (wide - left) * 0.83 : most,
      Math.max(20, ...numbers.map((n) => need(n, narrow ? 5.8 : 6.6))),
    );
    const lines = {
      silent: true,
      symbol: "none",
      animation: false,
      precision: 20,
      z: 2,
      data: marks.map((m, i) => ({
        xAxis: m.at,
        lineStyle: { color: palette.text, width: 1.5, type: m.type as any },
        label: {
          show: true,
          // Above the plot, each on a line of its own, never on a bar. The axis of the
          // names runs downwards, so a line starts at the top.
          position: "start" as const,
          distance: 2 + i * 16,
          align: "left" as const,
          offset: [
            Math.min(0, wide - left - (m.at / end) * (wide - left - right) - m.name.length * (narrow ? 5.8 : 6.4)), // prettier-ignore
            0,
          ],
          color: palette.text,
          fontSize: narrow ? 11 : 12,
          formatter: () => m.name,
        },
      })),
    };
    const option: EChartsOption = {
      animation: false,
      backgroundColor: "transparent",
      textStyle: { color: palette.text, fontFamily: "DM Sans, sans-serif" },
      grid: {
        left,
        right,
        top,
        bottom,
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
          const x = xs[found[0]?.dataIndex];
          if (x === undefined) return "";
          const rows = shown.flatMap((s) => {
            const p = points.find(
              (p) => p.series === s.key && p.x[chart.x] === x,
            );
            const load = p && loadBehind(p);
            const told = predictions.find(
              (q) => q.series === s.key && q.x[chart.x] === x,
            );
            const gap = gaps.find(
              (g) => g.series === s.key && g.x[chart.x] === x,
            );
            return [
              ...(p
                ? [
                    `<b>${text(words(p))}</b> ${text([s.label, load && `with ${load}`, p.main_name && `with ${p.main_name}`, origin(p)].filter(Boolean).join(", ") + (s.assumed ? ` (${assumedMark(s)}: ${s.assumed})` : ""))}`,
                  ]
                : []),
              ...(p ? variantsOf(p, metric.key) : []).map(
                (v) =>
                  `<span style="opacity:.8">&emsp;<b>${text(quantity(v.value, metric.unit))}</b> ${text([variantWords(v), origin(v.point)].filter(Boolean).join(", "))}</span>`,
              ),
              ...(gap
                ? [
                    `<b>${text(gapWords[gap.why])}</b> ${text(`${s.label}: ${gap.reason}`)}`,
                  ]
                : []),
              ...(told
                ? [
                    `<span style="opacity:.8">┊ <b>${text(quantity(told.value, metric.unit))}</b> ${text(s.label)}, predicted</span>`,
                  ]
                : []),
            ];
          });
          return `${text(`${variable.label}: ${coordinate(x, variable.unit)}`)}<br/>${rows.join("<br/>")}`;
        },
      },
      xAxis: {
        type: "value",
        min: 0,
        max: end,
        name: axis,
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: palette.text, fontSize: 12 },
        splitNumber: narrow ? 3 : 6,
        axisLabel: {
          color: palette.text,
          hideOverlap: true,
          showMaxLabel: false,
          formatter: (v: number) => quantity(v, unit),
        },
        splitLine: { showMaxLine: false, lineStyle: { color: palette.grid } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: names,
        axisTick: { show: false },
        axisLine: { lineStyle: { color: palette.border } },
        axisLabel: {
          color: palette.text,
          interval: 0,
          // A phone gets its line breaks above. Breaking again would split short names.
          ...(narrow && longName <= 8
            ? {}
            : { width: left - 14, overflow: "break" as const }),
        },
      },
      series: [
        ...shown.map((s, first) => ({
          name: s.label,
          type: "bar" as const,
          barWidth: thick,
          barGap: `${(gap / thick) * 100}%`,
          z: 3,
          // A series of their own would take the place of a bar in every group.
          markLine: first === 0 ? lines : undefined,
          data: xs.map((x) => {
            const p = points.find(
              (p) => p.series === s.key && p.x[chart.x] === x,
            );
            if (!p) return { value: null };
            const variant = slots[s.key]?.variant ?? 0;
            const outlined = variant > 0;
            return {
              // Without a value there is no bar, but the words still need a place.
              value: Math.min(value(p) ?? 0, end),
              point: p,
              itemStyle: {
                color:
                  origin(p) || guess(p.series)
                    ? hatch(color(s.key), surface, outlined)
                    : outlined
                      ? surface
                      : color(s.key),
                borderColor: p === selected ? palette.text : color(s.key),
                borderWidth:
                  value(p) === null ? 0 : p === selected || outlined ? 2 : 0,
                borderType: outline(variant),
                borderRadius: [0, 3, 3, 0],
              },
            };
          }),
        })),
        {
          // The numbers stand clear of the mark of a prediction just beyond the bar.
          name: "values",
          type: "custom" as const,
          silent: true,
          z: 5,
          encode: { x: 0, y: 2 },
          data: numbers.map((n, i) => [n.value, n.told, n.row, n.slot, i]),
          renderItem: (_: any, api: any) => {
            const number = numbers[api.value(4)];
            const at = (v: number) => api.coord([Math.min(v, end), 0])[0];
            const x = at(number.value);
            const middle = api.coord([0, api.value(2)])[1];
            const broken = number.value > end;
            const y = middle + (api.value(3) - (shown.length - 1) / 2) * step;
            const { told, range } = number;
            const mark = told === null || told > end ? null : at(told);
            // What lies beyond a break has no place on the axis.
            const [from, to] =
              range && !broken ? [at(range.low), at(range.high)] : [x, x];
            // Always the same parts in the same order: where a redraw finds another part in
            // the place of one, the chart library can leave a mark of the old one behind.
            const stroke = (
              shown: boolean,
              x1: number,
              y1: number,
              x2: number,
              y2: number,
              style: object = { lineWidth: 1.5 },
            ) => ({
              type: "line",
              ignore: !shown,
              x: 0,
              y: 0,
              shape: { x1, y1, x2, y2 },
              style: { stroke: palette.text, ...style },
            });
            const wide = to - from >= 1;
            return {
              type: "group",
              children: [
                stroke(wide, from, y, to, y),
                stroke(wide, from, y - 5, from, y + 5),
                stroke(
                  wide && !!range && range.high <= end,
                  to,
                  y - 5,
                  to,
                  y + 5,
                ),
                stroke(mark !== null, mark ?? x, y - 9, mark ?? x, y + 9, {
                  lineWidth: 3,
                  lineDash: [3, 2],
                }),
                {
                  // Two slanted lines with a gap between them: the bar goes on.
                  type: "polygon",
                  ignore: !broken,
                  x: 0,
                  y: 0,
                  shape: {
                    points: [
                      [x - 22, y + 10],
                      [x - 14, y - 10],
                      [x - 8, y - 10],
                      [x - 16, y + 10],
                    ],
                  },
                  style: { fill: surface },
                },
                stroke(broken, x - 22, y + 10, x - 14, y - 10),
                stroke(broken, x - 16, y + 10, x - 8, y - 10),
                {
                  type: "text",
                  x: Math.max(x, mark ?? x, to) + 7,
                  y,
                  style: {
                    text: number.text,
                    fill: palette.text,
                    opacity: number.muted ? 0.75 : 1,
                    font: `${narrow ? 11 : 12}px DM Sans, sans-serif`,
                    verticalAlign: "middle",
                    // Keeps the number readable where a line passes behind it.
                    stroke: surface,
                    lineWidth: 4,
                  },
                },
              ],
            };
          },
        },
      ],
    } as EChartsOption;
    return {
      option,
      height: top + bottom + xs.length * band,
      outside: limits.filter((l) => !inside.includes(l)),
      cut: points.filter((p) => (value(p) ?? 0) > end).length,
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
      {cut > 0 && (
        <p className="hint">
          {cut === 1 ? "One bar is" : `${cut} bars are`} cut at the double line,
          because {cut === 1 ? "it is" : "they are"} much longer than most
          others. The number beside {cut === 1 ? "it" : "each"} is the whole
          value.
        </p>
      )}
      {outside.map((l) => (
        <p className="hint" key={l.name}>
          Outside this chart: {l.name}.
        </p>
      ))}
    </>
  );
}
