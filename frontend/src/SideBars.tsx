import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { Chart } from "./Charts";
import {
  shortName,
  SweepChart,
  text,
  useNarrow,
  useSeriesColor,
  wrapped,
  type ChartProps,
} from "./StudyCharts";
import {
  coordinate,
  fits,
  loadBehind,
  order,
  plural,
  quantity,
  referenceText,
  sideways,
  typical,
  type Point,
} from "./study";
import { palettes, useTheme } from "./theme";

/** One metric along a setting: lines, or bars where nothing lies between the settings. */
export function SettingsChart(props: ChartProps) {
  const { study, chart, points, thresholds } = props;
  const narrow = useNarrow();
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
  const { option, height, outside } = useMemo(() => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const xs = order(points.map((p) => p.x[chart.x]));
    const shown = study.series.filter((s) =>
      points.some((p) => p.series === s.key),
    );
    const value = (p: Point) => (p.n_runs || p.basis ? typical(p, metric.key) : null); // prettier-ignore
    const words = (p: Point) =>
      value(p) !== null
        ? quantity(value(p), metric.unit)
        : p.n_runs
          ? "no finished run"
          : "none within the limits";
    const guess = (key: string) => shown.find((s) => s.key === key)?.assumed;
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
      ...points.map((p) => value(p) ?? 0),
      ...predictions.map((p) => p.value!),
    ];
    const longest = Math.max(...drawn) || 1;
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
                  { y: l.y, label: shortName(l) },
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
    const longName = Math.max(...xs.map((x) => coordinate(x, variable.unit).length)); // prettier-ignore
    const left = narrow ? 112 : Math.min(260, 24 + longName * 7);
    const unit = ["s", "×", "share"].includes(metric.unit) ? metric.unit : "";
    const right = (narrow ? 44 : 60) + (shown.some((s) => s.assumed) ? 56 : 0);
    // Roughly the width of the chart, to keep the names of the lines inside it.
    const wide = Math.min(window.innerWidth - (narrow ? 110 : 340), 1080);
    const numbers = points.map((p) => ({
      value: value(p) ?? 0,
      told:
        predictions.find(
          (q) => q.series === p.series && q.x[chart.x] === p.x[chart.x],
        )?.value ?? null,
      row: xs.indexOf(p.x[chart.x]),
      slot: shown.findIndex((s) => s.key === p.series),
      text:
        (value(p) === null ? words(p) : quantity(value(p), unit)) +
        (guess(p.series) ? " assumed" : ""),
    }));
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
            return [
              ...(p
                ? [
                    `<b>${text(words(p))}</b> ${text(s.label + (load ? `, with ${load}` : "") + (s.assumed ? ` (assumed: ${s.assumed})` : ""))}`,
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
        data: xs.map((x) => coordinate(x, variable.unit)),
        axisTick: { show: false },
        axisLine: { lineStyle: { color: palette.border } },
        axisLabel: {
          color: palette.text,
          interval: 0,
          width: left - 14,
          overflow: "break",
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
            const outlined = (slots[s.key]?.variant ?? 0) > 0;
            return {
              // Without a value there is no bar, but the words still need a place.
              value: value(p) ?? 0,
              point: p,
              itemStyle: {
                color: outlined ? surface : color(s.key),
                borderColor: p === selected ? palette.text : color(s.key),
                borderWidth:
                  value(p) === null ? 0 : p === selected || outlined ? 2 : 0,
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
            const [x, middle] = api.coord([api.value(0), api.value(2)]);
            const y = middle + (api.value(3) - (shown.length - 1) / 2) * step;
            const told = numbers[api.value(4)].told;
            const mark = told === null ? null : api.coord([told, 0])[0];
            return {
              type: "group",
              children: [
                ...(mark === null
                  ? []
                  : [
                      {
                        type: "line",
                        shape: { x1: mark, x2: mark, y1: y - 9, y2: y + 9 },
                        style: {
                          stroke: palette.text,
                          lineWidth: 3,
                          lineDash: [3, 2],
                        },
                      },
                    ]),
                {
                  type: "text",
                  x: Math.max(x, mark ?? x) + 7,
                  y,
                  style: {
                    text: numbers[api.value(4)].text,
                    fill: palette.text,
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
      {outside.map((l) => (
        <p className="hint" key={l.name}>
          Outside this chart: {l.name}.
        </p>
      ))}
    </>
  );
}
