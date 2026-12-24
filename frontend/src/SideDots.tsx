import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { Chart } from "./Charts";
import {
  kept,
  markers,
  shortName,
  spread,
  text,
  useNarrow,
  useSeriesColor,
  wrapped,
  type ChartProps,
} from "./StudyCharts";
import {
  coordinate,
  intervalName,
  loadBehind,
  meanOfRuns,
  rangeOfRuns,
  order,
  plural,
  quantity,
  referenceText,
  typical,
  type Point,
} from "./study";
import { palettes, useTheme } from "./theme";

const step = 18;
/** Random runs of many named settings: a row for each, so that its name can be read. */
export function SideDots({
  study,
  chart,
  points,
  slots,
  selected,
  onSelect,
}: ChartProps) {
  const { theme } = useTheme();
  const color = useSeriesColor(slots);
  const narrow = useNarrow();
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  const variable = study.variables.find((v) => v.key === chart.x)!;
  const { option, height } = useMemo(() => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const xs = order(points.map((p) => p.x[chart.x]));
    const shown = study.series.filter((s) =>
      points.some((p) => p.series === s.key),
    );
    const marks = (chart.reference_lines ?? [])
      .flatMap((l) => (l.y == null ? [] : [{ ...l, y: l.y }]))
      .map((l) => ({
        at: l.y,
        name: referenceText(
          {
            y: l.y,
            // A phone has room for the first words; the legend has them all.
            label: narrow ? shortName(l).split(",")[0] : shortName(l),
          },
          metric.unit,
        ),
      }))
      .sort((a, b) => b.at - a.at);
    const end =
      (Math.max(
        ...points.flatMap((p) => {
          const around = spread(p, metric.key);
          return [
            typical(p, metric.key) ?? 0,
            around?.high ?? 0,
            meanOfRuns(p, metric.key)?.high ?? 0,
          ];
        }),
        ...marks.map((m) => m.at),
      ) || 1) * 1.02;
    const names = xs.map((x) =>
      wrapped(kept(coordinate(x, variable.unit)), narrow ? 17 : 34),
    );
    const lines = names.map((n) => n.split("\n"));
    const left =
      14 + Math.max(...lines.flat().map((l) => l.length)) * (narrow ? 6.3 : 7);
    const band = Math.max(
      shown.length * step + 12,
      Math.max(...lines.map((l) => l.length)) * 14 + 10,
    );
    const right = 24;
    const axis = wrapped(
      `${metric.label}${["s", "×", "share", ""].includes(metric.unit) ? "" : ` (${plural(metric.unit)})`}`,
      narrow ? 30 : 99,
    );
    const top = marks.length * 16 + 8;
    const bottom = 34 + 14 * axis.split("\n").length;
    // Roughly the width of the chart, to keep the names of the lines inside it, also where
    // the chart stands in a folded part.
    const wide = Math.min(window.innerWidth - (narrow ? 110 : 370), 1050);
    /** How far a series stands below the middle of each row. */
    const lower = (i: number) => (i - (shown.length - 1) / 2) * step;
    const option = {
      animation: false,
      backgroundColor: "transparent",
      textStyle: { color: palette.text, fontFamily: "DM Sans, sans-serif" },
      grid: { left, right, top, bottom },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow", axis: "y" },
        confine: true,
        extraCssText: "max-width:100%;white-space:normal;",
        backgroundColor: palette.tooltip,
        borderColor: palette.border,
        textStyle: { color: palette.text },
        formatter: (found: any) => {
          // The ranges are listed as well, with their values in another order.
          const dot = found.find((f: any) => f.seriesType === "line");
          const x = xs[dot?.value?.[1]];
          if (x === undefined) return "";
          const rows = shown.flatMap((s) =>
            points
              .filter((p) => p.series === s.key && p.x[chart.x] === x)
              .map((p) => {
                const value = typical(p, metric.key);
                const mean = meanOfRuns(p, metric.key);
                const around = spread(p, metric.key);
                const words = (v: number | null) => quantity(v, metric.unit);
                const more = mean
                  ? ` mean (${words(mean.low)} to ${words(mean.high)}, ${intervalName(mean)})`
                  : around
                    ? around.tail
                      ? ` median, ${words(around.high)} p95`
                      : ` median (${words(around.low)} to ${words(around.high)})`
                    : "";
                const load = loadBehind(p);
                return `<b>${text(value === null ? "no finished run" : words(value) + more)}</b> ${text(
                  s.label +
                    (load ? `, with ${load}` : "") +
                    (p.n_failed
                      ? `, ${p.n_failed} of ${p.n_runs} unfinished`
                      : ""),
                )}`;
              }),
          );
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
          formatter: (v: number) => quantity(v, metric.unit),
        },
        splitLine: { showMaxLine: false, lineStyle: { color: palette.grid } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: names,
        axisTick: { show: false },
        axisLine: { lineStyle: { color: palette.border } },
        axisLabel: { color: palette.text, interval: 0, lineHeight: 14 },
        // The rows of a setting belong together.
        splitLine: { show: true, lineStyle: { color: palette.grid } },
      },
      series: shown.flatMap((s, i) => {
        const own = points.filter(
          (p) => p.series === s.key && typical(p, metric.key) !== null,
        );
        const row = (p: Point) => xs.indexOf(p.x[chart.x]);
        const ink = color(s.key);
        return [
          {
            name: s.label + " spread",
            type: "custom",
            silent: true,
            z: 3,
            encode: { x: [1, 2], y: 0 },
            data: own.map((p) => {
              const around = spread(p, metric.key);
              const ci =
                // The bar itself shows the range of the runs.
                (rangeOfRuns(p, metric.key)
                  ? null
                  : meanOfRuns(p, metric.key)) ??
                p.metrics[metric.key]?.ci?.find((c) => c.statistic === "p95");
              return [
                row(p),
                around?.low ?? NaN,
                around?.high ?? NaN,
                around?.tail ? 1 : 0,
                around && !around.tail && !around.mean ? 1 : 0,
                ci ? (ci.low ?? 0) : NaN,
                ci ? (ci.high ?? end) : NaN,
              ];
            }),
            renderItem: (_: any, api: any) => {
              const y = api.coord([0, api.value(0)])[1] + lower(i);
              const at = (n: number) => api.coord([api.value(n), 0])[0];
              const [low, high] = [at(1), at(2)];
              const line = (
                x1: number,
                y1: number,
                x2: number,
                y2: number,
              ) => ({
                type: "line",
                shape: { x1, y1, x2, y2 },
                style: {
                  stroke: ink,
                  lineWidth: 2,
                  lineDash: api.value(4) ? [3, 3] : undefined,
                },
              });
              const children: any[] = [];
              if (Number.isFinite(low) && Number.isFinite(high)) {
                children.push(line(low, y, high, y));
                children.push(line(high, y - 6, high, y + 6));
                if (!api.value(3)) children.push(line(low, y - 6, low, y + 6));
              }
              if (Number.isFinite(api.value(5)))
                children.push({
                  type: "rect",
                  shape: {
                    x: at(5),
                    y: y - 5,
                    width: at(6) - at(5),
                    height: 10,
                  },
                  style: { fill: ink, opacity: 0.3 },
                });
              return { type: "group", children };
            },
          },
          {
            name: s.label,
            type: "line",
            z: 4,
            symbol: "path://" + markers[slots[s.key]?.marker ?? 0],
            symbolOffset: [0, lower(i)],
            // Nothing lies between two settings.
            lineStyle: { width: 0 },
            data: own.map((p) => ({
              value: [typical(p, metric.key), row(p)],
              point: p,
              symbolSize: p === selected ? 16 : 12,
              itemStyle: {
                color: ink,
                borderColor: p === selected ? palette.text : surface,
                borderWidth: p === selected ? 2 : 1,
              },
              label: {
                show: p.n_failed > 0,
                position: "left",
                color: palette.text,
                fontSize: 12,
                formatter: `${p.n_failed} of ${p.n_runs} unfinished`,
              },
            })),
            markLine:
              i > 0
                ? undefined
                : {
                    silent: true,
                    symbol: "none",
                    animation: false,
                    precision: 20,
                    // Behind the data, so that it hides no point.
                    z: 2,
                    data: marks.map((m, n) => ({
                      xAxis: m.at,
                      lineStyle: {
                        color: palette.text,
                        width: 2,
                        type: "solid",
                      },
                      label: {
                        show: true,
                        // Above the plot; the axis of the names runs downwards.
                        position: "start",
                        distance: 2 + n * 16,
                        align: "left",
                        offset: [
                          Math.min(0, wide - left - (m.at / end) * (wide - left - right) - m.name.length * (narrow ? 5.8 : 6.4)), // prettier-ignore
                          0,
                        ],
                        color: palette.text,
                        fontSize: narrow ? 11 : 12,
                        formatter: () => m.name,
                      },
                    })),
                  },
          },
        ];
      }),
    } as unknown as EChartsOption;
    return { option, height: top + bottom + xs.length * band };
  }, [study, chart, points, slots, selected, theme, narrow]);
  return (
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
  );
}
