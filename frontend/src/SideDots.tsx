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
  chartGaps,
  coordinate,
  fromAllRuns,
  gapReached,
  gapText,
  intervalName,
  intervalWords,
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
/** Why a row has no value: the words, and how near it came. */
type Note = { words: string; reached: string | null };
const noteLine = 15;
const noteGap = 4;
const noteLines = ({ words, reached }: Note, under: boolean) =>
  !reached ? [words] : under ? [`${words} (${reached})`] : [words, reached];
const noteHeight = (notes: Note[], under: boolean) =>
  notes.reduce((sum, n) => sum + noteLines(n, under).length * noteLine, 0) +
  Math.max(0, notes.length - 1) * noteGap;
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
  /** Without room beside the scale, words for a missing value stand below their row. */
  const under = useNarrow(1100);
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  const variable = study.variables.find((v) => v.key === chart.x)!;
  const { option, height } = useMemo(() => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const gaps = chartGaps(study, chart, points);
    const found = order([...points, ...gaps].map((p) => p.x[chart.x]));
    const stated = (variable.order ?? []).filter((x) => found.includes(x));
    const xs = [...stated, ...found.filter((x) => !stated.includes(`${x}`))];
    const shown = study.series.filter((s) =>
      [...points, ...gaps].some((p) => p.series === s.key),
    );
    // An empty place could be taken for a zero.
    const empty = (key: string) =>
      (study.gaps?.length ? xs : []).flatMap((x) => {
        if (points.some((p) => p.series === key && p.x[chart.x] === x))
          return [];
        const gap = gaps.find((g) => g.series === key && g.x[chart.x] === x);
        return [{ x, gap, key, words: gap ? gapText(gap) : "no data" }];
      });
    // The words stand beside the scale, where they cannot be taken for a value.
    const notes = shown
      .flatMap((s) => empty(s.key))
      .filter(
        (e) =>
          // If nothing works, it says little that it is never cheaper either.
          e.key !== chart.range?.start ||
          points.some(
            (p) => p.series === chart.range?.end && p.x[chart.x] === e.x,
          ),
      )
      .map((e) => ({ ...e, reached: e.gap ? gapReached(e.gap) : null }));
    const notesOf = (x: number | string) => notes.filter((n) => n.x === x);
    const rows = xs.flatMap((x) => [
      { x, words: false },
      ...(under && notesOf(x).length ? [{ x, words: true }] : []),
    ]);
    const rowOf = (x: number | string) => rows.findIndex((r) => r.x === x);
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
    const names = rows.map(({ x, words }) =>
      words
        ? ""
        : wrapped(
            kept(coordinate(x, variable.unit)),
            narrow ? 17 : under && notes.length ? 22 : 34,
          ),
    );
    const lines = names.map((n) => n.split("\n"));
    const left =
      14 + Math.max(...lines.flat().map((l) => l.length)) * (narrow ? 6.3 : 7);
    const band = Math.max(
      shown.filter((s) => s.key !== chart.range?.start).length * step + 12,
      Math.max(...lines.map((l) => l.length)) * 14 + 10,
      ...xs.map((x) => noteHeight(notesOf(x), under) + 10),
    );
    const numbers = !chart.range ? 24 : under ? 74 : 44;
    const beyond =
      under || !notes.length
        ? 0
        : 14 +
          Math.max(
            ...notes.map((n) =>
              Math.max(n.words.length * 6.6, (n.reached?.length ?? 0) * 6.2),
            ),
          );
    const right = numbers + beyond;
    // A long unit stands once below the axis; at each number it would leave room for few.
    const short = ["s", "×", "share", ""].includes(metric.unit);
    const axis = wrapped(
      `${metric.label}${short ? "" : ` (${plural(metric.unit)})`}`,
      narrow ? 30 : 99,
    );
    const top = marks.length * 16 + 8;
    const bottom = 34 + 14 * axis.split("\n").length;
    // Roughly the width of the chart, to keep the names of the lines inside it, also where
    // the chart stands in a folded part.
    const wide = Math.min(window.innerWidth - (narrow ? 110 : 370), 1050);
    // The two ends of a bar share the first lane of a row; any other series has its own.
    const range = chart.range;
    const isEnd = (key: string) => key === range?.start || key === range?.end;
    const lanes = shown.filter((s) => !isEnd(s.key));
    const count = lanes.length + (range ? 1 : 0);
    /** How far a series stands below the middle of each row. */
    const lower = (key: string) =>
      ((isEnd(key) ? 0 : lanes.findIndex((s) => s.key === key) + (range ? 1 : 0)) - (count - 1) / 2) * step; // prettier-ignore
    const at = (key: string | undefined, x: number | string) => {
      const p = points.find((p) => p.series === key && p.x[chart.x] === x);
      return p ? typical(p, metric.key) : null;
    };
    /** Where the bar of a row begins and ends; none if one end is missing or they cross. */
    // On a phone a short bar would be hidden behind the marks at its ends.
    const thick = narrow ? 14 : 10;
    const bar = (x: number | string) => {
      const [low, high] = [at(range?.start, x), at(range?.end, x)];
      return low !== null && high !== null && low < high ? { low, high } : null;
    };
    // Whole numbers are enough beside a dot; the row and the table give them in full.
    const number = (v: number) =>
      short
        ? quantity(v, metric.unit)
        : quantity(Math.abs(v) >= 10 ? Math.round(v) : v, "");
    /** The number beside a dot of a chart with bars. Without much room there is none left of the bar. */
    const beside = (p: Point) => {
      const value = typical(p, metric.key);
      if (!range || value === null) return null;
      const ends = isEnd(p.series) ? bar(p.x[chart.x]) : null;
      const start = p.series === range.start;
      if (under && ends)
        return start
          ? null
          : { side: "right", words: `${number(ends.low)} to ${number(ends.high)}` }; // prettier-ignore
      return { side: ends && start ? "left" : "right", words: number(value) };
    };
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
          // Only the dots have their row last; ranges and words begin with it.
          const [hit] = found;
          const row = hit?.value?.[hit.seriesType === "line" ? 1 : 0];
          const x = rows[row]?.x;
          if (x === undefined) return "";
          const told = shown.flatMap((s) => [
            ...points
              .filter((p) => p.series === s.key && p.x[chart.x] === x)
              .map((p) => {
                const value = typical(p, metric.key);
                const mean = meanOfRuns(p, metric.key);
                const around = spread(p, metric.key);
                const words = (v: number | null) => quantity(v, metric.unit);
                const more = mean
                  ? `${fromAllRuns(p, metric.key) ? "" : " mean"} (${intervalWords(mean, metric.unit)}, ${intervalName(mean)})`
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
            ...empty(s.key)
              .filter((e) => e.x === x)
              .map(
                (e) =>
                  `<b>${text(e.words)}</b> ${text(s.label + (e.gap ? `: ${e.gap.reason}` : ""))}`,
              ),
          ]);
          return `${text(`${variable.label}: ${coordinate(x, variable.unit)}`)}<br/>${told.join("<br/>")}`;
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
          formatter: (v: number) => quantity(v, short ? metric.unit : ""),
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
        splitLine: {
          show: true,
          interval: (row: number) => !rows[row]?.words,
          lineStyle: { color: palette.grid },
        },
      },
      series: [
        {
          name: "Rows",
          type: "custom",
          silent: true,
          clip: false,
          z: 6,
          encode: { x: [], y: 0 },
          // The lines between the rows lead the eye to the words outside the scale.
          data: notes.length
            ? rows.flatMap((r, i) =>
                i > 0 && !r.words && (!under || rows[i - 1].words) ? [[i]] : [],
              )
            : [],
          renderItem: ({ coordSys }: any, api: any) => {
            const y = Math.round(api.coord([0, api.value(0)])[1] - band / 2);
            return {
              type: "line",
              shape: {
                x1: under ? 0 : coordSys.x + coordSys.width,
                x2: api.getWidth(),
                y1: y,
                y2: y,
              },
              style: { stroke: palette.grid, lineWidth: 1 },
            };
          },
        },
        {
          name: "Without a value",
          type: "custom",
          silent: true,
          clip: false,
          z: 5,
          encode: { x: [], y: 0 },
          data: xs.flatMap((x) =>
            notesOf(x).length ? [[rowOf(x) + (under ? 1 : 0)]] : [],
          ),
          renderItem: ({ coordSys }: any, api: any) => {
            const row = api.value(0);
            const found = notesOf(rows[row].x);
            const middle = api.coord([0, row])[1];
            const from = under ? 10 : coordSys.x + coordSys.width + numbers;
            // Close to the row they belong to.
            let y = under
              ? middle - band / 2
              : middle - noteHeight(found, under) / 2;
            const children: any[] = under
              ? [
                  {
                    type: "rect",
                    // Hides the scale and any line of the chart behind the words.
                    shape: {
                      x: 0,
                      y: middle - band / 2 - 1,
                      width: api.getWidth(),
                      height: band + 2,
                    },
                    style: { fill: surface },
                  },
                ]
              : [];
            for (const note of found) {
              const lines = noteLines(note, under);
              const height = lines.length * noteLine;
              // Which series it is about; what does not apply is no result of any.
              const applies = note.gap?.applies !== false;
              if (applies)
                children.push({
                  type: "rect",
                  shape: { x: from, y: y + 1, width: 3, height: height - 2 },
                  style: { fill: color(note.key) },
                });
              children.push(
                ...lines.map((line, i) => ({
                  type: "text",
                  style: {
                    text: line,
                    x: from + 9,
                    y: y + (i + 0.5) * noteLine,
                    verticalAlign: "middle",
                    fill: applies ? palette.text : palette.muted,
                    font: `${narrow ? 11 : 12}px "DM Sans", sans-serif`,
                  },
                })),
              );
              y += height + noteGap;
            }
            return { type: "group", children };
          },
        },
        {
          name: range?.label,
          type: "custom",
          silent: true,
          z: 3,
          encode: { x: [1, 2], y: 0 },
          data: range
            ? xs.flatMap((x) => {
                const ends = bar(x);
                return ends ? [[rowOf(x), ends.low, ends.high]] : [];
              })
            : [],
          renderItem: (_: any, api: any) => {
            const [low, middle] = api.coord([api.value(1), api.value(0)]);
            const [high] = api.coord([api.value(2), api.value(0)]);
            return {
              type: "rect",
              shape: {
                x: low,
                y: middle + lower(range!.end) - thick / 2,
                width: high - low,
                height: thick,
              },
              style: { fill: palette.accent },
            };
          },
        },
        ...shown.flatMap((s, i) => {
          const own = points.filter(
            (p) => p.series === s.key && typical(p, metric.key) !== null,
          );
          const row = (p: Point) => rowOf(p.x[chart.x]);
          const ink = color(s.key);
          return [
            {
              name: s.label + " spread",
              type: "custom",
              silent: true,
              z: 3,
              encode: { x: [1, 2], y: 0 },
              // With bars, the interval is told when the reader points at the row.
              data: (range ? [] : own).map((p) => {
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
                const y = api.coord([0, api.value(0)])[1] + lower(s.key);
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
                  if (!api.value(3))
                    children.push(line(low, y - 6, low, y + 6));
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
              symbolOffset: [0, lower(s.key)],
              // Nothing lies between two settings.
              lineStyle: { width: 0 },
              data: own.map((p) => {
                const told = beside(p);
                return {
                  value: [typical(p, metric.key), row(p)],
                  point: p,
                  symbolSize:
                    (p === selected ? 16 : 12) -
                    (narrow && isEnd(p.series) ? 4 : 0),
                  itemStyle: {
                    color: ink,
                    borderColor: p === selected ? palette.text : surface,
                    borderWidth: p === selected ? 2 : 1,
                  },
                  label: {
                    show: !!told || p.n_failed > 0,
                    position: told?.side ?? "left",
                    color: palette.text,
                    fontSize: 12,
                    formatter:
                      told?.words ?? `${p.n_failed} of ${p.n_runs} unfinished`,
                  },
                };
              }),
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
      ],
    } as unknown as EChartsOption;
    return { option, height: top + bottom + rows.length * band };
  }, [study, chart, points, slots, selected, theme, narrow, under]);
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
