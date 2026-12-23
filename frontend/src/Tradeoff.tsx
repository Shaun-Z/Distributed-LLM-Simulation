import { useMemo, useRef, type CSSProperties, type ReactNode } from "react";
import type { EChartsOption } from "echarts";
import { Chart } from "./Charts";
import { Refs } from "./Devices";
import {
  dashes,
  lineMark,
  markers,
  shortName,
  text,
  useNarrow,
  wrapped,
  type ChartProps,
} from "./StudyCharts";
import type { DeviceFile } from "./hardware";
import { palettes, useTheme, type Theme } from "./theme";
import { TableWrap, TermTip } from "./ui";
import {
  logTicks,
  lower,
  order,
  publishedSlots,
  quantity,
  seriesColors,
  type Look,
  type Point,
} from "./study";
import { placeLabel, type Rect } from "./labels";
import {
  against,
  askedOf,
  axesOf,
  axisTitle,
  bestWithin,
  curvesOf,
  frontier,
  predictedBoundary,
  setting,
  stairs,
  stretches,
  type Axis,
  type Curve,
} from "./frontier";

/**
 * Curves of a variable have an order, so their colors do too: every step has a contrast of
 * at least 3.4 with the card, and neighbors can be told apart with a color deficiency.
 */
const ramp = {
  dark: ["#b9f2e3", "#4fc3e8", "#5b8df5", "#8d63dd"],
  light: ["#0f9d8a", "#1b7fc9", "#3a4fc4", "#3b1f7a"],
};
/** Backgrounds of the strip, weak enough for the text on them. */
const tints = {
  dark: ["#7a4518", "#1e6152", "#5d5214", "#7a2f52"],
  light: ["#fbd6bb", "#bfe9dc", "#f1e3a4", "#f8cfe0"],
};
const unnamed = "Not recorded";

type CurveLook = {
  color: string;
  marker: number;
  stroke: keyof typeof dashes;
  /** Not simulated: the markers are not filled. */
  hollow?: boolean;
};
export function curveLooks(
  curves: Curve[],
  theme: Theme,
  slots: Record<string, Look>,
  ordered: boolean,
): CurveLook[] {
  // Curves of the same value have the same color, however their results were found.
  const values = order(curves.flatMap((c) => c.value ?? []));
  const own = curves.filter((c) => !c.published && !c.calculated);
  const twice = own.some((c) =>
    own.some((o) => o !== c && o.value !== undefined && o.value === c.value),
  );
  const tones = ramp[theme];
  return curves.map((c) => {
    if (c.published) {
      const i = curves.filter((o) => o.published).indexOf(c);
      const slot = slots[c.series.key]?.slot ?? publishedSlots[i % 3];
      return {
        color: seriesColors[theme][slot],
        marker: 6 + (i % 2),
        stroke: "dashdot",
      };
    }
    if (!ordered) {
      const look = slots[c.series.key];
      return {
        color: seriesColors[theme][look?.slot ?? 0],
        marker: look?.marker ?? 0,
        stroke: c.calculated ? "dotted" : (look?.stroke ?? "solid"),
        hollow: c.calculated,
      };
    }
    const rank = c.value === undefined ? 0 : values.indexOf(c.value);
    // Fewer values than tones take them from the whole range; more than tones share them.
    const tone =
      values.length < 2
        ? 1
        : Math.round((rank / (values.length - 1)) * (tones.length - 1));
    const like = own.findIndex((o) =>
      c.calculated ? o.value === c.value : o === c,
    );
    return {
      color: tones[tone],
      marker: (like < 0 ? own.length + rank : like) % 6,
      stroke: c.calculated
        ? "dotted"
        : twice && c.source > 0
          ? "dashed"
          : "solid",
      hollow: c.calculated,
    };
  });
}

/**
 * Whether the word for the better direction stands below the plot: where less is better,
 * prices and limits run along the bottom. A narrow screen has no room beside the title.
 */
const outsideWord = (y: Axis, narrow: boolean) => y.better < 0 && !narrow;

/** The title of the vertical axis, and the room above and below the plot. */
const frame = (y: Axis, log: boolean, narrow: boolean) => {
  const title = wrapped(
    axisTitle(y, ["↑", "↓"]) + (log ? " (log scale)" : ""),
    narrow ? 42 : 120,
  );
  return {
    title,
    top: (narrow ? 62 : 50) + 14 * title.split("\n").length,
    bottom: narrow ? 64 : 50,
  };
};

/** Where a curve comes from if not from a simulation, for its name in a key or a table. */
const origin = (c: Curve) =>
  c.published
    ? "published, not simulated"
    : c.calculated
      ? unsaid(c)
        ? "calculated, not simulated"
        : "not simulated"
      : null;
/** Whether the name of a calculated curve does not say yet that it is one. */
const unsaid = (c: Curve) => c.calculated && !/calculated/i.test(c.label);

function Mark({ look }: { look: CurveLook }) {
  return (
    <i
      className="line-mark"
      dangerouslySetInnerHTML={{ __html: lineMark(look.color, look) }}
    />
  );
}

export function Tradeoff({
  study,
  chart,
  points,
  thresholds,
  slots,
  selected,
  onSelect,
  slow,
  onSlow,
  devices,
}: ChartProps & {
  /** Whether the results on slower devices are shown. */
  slow: boolean;
  onSlow: (slow: boolean) => void;
  devices?: DeviceFile | null;
}) {
  const { theme } = useTheme();
  const narrow = useNarrow();
  const [left, right] = narrow ? [58, 12] : [78, 30];
  const height = narrow ? 400 : 440;
  const view = useMemo(() => {
    const axes = axesOf(study, chart, slow);
    const [x, y] = axes;
    const every = curvesOf(study, chart, points);
    const all = curveLooks(every, theme, slots, !!chart.curves);
    const given = (c: Curve) =>
      c.points.some((p) => x.of(p) !== null && y.of(p) !== null) ||
      !c.points.some((p) => p.n_success > 0 || p.basis);
    const curves = every.filter(given);
    const looks = all.filter((_, i) => given(every[i]));
    const drawn = curves.map((curve) => ({
      curve,
      boundary: frontier(curve.points, axes),
      predicted: predictedBoundary(study, chart, curve, slow),
    }));
    // The same axes in both views, so that the switch shows how far the points move.
    const both = chart.slow
      ? [axesOf(study, chart, false), axesOf(study, chart, true)]
      : [axes];
    const limits = thresholds.flatMap((t) =>
      t.limits
        .filter((l) => [chart.x, chart.metric].includes(l.metric))
        .map((l) => ({
          label: t.label,
          value: (l.max ?? l.min)!,
          upper: l.max != null,
          across: l.metric === chart.metric,
        })),
    );
    const references = chart.reference_lines ?? [];
    const scaleOf = (i: 0 | 1) => {
      const values = [
        ...both.flatMap((pair) => points.flatMap((p) => pair[i].of(p) ?? [])),
        ...drawn.flatMap((d) => d.predicted.map((p) => (i ? p.y! : p.x!))),
        ...references.flatMap((l) => (i ? l.y : l.x) ?? []),
      ];
      const log =
        (i ? chart.y_scale : chart.x_scale) === "log" &&
        values.every((v) => v > 0);
      const ends = [Math.min(...values), Math.max(...values)];
      // A limit far from every point would squeeze them together, so it is named instead.
      const near = limits
        .filter((l) => l.across === !!i && l.value > 0)
        .filter((l) =>
          log
            ? l.value > ends[0] / 5 && l.value < ends[1] * 5
            : l.value < ends[1] * 2,
        );
      const all = [...values, ...near.map((l) => l.value)];
      const [low, high] = log
        ? [Math.min(...all) / 1.25, Math.max(...all) * 1.25]
        : [Math.min(0, ...all), Math.max(...all) * 1.08];
      const at = log ? Math.log : (v: number) => v;
      return {
        log,
        low,
        high,
        near,
        share: (v: number) => (at(v) - at(low)) / (at(high) - at(low)),
      };
    };
    return {
      axes,
      x,
      y,
      curves,
      /** With finished runs, but without a value for this chart. */
      without: every.filter((c) => !given(c)),
      looks,
      drawn,
      limits,
      references,
      scales: [scaleOf(0), scaleOf(1)] as const,
    };
  }, [study, chart, points, thresholds, slots, theme, slow]);
  const { x, y, curves, looks, drawn, scales } = view;
  const among = points.filter((p) => p.basis !== "published");
  const limiterOf = (key?: string | null) =>
    study.limiters?.find((l) => l.key === key);

  // On a narrow screen the names of two lines would cover the points.
  const named = narrow && view.references.length > 1;

  const plot = useRef<HTMLDivElement>(null);
  const placing = useRef<{
    nameAt: (curve: number, size: Rect) => Rect | null;
    state: { names: Rect[]; first: number; curveOf: number[] };
  }>(null);
  const option = useMemo((): EChartsOption => {
    const palette = palettes[theme];
    const surface = theme === "dark" ? "#111720" : "#ffffff";
    const label = { color: palette.text, fontSize: narrow ? 11 : 12 };
    const halo = { textBorderColor: surface, textBorderWidth: 3 };
    const series: any[] = [];
    const [sx, sy] = scales;
    const { title, top, bottom } = frame(y, sy.log, narrow);
    /** Set again whenever the chart is laid out, beginning with the first name. */
    const state = { names: [] as Rect[], first: -1, curveOf: [] as number[] };
    const texts: ((box: Rect) => Rect)[] = [];
    const nameAt = (i: number, size: Rect) => {
      const box = {
        x: left,
        y: top,
        width: (plot.current?.clientWidth ?? 900) - left - right,
        height: height - top - bottom,
      };
      const at = ([a, b]: number[]): [number, number] => [
        box.x + sx.share(a) * box.width,
        box.y + (1 - sy.share(b)) * box.height,
      ];
      const places = (list: Point[]) =>
        list.flatMap((p) => {
          const [a, b] = [x.of(p), y.of(p)];
          return a === null || b === null ? [] : [at([a, b])];
        });
      const lineOf = (d: (typeof drawn)[number]) => {
        const ends = d.boundary.map(
          (p) => [x.of(p)!, y.of(p)!] as [number, number],
        );
        const line = (d.curve.published ? ends : stairs(ends)).map(at);
        return line.slice(1).flatMap(([a, b], j) => {
          const [c, e] = line[j];
          const n = Math.ceil(Math.hypot(a - c, b - e) / 8);
          return Array.from({ length: n }, (_, k): [number, number] => [
            c + ((a - c) * k) / n,
            e + ((b - e) * k) / n,
          ]);
        });
      };
      const shapes = drawn.map((d) => [
        ...places(d.curve.points),
        ...lineOf(d),
      ]);
      const across = [
        ...view.references.flatMap((l) => l.y ?? []),
        ...sy.near.map((l) => l.value),
      ].flatMap((value) => {
        const line = box.y + (1 - sy.share(value)) * box.height;
        const n = Math.ceil(box.width / 8);
        return Array.from({ length: n }, (_, k): [number, number] => [
          box.x + 8 * k,
          line,
        ]);
      });
      const upright = [
        ...view.references.flatMap((l) => l.x ?? []),
        ...sx.near.map((l) => l.value),
      ].flatMap((value) => {
        const line = box.x + sx.share(value) * box.width;
        const n = Math.ceil(box.height / 8);
        return Array.from({ length: n }, (_, k): [number, number] => [
          line,
          box.y + 8 * k,
        ]);
      });
      const curves = shapes.filter((_, j) => j !== i).flat();
      const found = placeLabel(size, places(drawn[i].boundary).reverse(), {
        box: { ...box, width: box.width + right },
        taken: [...state.names, ...texts.map((t) => t(box))],
        points: places(points),
        lines: [...drawn.flatMap(lineOf), ...across, ...upright],
        mine: shapes[i],
        curves,
        // A price or a limit beside a name would be read as what it names, too.
        others: [...curves, ...across, ...upright],
      });
      if (found) state.names.push(found);
      return found;
    };
    state.first = drawn.findIndex(
      (d) => d.boundary.length && !d.curve.published,
    );
    // The chart keeps the function of its first options, so it asks for the present ones.
    placing.current = { nameAt, state };
    const dots = (
      list: Point[],
      look: CurveLook,
      size: number,
      opacity: number,
      z: number,
    ) => ({
      type: "line",
      lineStyle: { width: 0 },
      showAllSymbol: true,
      symbol: "path://" + markers[look.marker],
      z,
      data: list.map((p) => ({
        value: [x.of(p), y.of(p)],
        // The chart copies its data, so the point itself would not be found again.
        index: points.indexOf(p),
        symbolSize: p === selected ? size + 5 : size,
        itemStyle: {
          color: look.hollow ? surface : look.color,
          opacity: p === selected ? 1 : opacity,
          borderColor:
            p === selected ? palette.text : look.hollow ? look.color : surface,
          borderWidth: p === selected || look.hollow ? 2 : opacity < 1 ? 0 : 1,
        },
      })),
    });
    drawn.forEach(({ curve, boundary, predicted }, i) => {
      const look = looks[i];
      const place = (p: Point): [number, number] => [x.of(p)!, y.of(p)!];
      series.push(
        dots(
          curve.points.filter(
            (p) =>
              x.of(p) !== null && y.of(p) !== null && !boundary.includes(p),
          ),
          look,
          7,
          0.45,
          2,
        ),
        {
          type: "line",
          symbol: "none",
          silent: true,
          z: 4,
          lineStyle: {
            color: look.color,
            width: 3,
            type: dashes[look.stroke],
          },
          // A published curve is joined as its source draws it.
          data: curve.published
            ? boundary.map(place)
            : stairs(boundary.map(place)),
        },
        dots(boundary, look, 13, 1, 5),
      );
      const last = boundary.at(-1);
      if (last && !curve.published) {
        state.curveOf[series.length] = i;
        series.push({
          type: "line",
          symbolSize: 1,
          symbol: "circle",
          silent: true,
          z: 7,
          itemStyle: { color: "transparent" },
          data: [place(last)],
          label: {
            show: true,
            position: "top",
            formatter: () =>
              curve.label + (unsaid(curve) ? ", calculated" : ""),
            ...label,
            fontWeight: 600,
            ...halo,
          },
          labelLayout: ({
            labelRect,
            seriesIndex,
          }: {
            labelRect: Rect;
            seriesIndex: number;
          }) => {
            const now = placing.current!;
            const curve = now.state.curveOf[seriesIndex];
            if (curve === undefined) return { x: -9999 };
            if (curve === now.state.first) now.state.names = [];
            const found = now.nameAt(curve, labelRect);
            // Without a free place the key has to do.
            return found
              ? { x: found.x, y: found.y, align: "left", verticalAlign: "top" }
              : { x: -9999 };
          },
        });
      }
      // Dots in two colors, one after the other: where prediction and simulation agree, one
      // of them shows on the simulated line whatever its color, the other beside it.
      if (predicted.length)
        series.push(
          ...[palette.text, surface].map((color, i) => ({
            type: "line",
            symbol: "none",
            silent: true,
            z: 6,
            lineStyle: {
              width: 3,
              type: [2, 6],
              dashOffset: 4 * i,
              cap: "butt",
              color,
            },
            data: stairs(predicted.map((p) => [p.x!, p.y!])),
          })),
        );
    });
    // Before the first layout only the window tells how wide the chart will be.
    const whole =
      plot.current?.clientWidth ||
      Math.min(window.innerWidth - (narrow ? 60 : 300), 1080);
    const wide = whole - left - right;
    const above = sx.near
      .filter((l) => !l.across)
      .sort((a, b) => a.value - b.value);
    const mark = (
      at: object,
      text: string,
      style: object,
      more: object = {},
    ) => ({
      ...at,
      lineStyle: { color: palette.text, ...style },
      label: { show: true, formatter: () => text, ...label, ...halo, ...more },
    });
    const dashed = { width: 1.5, type: [6, 4] };
    /** The name above an upright limit, and the room that it takes. */
    const nameOf = (l: (typeof above)[number]) => {
      const text = limitText(l, x.metric.unit);
      const at = left + sx.share(l.value) * (whole - left - right);
      const size = text.length * 6.6;
      // Near an edge the text ends or begins at its line instead of being cut off.
      const align =
        whole - at < size / 2 ? "right" : at < size / 2 ? "left" : "center";
      const from = at - { right: size, left: 0, center: size / 2 }[align];
      return { text, align, from, to: from + size };
    };
    /** The place on a horizontal line where its text covers the fewest points. */
    const emptiest = (value: number, name: string) => {
      const width = Math.min(0.9, (name.length * 6.6 + 10) / wide);
      const share = ([a, b]: [number, number]) => ({
        a: sx.share(a),
        b: sy.share(b) - sy.share(value),
      });
      const shown = drawn.flatMap((d) => {
        const spots = (list: Point[]) =>
          list.flatMap((p): [number, number][] => {
            const [a, b] = [x.of(p), y.of(p)];
            return a === null || b === null ? [] : [[a, b]];
          });
        const ends = spots(d.boundary);
        const line = (d.curve.published ? ends : stairs(ends)).map(share);
        return [
          ...spots(d.curve.points).map(share),
          // Also between two points, where a line runs.
          ...line.slice(1).flatMap((end, i) =>
            Array.from({ length: 21 }, (_, t) => ({
              a: line[i].a + (t / 20) * (end.a - line[i].a),
              b: line[i].b + (t / 20) * (end.b - line[i].b),
            })),
          ),
        ];
      });
      // The price itself, at the end of the text, matters more than its name.
      const figure = ((name.length - name.lastIndexOf(":")) * 6.6) / wide;
      const tall = 19 / (height - top - bottom);
      const covered = (place: string) => {
        const from =
          (1 - width) *
          (place.includes("Start") ? 0 : place.includes("End") ? 1 : 0.5);
        const up = place.endsWith("Top") ? 1 : -1;
        return shown
          .filter(({ b }) => b * up > -0.02 && b * up < tall)
          .reduce((sum, { a }) => {
            const at = a - from;
            if (at < 0 || at > width) return sum;
            return sum + (at > width - figure ? 20 : 1);
          }, 0);
      };
      // Of two lines close to each other, the upper one has its name above, the other below.
      const near = view.references
        .flatMap((l) => (l.y != null ? sy.share(l.y) - sy.share(value) : []))
        .filter((d) => d !== 0 && Math.abs(d) < 0.1);
      return [
        "insideStartTop",
        "insideEndTop",
        "insideStartBottom",
        "insideEndBottom",
        "insideMiddleTop",
        "insideMiddleBottom",
      ]
        .filter(
          (place) =>
            !near.length || place.endsWith(near[0] > 0 ? "Bottom" : "Top"),
        )
        .map((place) => ({ place, n: covered(place) }))
        .sort((p, q) => p.n - q.n)[0].place;
    };
    /** The text on a horizontal line, for the names of the curves to keep clear of. */
    const onLine = (value: number, text: string, place: string) => {
      const rows = wrapped(text, narrow ? 34 : 99).split("\n");
      const width = Math.max(...rows.map((row) => row.length)) * 6.6 + 10;
      const tall = rows.length * 14 + 6;
      texts.push((box) => {
        const line = box.y + (1 - sy.share(value)) * box.height;
        return {
          x:
            box.x +
            (box.width - width) *
              (place.includes("Start") ? 0 : place.includes("End") ? 1 : 0.5),
          y: place.endsWith("Top") ? line - tall : line,
          width,
          height: tall,
        };
      });
      return { position: place };
    };
    const limitText = (l: (typeof view.limits)[number], unit: string) =>
      `${l.label}: ${l.upper ? "≤" : "≥"} ${quantity(l.value, unit)}`;
    // The word in the best corner, if it stands inside the plot.
    if (!outsideWord(y, narrow))
      texts.push((box) => ({
        x: x.better > 0 ? box.x + box.width - 80 : box.x,
        y: y.better > 0 ? box.y : box.y + box.height - 36,
        width: 80,
        height: 36,
      }));
    series.push({
      // An empty series would be dropped together with its lines.
      type: "line",
      symbol: "none",
      silent: true,
      z: 1,
      data: [[sx.high, sy.low]],
      markLine: {
        silent: true,
        symbol: "none",
        animation: false,
        precision: 20,
        data: [
          ...above.map((l, i) => {
            const [here, before] = [nameOf(l), i ? nameOf(above[i - 1]) : null];
            // Of two names that would meet, every other one stands a line higher.
            const close = i % 2 === 1 && before && here.from < before.to + 10;
            return mark({ xAxis: l.value }, here.text, dashed, {
              position: "end",
              distance: close ? 20 : 5,
              align: here.align,
            });
          }),
          ...sy.near.map((l) =>
            mark(
              { yAxis: l.value },
              limitText(l, y.metric.unit),
              dashed,
              onLine(l.value, limitText(l, y.metric.unit), "insideStartTop"),
            ),
          ),
          ...view.references.map((l) => ({
            ...(l.y != null ? { yAxis: l.y } : { xAxis: l.x! }),
            lineStyle: { color: palette.text, width: 2, type: "solid" },
            label: { show: false },
          })),
        ],
      },
    });
    // Their names lie above the points, which would hide a letter or a digit.
    series.push({
      type: "line",
      symbol: "none",
      silent: true,
      z: 8,
      data: [[sx.high, sy.low]],
      markLine: {
        silent: true,
        symbol: "none",
        animation: false,
        precision: 20,
        z: 8,
        data: [
          ...(named ? [] : view.references).map((l) => {
            // The note below the chart has a remark in brackets, too long to stand here.
            const said = l.note ? shortName(l) : l.label;
            const name = `${said}: ${quantity(l.y ?? l.x, (l.y != null ? y : x).metric.unit)}`;
            return l.y != null
              ? mark(
                  { yAxis: l.y },
                  wrapped(name, narrow ? 34 : 99),
                  { width: 0 },
                  onLine(l.y, name, emptiest(l.y, name)),
                )
              : mark({ xAxis: l.x! }, name, { width: 0 }, { position: "end" });
          }),
        ],
      },
    });
    const axis = (i: 0 | 1) => {
      const { log, low, high } = scales[i];
      const ticks = log ? { customValues: logTicks(low, high) } : {};
      return {
        type: log ? ("log" as const) : ("value" as const),
        min: low,
        max: high,
        axisTick: ticks,
        axisLabel: {
          ...label,
          ...ticks,
          hideOverlap: true,
          ...(log
            ? { showMinLabel: true, showMaxLabel: true }
            : { showMaxLabel: false }),
          formatter: (v: number) => quantity(v),
        },
        axisLine: { onZero: false, lineStyle: { color: palette.border } },
        splitLine: { lineStyle: { color: palette.grid }, show: i === 1 },
        nameTextStyle: label,
      };
    };
    return {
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
        trigger: "item",
        confine: true,
        extraCssText: "max-width:100%;white-space:normal;",
        backgroundColor: palette.tooltip,
        borderColor: palette.border,
        textStyle: { color: palette.text },
        formatter: (hit: any) => {
          const p: Point | undefined = points[hit.data?.index];
          const i = drawn.findIndex((d) => p && d.curve.points.includes(p));
          if (!p || i < 0) return "";
          const { curve, boundary } = drawn[i];
          const limit = limiterOf(slow ? p.limited_by_slow : p.limited_by);
          return [
            `${lineMark(looks[i].color, looks[i], 'style="vertical-align:middle"')} <b>${text(curve.label)}</b>`,
            text(setting(study, chart, p, among)),
            ...[y, x].map(
              (a) =>
                `<b>${text(quantity(a.of(p), a.metric.unit))}</b> ${text(a.metric.label)}`,
            ),
            limit && `Limited by: ${text(lower(limit.label))}`,
            curve.calculated && "<b>Calculated, not simulated</b>",
            curve.published
              ? "Published, no run"
              : boundary.includes(p)
                ? "On the boundary: no tested setting of this curve is better in both"
                : "Behind the boundary: another tested setting is at least as good in both",
          ]
            .filter(Boolean)
            .join("<br/>");
        },
      },
      xAxis: {
        ...axis(0),
        name: wrapped(
          axisTitle(x, ["→", "←"]) + (sx.log ? " (log scale)" : ""),
          narrow ? 40 : 120,
        ),
        nameLocation: "middle",
        nameGap: narrow ? 38 : 30,
      },
      yAxis: {
        ...axis(1),
        name: title,
        nameLocation: "end",
        nameGap: narrow ? 46 : 34,
        nameTextStyle: {
          ...label,
          align: "left",
          padding: [0, 0, 0, 8 - left],
        },
      },
      series,
    } as EChartsOption;
  }, [view, theme, narrow, selected, slow]);

  const segments = drawn.map((d) => stretches(d.boundary, x, slow));
  const rows = drawn.flatMap((d, i) =>
    !d.curve.published && segments[i].some((s) => s.limit) ? [i] : [],
  );
  const used = [
    ...new Set(rows.flatMap((i) => segments[i].map((s) => s.limit))),
  ];
  const tint = (key: string | null) => {
    const i = study.limiters?.findIndex((l) => l.key === key) ?? -1;
    return i < 0 ? undefined : tints[theme][i % 4];
  };
  const part = (s: { from: number | null; to: number }): CSSProperties => {
    const ends = [
      s.from === null ? (x.better > 0 ? 0 : 1) : scales[0].share(s.from),
      scales[0].share(s.to),
    ].sort((a, b) => a - b);
    return {
      left: `${ends[0] * 100}%`,
      width: `${(ends[1] - ends[0]) * 100}%`,
    };
  };
  /** Roughly: the real width is not known here. */
  const wide = (s: { from: number | null; to: number }) =>
    (parseFloat(String(part(s).width)) / 100) * (narrow ? 230 : 900);
  const variable = study.variables.find((v) => v.key === chart.curves);
  const slower =
    chart.slow && study.metrics.find((m) => m.key === chart.slow!.metric);
  /** Whether a point lies where the word in the best corner would stand. */
  const cornered = points.some((p) => {
    const [a, b] = [x.of(p), y.of(p)];
    if (a === null || b === null) return false;
    const [across, up] = [scales[0].share(a), scales[1].share(b)];
    return (
      (x.better > 0 ? 1 - across : across) < (narrow ? 0.4 : 0.12) &&
      (y.better > 0 ? 1 - up : up) < 0.16
    );
  });
  // The word in the best corner moves off a line that would run through it.
  const corner = (() => {
    // Below the plot, beside the title of the horizontal axis, nothing can run through it.
    if (outsideWord(y, narrow)) return 4;
    const { top, bottom } = frame(y, scales[1].log, narrow);
    const tall = height - top - bottom;
    const edge = y.better > 0 ? top : bottom;
    const word = (y.better > 0 ? (narrow ? 100 : 74) : narrow ? 74 : 60) - edge;
    const crossing = [
      ...view.references.flatMap((l) => l.y ?? []),
      ...scales[1].near.map((l) => l.value),
    ]
      .map((v) => {
        const share = scales[1].share(v);
        return (y.better > 0 ? 1 - share : share) * tall;
      })
      .filter((at) => at > word - 6 && at < word + 24);
    return edge + (crossing.length ? Math.max(...crossing) + 8 : word);
  })();
  const outside = view.limits.filter(
    (l) => !scales.some((s) => s.near.includes(l)),
  );
  return (
    <>
      <div className="chart-key">
        {variable && <strong>{variable.label}:</strong>}
        {curves.map((c, i) => (
          <span key={c.key} title={c.series.definition ?? undefined}>
            <Mark look={looks[i]} />
            {c.label}
            {c.along && <em>with {c.along}</em>}
            {origin(c) && <em>{origin(c)}</em>}
          </span>
        ))}
        <span>
          <svg
            width="10"
            height="10"
            viewBox="0 0 14 14"
            opacity=".45"
            aria-hidden
          >
            <path d={markers[0]} fill="var(--viz-text)" />
          </svg>
          Behind the boundary
        </span>
        {drawn.some((d) => d.predicted.length > 0) && (
          <span>
            <i className="line dotted" />
            Predicted boundary
          </span>
        )}
        {scales.some((s) => s.near.length > 0) && (
          <span>
            <i className="line dashed" /> Limit
          </span>
        )}
        {named &&
          view.references.map((l) => (
            <span key={l.label}>
              <i className="line reference" /> {l.label}:{" "}
              {quantity(l.y ?? l.x, (l.y != null ? y : x).metric.unit)}
            </span>
          ))}
        {chart.slow && (
          <div className="segmented">
            {[false, true].map((on) => (
              <button
                key={String(on)}
                className={slow === on ? "selected" : ""}
                aria-pressed={slow === on}
                onClick={() => onSlow(on)}
              >
                {on ? "With slower devices" : "As simulated"}
              </button>
            ))}
          </div>
        )}
      </div>
      <div className="tradeoff-plot" ref={plot}>
        <Chart
          option={option}
          height={height}
          label={`${chart.title}. The best tested settings are in the table below.`}
          onClick={(data) => {
            const hit = points[(data as { index?: number })?.index ?? -1];
            if (hit) onSelect(hit);
          }}
        />
        {(!cornered || outsideWord(y, narrow)) && (
          <span
            className="better"
            aria-hidden
            style={{
              [x.better > 0 ? "right" : "left"]:
                (x.better > 0 ? right : left) + 10,
              [y.better > 0 ? "top" : "bottom"]: corner,
            }}
          >
            {y.better > 0
              ? x.better > 0
                ? "better ↗"
                : "↖ better"
              : x.better > 0
                ? "better ↘"
                : "↙ better"}
          </span>
        )}
      </div>
      {outside.map((l) => (
        <p className="hint" key={l.label + l.value}>
          Outside this chart: {l.label} limit,{" "}
          {quantity(l.value, (l.across ? y : x).metric.unit)}.
        </p>
      ))}
      {rows.length > 0 && (
        <div className="limiters">
          <h4>What limits the best tested settings</h4>
          <div className="chart-key">
            {used.map((key) => {
              const info = limiterOf(key);
              return (
                <span key={key}>
                  <i className="swatch" style={{ background: tint(key) }} />
                  {info?.definition ? (
                    <TermTip
                      term={{ term: info.label, definition: info.definition }}
                    />
                  ) : (
                    (info?.label ?? unnamed)
                  )}
                </span>
              );
            })}
          </div>
          {rows.map((i) => (
            <div className="limiter-row" key={curves[i].key}>
              <span style={{ marginLeft: left }}>
                {curves[i].label}
                {unsaid(curves[i]) && ", calculated"}
              </span>
              <div style={{ marginLeft: left, marginRight: right }}>
                {segments[i].map((s) => {
                  const name = limiterOf(s.limit)?.label ?? unnamed;
                  return (
                    <span
                      key={s.to}
                      title={`${name}, up to ${quantity(s.to, x.metric.unit)}`}
                      style={{ ...part(s), background: tint(s.limit) }}
                    >
                      {wide(s) > 7 * name.length + 12 && name}
                    </span>
                  );
                })}
              </div>
            </div>
          ))}
          <p className="hint">
            The horizontal axis is that of the chart. Each stretch names what
            limits the best tested setting that still reaches that value
            {study.limiters_basis === "simulation" && ", judged from its run"}
            {study.limiters_basis === "calculation" &&
              ", worked out with a formula"}
            {study.limiters_basis === "simulation" &&
              rows.some((i) => curves[i].calculated) &&
              ", or worked out with a formula where the row says calculated"}
            . A row ends where no tested setting reaches further; that is not a
            place without a limit.
          </p>
        </div>
      )}
      <Best {...{ study, chart, thresholds, curves, looks, slow }} />
      {view.without.length > 0 && (
        <p className="figure-note">
          <strong>Not in this chart:</strong>{" "}
          {view.without.map((c) => c.label).join("; ")}. These settings have
          runs, but the study gives no such value for them.
        </p>
      )}
      {curves
        .filter(
          (c, i) =>
            (c.published || c.calculated) &&
            c.series.definition &&
            // Several curves of one series share its definition.
            curves.findIndex(
              (o) => o.series === c.series && o.calculated === c.calculated,
            ) === i,
        )
        .map((c) => (
          <p className="figure-note" key={c.key}>
            <strong>{c.calculated ? c.series.label : c.label}:</strong>{" "}
            {c.calculated && "Calculated, not simulated. "}
            {c.series.definition}
          </p>
        ))}
      {view.references.map(
        (l) =>
          (l.note || (l.sources?.length ?? 0) > 0) && (
            <p className="figure-note" key={l.label}>
              <strong>{l.label}:</strong> {l.note}{" "}
              {devices && <Refs ids={l.sources} file={devices} />}
            </p>
          ),
      )}
      {slower?.definition && (
        <p className="figure-note">
          <strong>With slower devices:</strong> {slower.definition}
        </p>
      )}
      <p className="figure-note">
        <strong>Boundary:</strong> a line joins the tested settings than which
        no other one on the same curve is better in one measure and at least as
        good in the other; differences below 0.1% do not count. It goes in
        steps, because nothing between two tested settings was simulated.
      </p>
    </>
  );
}

/** The answer of the chart: the best tested setting within each set of limits. */
function Best({
  study,
  chart,
  thresholds,
  curves,
  looks,
  slow,
}: Pick<ChartProps, "study" | "chart" | "thresholds"> & {
  curves: Curve[];
  looks: CurveLook[];
  slow: boolean;
}) {
  const narrow = useNarrow();
  if (!thresholds.length) return null;
  const axes = axesOf(study, chart, slow);
  const [x, y] = axes;
  const among = curves.filter((c) => !c.published).flatMap((c) => c.points);
  const outside = curves.filter((c) => c.published);
  const other = axesOf(study, chart, !slow);
  const cell = (curve: Curve, t: (typeof thresholds)[number]): ReactNode => {
    const { best, missed, open, tested } = bestWithin(
      study,
      curve.points,
      t,
      axes,
      slow,
    );
    const names = open
      .map((l) => study.metrics.find((m) => m.key === l.metric)?.label)
      .join(" and ");
    const gap = open.length > 0 && (
      <small>
        {names}:{" "}
        {curve.published
          ? "not published"
          : curve.calculated
            ? "not calculated"
            : "not recorded"}
        , so not checked
      </small>
    );
    const swap = chart.slow && !curve.published && (
      <small>
        {slow
          ? `as ${curve.calculated ? "calculated" : "simulated"}: `
          : "with slower devices: "}
        {quantityOr(
          bestWithin(study, curve.points, t, other, !slow).best,
          other[1],
          curve.calculated,
        )}
      </small>
    );
    if (!tested) {
      return <strong>No finished run</strong>;
    }
    if (!best) {
      return (
        <>
          <strong>
            No {curve.calculated ? "calculated" : "tested"} setting
          </strong>
          {missed.map(({ limit, closest }) => {
            const info = study.metrics.find((m) => m.key === limit.metric);
            return (
              <small key={limit.metric}>
                {lower(info?.label ?? limit.metric)}{" "}
                {limit.max != null ? "at least" : "at most"}{" "}
                {quantity(closest, info?.unit)}
              </small>
            );
          })}
          {swap}
          {gap}
        </>
      );
    }
    const limit = study.limiters?.find(
      (l) => l.key === (slow ? best.limited_by_slow : best.limited_by),
    );
    const bases = curve.published
      ? []
      : outside.flatMap((o) => {
          const found = bestWithin(study, o.points, t, axes, slow).best;
          return found ? [{ name: lower(o.label), value: y.of(found)! }] : [];
        });
    return (
      <>
        <strong>{quantity(y.of(best), y.metric.unit)}</strong>
        <small>
          {[
            setting(study, chart, best, curve.published ? curve.points : among),
            `${lower(x.metric.label)} ${quantity(x.of(best), x.metric.unit)}`,
          ]
            .filter(Boolean)
            .join("; ")}
        </small>
        {limit && <small>limited by: {lower(limit.label)}</small>}
        {bases.map((b) => (
          <small key={b.name}>{against(y.of(best)!, b.value, b.name)}</small>
        ))}
        {swap}
        {gap}
      </>
    );
  };
  return (
    <TableWrap>
      <table className="glance">
        <thead>
          <tr>
            <th scope="col" style={narrow ? undefined : { width: "24%" }}>
              {y.better > 0 ? "Highest" : "Lowest"} tested{" "}
              {lower(y.metric.label)} if…
            </th>
            {thresholds.map((t) => (
              <th scope="col" key={t.id}>
                {askedOf(t, study)}
                <small>{t.label}</small>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {curves.map((c, i) => (
            <tr key={c.key}>
              <th scope="row">
                <Mark look={looks[i]} />
                {c.label}
                {c.along && <small>with {c.along}</small>}
                {origin(c) && <small>{origin(c)}</small>}
              </th>
              {thresholds.map((t) => (
                <td key={t.id} data-label={askedOf(t, study)}>
                  {cell(c, t)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </TableWrap>
  );
}
const quantityOr = (
  point: Point | undefined,
  axis: { metric: { unit: string }; of: (p: Point) => number | null },
  calculated: boolean,
) =>
  point
    ? quantity(axis.of(point), axis.metric.unit)
    : `no ${calculated ? "calculated" : "tested"} setting`;
/** The value of the variable that tells the curves apart, for the mark in a table. */
export const curveMarks = (
  curves: Curve[],
  looks: CurveLook[],
): ((point: Point) => ReactNode) => {
  return (point) => {
    const i = curves.findIndex((c) => c.points.includes(point));
    return i < 0 ? null : <Mark look={looks[i]} />;
  };
};
