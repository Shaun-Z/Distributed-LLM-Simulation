import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts/core";
import { BarChart, CustomChart, LineChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  TitleComponent,
} from "echarts/components";
import { LabelLayout } from "echarts/features";
import { CanvasRenderer } from "echarts/renderers";
echarts.use([
  BarChart,
  CustomChart,
  LineChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  TitleComponent,
  LabelLayout,
  CanvasRenderer,
]);
import type { EChartsOption } from "echarts";
import type { Series, Specs, TimelineRow } from "./types";
import { bytes, colors, duration, fact, memory } from "./format";
import { networkNames } from "./topology";
import { Empty } from "./ui";
import { palettes, useTheme, type Theme } from "./theme";

export function Chart({
  option,
  height = 320,
  label = "Interactive experiment chart",
  onClick,
}: {
  option: EChartsOption;
  height?: number;
  label?: string;
  onClick?: (value: unknown) => void;
}) {
  const { theme } = useTheme();
  const previousTheme = useRef(theme);
  const element = useRef<HTMLDivElement>(null);
  const instance = useRef<echarts.ECharts | null>(null);
  const callback = useRef(onClick);
  callback.current = onClick;
  useEffect(() => {
    if (!element.current) return;
    const chart = echarts.init(element.current, null, { renderer: "canvas" });
    instance.current = chart;
    chart.on("click", (p) => callback.current?.(p.data));
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(element.current);
    return () => {
      resize.disconnect();
      chart.dispose();
      instance.current = null;
    };
  }, []);
  useEffect(() => {
    const chart = instance.current;
    if (!chart) return;
    const changingTheme = previousTheme.current !== theme;
    const old = changingTheme ? chart.getOption() : null;
    chart.setOption(option, true);
    if (old) {
      const zoom = (
        old.dataZoom as { start?: number; end?: number }[] | undefined
      )?.map(({ start, end }) => ({ start, end }));
      const legend = (
        old.legend as { selected?: Record<string, boolean> }[] | undefined
      )?.map(({ selected }) => ({ selected }));
      chart.setOption({
        ...(zoom ? { dataZoom: zoom } : {}),
        ...(legend ? { legend } : {}),
      });
    }
    previousTheme.current = theme;
  }, [option, theme]);
  return (
    <div
      role="img"
      aria-label={label}
      ref={element}
      style={{ height, width: "100%" }}
    />
  );
}
function chartBase(theme: Theme): EChartsOption {
  const palette = palettes[theme];
  return {
    backgroundColor: "transparent",
    color:
      theme === "dark"
        ? colors
        : [
            palette.accent,
            palette.transfer,
            palette.startup,
            "#b24163",
            "#2866bb",
            "#56812d",
          ],
    textStyle: {
      color: palette.text,
      fontFamily: "DM Sans, system-ui, sans-serif",
      fontSize: 11,
    },
    grid: { left: 65, right: 28, top: 38, bottom: 85 },
    tooltip: {
      trigger: "axis",
      backgroundColor: palette.tooltip,
      borderColor: palette.border,
      textStyle: { color: palette.text },
    },
    legend: { type: "scroll", textStyle: { color: palette.text }, top: 0 },
    xAxis: {
      type: "value",
      name: "Simulation time",
      nameLocation: "middle",
      nameGap: 38,
      axisLine: { lineStyle: { color: palette.border } },
      splitLine: { lineStyle: { color: palette.grid } },
      axisLabel: { color: palette.text, formatter: (v: number) => duration(v) },
      nameTextStyle: { color: palette.text },
    },
    yAxis: {
      type: "value",
      splitLine: { lineStyle: { color: palette.grid } },
      axisLabel: { color: palette.text },
    },
    dataZoom: [
      { type: "inside" },
      {
        type: "slider",
        height: 16,
        bottom: 8,
        borderColor: palette.border,
        fillerColor: "#32d5c71c",
        handleStyle: { color: palette.accent },
      },
    ],
  };
}
/** One strip per resource, each on its own scale: links are far slower than memory. */
export function ResourceStrips({
  series,
  kind,
  hardware,
}: {
  series: Series;
  kind: "memory" | "service";
  hardware?: Specs["hardware"];
}) {
  const { theme } = useTheme();
  const { option, height, unused, more, count } = useMemo(() => {
    const palette = palettes[theme];
    const network = hardware ? networkNames(hardware) : new Map();
    const all = series.series.filter((s) => s.kind === kind);
    const active = all.filter((s) => s.points.some((p) => p[1] > 0));
    // Links between hosts first, then what they share, then the rest.
    const rank = (id: string) =>
      !network.has(id) ? 2 : id.startsWith("channel:") ? 0 : 1;
    const strips = active
      .map((s, i) => ({ s, i }))
      .sort((a, b) => rank(a.s.id) - rank(b.s.id) || a.i - b.i)
      .slice(0, mostStrips)
      .map(({ s }) => {
        const limit =
          kind === "memory"
            ? s.capacity == null
              ? []
              : s.points.map((p) => [p[0], Number(s.capacity)])
            : (series.series.find((c) => c.kind === "capacity" && c.id === s.id)
                ?.points ?? []);
        const values = limit.length ? limit : s.points;
        const name = network.get(s.id) ?? s.id;
        return {
          points: s.points,
          limit,
          name,
          top: values.reduce((most, p) => Math.max(most, Number(p[1])), 0),
          show: (v: number) =>
            kind === "memory"
              ? memory(v)
              : network.has(s.id)
                ? fact(v * 8, "bit/s")
                : fact(v, "byte/s"),
        };
      });
    const row = 58;
    const end = Math.max(
      0,
      ...series.series.map((s) => s.points.at(-1)?.[0] ?? 0),
    );
    const base = chartBase(theme);
    const option: EChartsOption = {
      ...base,
      animation: false,
      legend: { show: false },
      title: strips.map((s, i) => ({
        text: s.name,
        subtext: `${s.limit.length ? "of" : "peak"} ${s.show(s.top)}`,
        left: 16,
        top: 6 + i * row,
        itemGap: 3,
        textStyle: {
          color: palette.text,
          fontSize: 12,
          fontWeight: 500,
          width: 125,
          overflow: "truncate",
        },
        subtextStyle: { color: palette.text, fontSize: 11 },
      })),
      grid: strips.map((_, i) => ({
        left: 150,
        right: 25,
        top: 10 + i * row,
        height: row - 20,
        outerBoundsMode: "none" as const,
      })),
      xAxis: strips.map((_, i) => ({
        ...(base.xAxis as object),
        gridIndex: i,
        min: 0,
        max: end || undefined,
        ...(i < strips.length - 1
          ? { name: "", axisLabel: { show: false }, axisTick: { show: false } }
          : {
              axisLabel: {
                ...(base.xAxis as { axisLabel: object }).axisLabel,
                showMaxLabel: false,
              },
            }),
      })) as EChartsOption["xAxis"],
      yAxis: strips.map((s, i) => ({
        type: "value",
        gridIndex: i,
        min: 0,
        max: s.top || 1,
        show: false,
      })),
      tooltip: {
        ...(base.tooltip as object),
        formatter: (raw: unknown) => {
          const [p] = raw as { axisValue: number; axisIndex: number }[];
          const strip = strips[p.axisIndex];
          const at = (points: (string | number)[][]) =>
            points.filter((q) => Number(q[0]) <= p.axisValue).at(-1)?.[1];
          const [value, limit] = [at(strip.points), at(strip.limit)];
          return (
            `${echarts.format.encodeHTML(strip.name)}<br/>` +
            `${duration(p.axisValue)}: ` +
            (value == null ? "not recorded" : strip.show(Number(value))) +
            (limit == null ? "" : ` of ${strip.show(Number(limit))}`)
          );
        },
      },
      dataZoom: (base.dataZoom as object[]).map((z) => ({
        ...z,
        xAxisIndex: strips.map((_, i) => i),
      })),
      series: strips.flatMap((s, i) => [
        {
          type: "line" as const,
          xAxisIndex: i,
          yAxisIndex: i,
          step: "end" as const,
          showSymbol: false,
          data: s.points,
          itemStyle: { color: palette.accent },
          lineStyle: { width: 1.2, color: palette.accent },
          areaStyle: { color: palette.accent, opacity: 0.35 },
        },
        {
          type: "line" as const,
          xAxisIndex: i,
          yAxisIndex: i,
          step: "end" as const,
          showSymbol: false,
          data: s.limit,
          itemStyle: { color: palette.text },
          lineStyle: { type: "dashed" as const, width: 1, color: palette.text },
        },
      ]),
    };
    return {
      option,
      height: strips.length * row + 85,
      count: strips.length,
      more: active.length - strips.length,
      unused: all
        .filter((s) => !active.includes(s))
        .map((s) => network.get(s.id) ?? s.id),
    };
  }, [series, kind, hardware, theme]);
  if (!count)
    return (
      <Empty title={unused.length ? "Nothing was used" : "Curve unavailable"}>
        {series.reason ??
          (unused.length
            ? "No recorded value is above zero."
            : "Choose a resource with recorded events.")}
      </Empty>
    );
  return (
    <>
      <Chart option={option} height={height} />
      {more > 0 && (
        <p className="strip-note">
          The first {mostStrips} of {mostStrips + more} used resources. Select
          one above to see another.
        </p>
      )}
      {unused.length > 0 && (
        <details className="strip-note">
          <summary>{unused.length} never used in this run</summary>
          {unused.join(", ")}
        </details>
      )}
    </>
  );
}
const mostStrips = 24;
export function ResourceChart({
  series,
  kind,
  resource,
  titlePrefix = "",
}: {
  series: Series;
  kind: "memory" | "service";
  resource?: string;
  titlePrefix?: string;
}) {
  const { theme } = useTheme();
  const base = chartBase(theme);
  const [showCapacity, setShowCapacity] = useState(false);
  let items = series.series.filter(
    (s) => s.kind === kind && (!resource || s.id === resource),
  );
  if (kind === "service" && !resource) {
    const active = items.filter((s) => s.points.some((p) => p[1] > 0));
    if (active.length) items = active;
  }
  if (!items.length)
    return (
      <Empty title="Curve unavailable">
        {series.reason ?? "Choose a resource with recorded events."}
      </Empty>
    );
  const lines: any[] = items.map((s) => ({
    name: titlePrefix + s.id,
    type: "line",
    step: "end",
    showSymbol: false,
    data: s.points,
    lineStyle: { width: 2 },
    areaStyle: kind === "memory" ? { opacity: 0.06 } : undefined,
  }));
  if (kind === "memory" && showCapacity)
    items.forEach((s) => {
      if (s.capacity != null)
        lines.push({
          name: s.id + " capacity",
          type: "line",
          showSymbol: false,
          data: [
            [0, Number(s.capacity)],
            [s.points.at(-1)?.[0] ?? 0, Number(s.capacity)],
          ],
          lineStyle: { type: "dashed", width: 1, opacity: 0.5 },
        });
    });
  else if (kind === "service")
    series.series
      .filter((s) => s.kind === "capacity" && items.some((i) => i.id === s.id))
      .forEach((s) =>
        lines.push({
          name: s.id + " capacity",
          type: "line",
          step: "end",
          showSymbol: false,
          data: s.points,
          lineStyle: { type: "dashed", width: 1, opacity: 0.6 },
        }),
      );
  const option: EChartsOption = {
    ...base,
    yAxis: {
      ...(base.yAxis as object),
      axisLabel: {
        color: palettes[theme].text,
        formatter: (v: number) => bytes(v) + (kind === "service" ? "/s" : ""),
      },
    },
    series: lines,
  };
  return (
    <>
      {kind === "memory" && (
        <div className="curve-controls">
          <label className="checkbox">
            <input
              type="checkbox"
              checked={showCapacity}
              onChange={(e) => setShowCapacity(e.target.checked)}
            />
            Show capacity bounds
          </label>
          <span>
            {items
              .map((s) => `${s.id}: ${memory(s.capacity)} capacity`)
              .join(" · ")}
          </span>
        </div>
      )}
      <Chart option={option} />
    </>
  );
}
export function OverlayChart({
  entries,
  pool,
}: {
  entries: { name: string; data: Series }[];
  pool: string;
}) {
  const { theme } = useTheme();
  const base = chartBase(theme);
  const lines = entries.flatMap((e) =>
    e.data.series
      .filter((s) => s.kind === "memory" && s.id === pool)
      .map((s) => ({
        name: e.name,
        type: "line" as const,
        step: "end" as const,
        showSymbol: false,
        data: s.points,
        lineStyle: { width: 2 },
      })),
  );
  return lines.length ? (
    <Chart
      option={{
        ...base,
        yAxis: {
          ...(base.yAxis as object),
          axisLabel: {
            color: palettes[theme].text,
            formatter: (v: number) => bytes(v),
          },
        },
        series: lines,
      }}
    />
  ) : (
    <Empty title="No compatible memory curves" />
  );
}
export function TimelineChart({
  rows,
  specs,
  critical,
  selected,
  onSelect,
  cursor,
  from,
  to,
}: {
  rows: TimelineRow[];
  specs: Specs;
  critical: string[];
  selected: string;
  onSelect: (id: string) => void;
  cursor?: number;
  /** The chosen time, which the axis covers. Without it, it begins at zero. */
  from?: number;
  to?: number;
}) {
  const { theme } = useTheme();
  const option = useMemo(() => {
    const palette = palettes[theme];
    const base = chartBase(theme);
    const assignments = Object.fromEntries(specs.placement.op_compute);
    const acts = Object.fromEntries(
      (specs.execution?.activities ?? []).map((a) => [a.id, a]),
    );
    const replicas = Object.fromEntries(
      (specs.execution?.replicas ?? []).map((r) => [r.id, r]),
    );
    const lanes: string[] = [];
    const ends: Record<string, number[]> = {};
    const data: any[] = [];
    const marked = new Set(critical);
    // In the order of their start: a device gets a second row only where two steps overlap.
    const started = rows
      .filter((row) => row.start_s != null)
      .sort((p, q) => p.start_s! - q.start_s!);
    for (const row of started as (TimelineRow & { start_s: number })[]) {
      const a = acts[row.activity_id];
      const source = replicas[a?.input_replica_ids[0]];
      const target = replicas[a?.output_replica_ids[0]];
      const baseLane =
        row.kind === "transfer"
          ? `${source?.pool_id ?? "source"} → ${target?.pool_id ?? "target"}`
          : (assignments[row.op_id ?? ""] ?? "control");
      ends[baseLane] ??= [];
      let sub = ends[baseLane].findIndex((end) => end <= row.start_s!);
      if (sub < 0) sub = ends[baseLane].length;
      ends[baseLane][sub] = row.finish_s ?? Infinity;
      const lane = baseLane + (sub ? " · " + (sub + 1) : "");
      if (!lanes.includes(lane)) lanes.push(lane);
      const finish = row.finish_s ?? row.start_s;
      const setupEnd = Math.min(finish, row.start_s + row.setup_s);
      const color =
        row.activity_id === selected
          ? palette.graphLabel
          : row.kind === "transfer"
            ? palette.transfer
            : palette.accent;
      if (setupEnd > row.start_s)
        data.push({
          value: [
            lanes.indexOf(lane),
            row.start_s,
            setupEnd,
            row.activity_id,
            "Fixed delay",
            0,
            1,
          ],
          // A paler tone of the same kind: the fixed delay belongs to its activity.
          itemStyle: { color, opacity: 0.4 },
        });
      data.push({
        value: [
          lanes.indexOf(lane),
          setupEnd,
          finish,
          row.activity_id,
          row.op_id ?? row.tensor_id ?? row.activity_id,
          marked.has(row.activity_id) ? 1 : 0,
        ],
        itemStyle: {
          color,
          opacity:
            selected &&
            !row.activity_id.includes(selected) &&
            !row.op_id?.includes(selected)
              ? 0.55
              : 0.9,
        },
      });
    }
    const opt: EChartsOption = {
      ...base,
      // Bars appearing from left to right look like a run that is not over.
      animation: false,
      legend: { show: false },
      grid: { left: 155, right: 25, top: 15, bottom: 85 },
      tooltip: {
        trigger: "item",
        backgroundColor: palette.tooltip,
        borderColor: palette.border,
        textStyle: { color: palette.text },
        formatter: (p: any) =>
          `${echarts.format.encodeHTML(String(p.value[4]))}<br/>${duration(p.value[1])} → ${duration(p.value[2])}<br/>${echarts.format.encodeHTML(String(p.value[3]))}`,
      },
      // By default a bar that reaches beyond the shown time would be left out altogether.
      dataZoom: (base.dataZoom as object[]).map((zoom) => ({
        ...zoom,
        filterMode: "weakFilter",
      })) as EChartsOption["dataZoom"],
      xAxis: {
        ...(base.xAxis as object),
        // An end before the start is a time still being typed.
        ...(from !== undefined && to !== undefined && to <= from
          ? {}
          : { min: from, max: to }),
        axisLabel: {
          ...(base.xAxis as { axisLabel: object }).axisLabel,
          // The limits are no round numbers and would run into the next label.
          showMinLabel: from === undefined,
          showMaxLabel: to === undefined,
        },
      },
      yAxis: {
        type: "category",
        data: lanes,
        inverse: true,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: palette.text, width: 140, overflow: "truncate" },
        splitLine: { show: true, lineStyle: { color: palette.grid } },
      },
      series: [
        {
          type: "custom",
          // Drawn in slices, a long run would look for seconds as if it ended early.
          progressive: 0,
          renderItem: (params: any, api: any) => {
            const start = api.coord([api.value(1), api.value(0)]),
              end = api.coord([api.value(2), api.value(0)]);
            const height = Math.min(26, api.size([0, 1])[1] * 0.6);
            const startup = api.value(6) === 1;
            const clip = {
              x: params.coordSys.x,
              y: params.coordSys.y,
              width: params.coordSys.width,
              height: params.coordSys.height,
            };
            const shape = echarts.graphic.clipRectByRect(
              {
                x: start[0],
                y: start[1] - height / 2,
                // Widening thousands of microsecond delays would hide the work itself.
                width: Math.max(startup ? 0 : 2, end[0] - start[0]),
                height,
              },
              clip,
            );
            if (!shape || shape.width <= 0) return undefined;
            const bar = {
              type: "rect" as const,
              shape: { ...shape, r: shape.width > 8 ? 3 : 0 },
              style: api.style(),
            };
            if (!api.value(5)) return bar;
            return {
              type: "group" as const,
              children: [
                bar,
                {
                  type: "rect" as const,
                  shape: {
                    x: shape.x,
                    y: shape.y + shape.height + 2,
                    width: shape.width,
                    height: 3,
                  },
                  style: { fill: palette.selected },
                },
              ],
            };
          },
          encode: { x: [1, 2], y: 0 },
          data,
          markLine:
            cursor === undefined
              ? undefined
              : {
                  silent: true,
                  symbol: "none",
                  label: { show: false },
                  lineStyle: { color: palette.selected, width: 1 },
                  data: [{ xAxis: cursor }],
                },
        },
      ],
    };
    return { opt, lanes };
  }, [rows, specs, critical, selected, cursor, theme, from, to]);
  return rows.length ? (
    <>
      {option.lanes.some((lane) => / · \d+$/.test(lane)) && (
        <p className="hint">
          A device or link has a second row (“· 2”) and more only where its
          steps overlap in time, for example transfers that share one link.
        </p>
      )}
      <Chart
        option={option.opt}
        height={Math.min(900, Math.max(310, option.lanes.length * 46 + 110))}
        onClick={(value) => {
          const row = value as { value: unknown[] };
          if (row?.value) onSelect(String(row.value[3]));
        }}
      />
    </>
  ) : (
    <Empty title="No activities in this view">
      Adjust the filters or select another time range.
    </Empty>
  );
}
