import { describe, expect, it } from "vitest";
import {
  axesOf,
  bestWithin,
  curvesOf,
  frontier,
  predictedBoundary,
  setting,
  stairs,
  stretches,
} from "./frontier";
import type { ChartInfo, Point, Study } from "./study";
import { curveLooks } from "./Tradeoff";

const chart = {
  id: "c",
  title: "T",
  kind: "tradeoff",
  x: "speed",
  metric: "total",
  curves: "delay",
  slow: { x: "speed_slow", metric: "total_slow" },
  where: {},
  x_scale: "log",
  y_scale: "log",
} as ChartInfo;
const at = (
  delay: number | undefined,
  requests: number,
  speed: number,
  total: number,
  more: Partial<Point> = {},
): Point => ({
  series: "split",
  x: {
    ...(delay === undefined ? {} : { delay }),
    concurrent_requests: requests,
  },
  n_runs: 1,
  n_success: 1,
  n_failed: 0,
  stochastic: false,
  metrics: {
    speed: { n: 1, p50: speed },
    total: { n: 1, p50: total },
    speed_slow: { n: 1, p50: speed / 2 },
    total_slow: { n: 1, p50: total / 2 },
  } as unknown as Point["metrics"],
  runs: [{ status: "SUCCESS" }],
  slow_runs: [{ status: "SUCCESS" }],
  ...more,
});
const study = (points: Point[], more: Partial<Study> = {}) =>
  ({
    variables: [
      { key: "delay", label: "Delay", unit: "ms" },
      { key: "concurrent_requests", label: "Requests", unit: "" },
      { key: "upload", label: "Upload", unit: "Mbit/s" },
    ],
    metrics: ["speed", "total", "speed_slow", "total_slow", "ttft_s"].map(
      (key) => ({ key, label: key, unit: "token/s", better: "higher" }),
    ),
    series: [
      { key: "split", label: "Split", role: "candidate" },
      { key: "center", label: "Center", role: "reference" },
    ],
    predictions: [],
    points,
    ...more,
  }) as unknown as Study;

describe("the boundary between two metrics", () => {
  const points = [
    at(30, 1, 5, 5),
    at(30, 4, 4, 16),
    at(30, 8, 2, 16),
    at(30, 16, 2, 30),
    at(30, 32, 1, 30.001),
  ];
  const axes = axesOf(study(points), chart, false);
  it("keeps the settings that nothing tested beats, worst reach first", () => {
    // 2/16 loses to 4/16, and 0.003% more total speed is no gain for half the speed.
    expect(frontier(points, axes)).toEqual([points[3], points[1], points[0]]);
  });
  it("turns with the direction that is better", () => {
    const cheap = {
      ...study(points),
      metrics: study(points).metrics.map((m) =>
        m.key === "total" ? { ...m, better: "lower" as const } : m,
      ),
    };
    expect(frontier(points, axesOf(cheap, chart, false))).toEqual([points[0]]);
  });
  it("leaves out what has no finished run, but keeps published figures", () => {
    const failed = at(30, 64, 9, 99, {
      n_success: 0,
      runs: [{ status: "FAILED" }],
    });
    const published = at(undefined, 8, 9, 98, {
      n_runs: 0,
      n_success: 0,
      runs: [],
      slow_runs: null,
      basis: "published",
    });
    expect(frontier([failed, published, ...points], axes)).toEqual([published]);
    const slow = axesOf(study(points), chart, true);
    expect(slow.map((a) => a.of(published))).toEqual([9, 98]);
    expect(slow.map((a) => a.of(points[0]))).toEqual([2.5, 2.5]);
  });
  it("runs in steps that promise no more than was tested", () => {
    expect(
      stairs([
        [1, 30],
        [4, 16],
        [5, 5],
      ]),
    ).toEqual([
      [1, 30],
      [1, 16],
      [4, 16],
      [4, 5],
      [5, 5],
    ]);
  });
  it("joins neighbors with the same limit and ends with the last setting", () => {
    const limited = [
      at(30, 16, 2, 30, { limited_by: "computing" }),
      at(30, 8, 3, 20, { limited_by: "delay" }),
      at(30, 4, 4, 16, { limited_by: "delay" }),
    ];
    expect(stretches(limited, axes[0], false)).toEqual([
      { from: null, to: 2, limit: "computing" },
      { from: 2, to: 4, limit: "delay" },
    ]);
  });
  it("draws one curve for each value, and published figures last", () => {
    const center = at(undefined, 8, 9, 98, {
      series: "center",
      basis: "published",
    });
    const curves = curvesOf(study([]), chart, [
      center,
      at(100, 1, 1, 1),
      at(0.2, 1, 6, 6),
    ]);
    expect(curves.map((c) => [c.label, c.published])).toEqual([
      ["0.2 ms", false],
      ["100 ms", false],
      ["Center", true],
    ]);
  });
  it("finds the best setting within the limits, and says what was not checked", () => {
    const limits = (...all: object[]) =>
      ({ id: "t", label: "T", limits: all }) as never;
    const s = study(points);
    const within = (slow: boolean, ...all: object[]) =>
      bestWithin(s, points, limits(...all), axesOf(s, chart, slow), slow);
    expect(within(false, { metric: "speed", min: 3 }).best).toBe(points[1]);
    expect(within(true, { metric: "speed", min: 2 }).best).toBe(points[1]);
    const beyond = within(false, { metric: "speed", min: 9 });
    expect(beyond.best).toBeUndefined();
    expect(beyond.missed.map((m) => m.closest)).toEqual([
      Math.max(...points.map((p) => p.metrics.speed!.p50!)),
    ]);
    expect(within(false, { metric: "speed", min: 3 }).missed).toEqual([]);
    const open = within(false, { metric: "ttft_s", max: 9 });
    expect(open.open).toHaveLength(1);
    expect(open.best).toBe(points[3]);
  });
  it("names a setting by its load and by what else differs", () => {
    const one = at(30, 48, 1, 1, {
      x: { delay: 30, concurrent_requests: 48, batch_size: 4, upload: 100 },
    });
    const other = { ...one, x: { ...one.x, upload: 20 } };
    expect(setting(study([]), chart, one, [one, other])).toBe(
      "12 batches of 4 requests, Upload 100 Mbit/s",
    );
    expect(setting(study([]), chart, at(30, 1, 1, 1), [])).toBe(
      "1 request at once",
    );
  });
  it("keeps what was calculated apart from what was simulated", () => {
    const formula = { basis: "calculated" as const, runs: [], n_runs: 0 };
    const all = [
      at(30, 1, 1, 1),
      at(30, 4, 2, 2, formula),
      at(100, 1, 1, 1, formula),
    ];
    const curves = curvesOf(study(all), chart, all);
    expect(curves.map((c) => [c.label, c.calculated])).toEqual([
      ["30 ms", false],
      ["30 ms", true],
      ["100 ms", true],
    ]);
    expect(new Set(curves.map((c) => c.key)).size).toBe(3);
    expect(axes[0].of(all[1])).toBe(2);
    const looks = curveLooks(curves, "dark", {}, true);
    expect(looks[1].color).toBe(looks[0].color);
    expect(looks[2].color).not.toBe(looks[0].color);
    expect(looks.map((l) => !!l.hollow)).toEqual([false, true, true]);
  });
  it("gives one color to a value, also for several series", () => {
    const s = {
      ...study([]),
      series: [
        { key: "calc", label: "8 desktops, calculated", role: "candidate" },
        { key: "real", label: "8 desktops, Runs", role: "candidate" },
        { key: "split", label: "8 desktops, parts added", role: "candidate" },
      ],
    } as Study;
    const all = [
      at(0.2, 1, 1, 1, { series: "split" }),
      at(30, 1, 1, 1, { series: "split" }),
      at(30, 1, 1, 1, { series: "real" }),
      at(30, 1, 1, 1, { series: "calc", basis: "calculated", runs: [] }),
    ];
    const curves = curvesOf(s, chart, all);
    expect(curves.map((c) => c.label)).toEqual([
      "0.2 ms, parts added",
      "30 ms, runs",
      "30 ms, parts added",
      "30 ms, calculated",
    ]);
    const looks = curveLooks(curves, "light", {}, true);
    expect(looks.map((l) => l.stroke)).toEqual([
      "dashed",
      "solid",
      "dashed",
      "dotted",
    ]);
    expect(new Set(looks.slice(1).map((l) => l.color)).size).toBe(1);
    expect(looks[0].color).not.toBe(looks[1].color);
    // Series that never share a value need no name beside it.
    expect(curvesOf(s, chart, [all[0], all[2]]).map((c) => c.label)).toEqual([
      "0.2 ms",
      "30 ms",
    ]);
  });
  it("says with the curve what differs between the curves only", () => {
    const of = (delay: number, requests: number, upload: number) =>
      at(delay, requests, 1, 1, {
        x: { delay, concurrent_requests: requests, batch_size: 1, upload },
      });
    const all = [of(0.2, 1, 1000), of(0.2, 4, 1000), of(30, 1, 100)];
    const along = (points: Point[]) =>
      curvesOf(study([]), chart, points).map((c) => c.along);
    expect(along(all)).toEqual(["upload 1,000 Mbit/s", "upload 100 Mbit/s"]);
    expect(setting(study([]), chart, all[0], all)).toBe("1 request at once");
    // Along one of the curves it differs as well, so it belongs to each setting.
    expect(along([...all, of(30, 4, 20)])).toEqual(["", ""]);
  });
  it("pairs the predictions of one setting", () => {
    const predict = (metric: string, requests: number, value: number) => ({
      series: "split",
      metric,
      x: { concurrent_requests: requests, delay: 30 },
      value,
    });
    const s = study(points, {
      predictions: [
        predict("speed", 1, 5),
        predict("total", 1, 5),
        predict("speed", 4, 4),
        predict("total", 4, 17),
        predict("total", 9, 99),
      ],
    });
    const [curve] = curvesOf(s, chart, points);
    expect(
      predictedBoundary(s, chart, curve, false).map((p) => [p.x, p.y]),
    ).toEqual([
      [4, 17],
      [5, 5],
    ]);
  });
});
