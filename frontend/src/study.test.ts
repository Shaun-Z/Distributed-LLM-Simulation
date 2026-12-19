import { describe, expect, it } from "vitest";
import {
  againstBaseline,
  chartPoints,
  colorSlots,
  judge,
  order,
  predictionGap,
  quantity,
  ratioText,
  withOverrides,
  type Point,
  type Study,
} from "./study";

const point = (extra: Partial<Point>): Point => ({
  series: "pipeline",
  x: { latency_ms: 20 },
  n_runs: 1,
  n_success: 1,
  n_failed: 0,
  stochastic: false,
  metrics: { tpot_s: { n: 1, p50: 0.1 } },
  runs: [],
  ...extra,
});
const limit = {
  id: "interactive",
  label: "Interactive",
  limits: [{ metric: "tpot_s", max: 0.2 }],
};
const study = {
  metrics: [{ key: "tpot_s", label: "TPOT", unit: "s", better: "lower" }],
  series: [
    { key: "pipeline", label: "Pipeline", role: "candidate" },
    { key: "single", label: "Single", role: "baseline" },
  ],
  threshold_statistic: "p95",
  points: [] as Point[],
} as unknown as Study;

describe("threshold verdicts", () => {
  it("uses the single value of a deterministic point", () => {
    expect(judge(point({}), limit, study).state).toBe("meets");
  });
  it("judges a stochastic point by its tail, not by its median", () => {
    const p = point({
      stochastic: true,
      n_runs: 40,
      n_success: 40,
      metrics: { tpot_s: { n: 40, p50: 0.1, p95: 0.3 } },
    });
    expect(judge(p, limit, study)).toEqual({
      state: "misses",
      reason: "TPOT 300 ms is above 200 ms",
    });
  });
  it("does not pass a point whose tail is unavailable", () => {
    const p = point({
      stochastic: true,
      n_runs: 8,
      n_success: 8,
      metrics: { tpot_s: { n: 8, p50: 0.1, p95: null } },
    });
    expect(judge(p, limit, study).state).toBe("unknown");
  });
  it("does not let unfinished runs disappear from a percentile", () => {
    const p = point({
      stochastic: true,
      n_runs: 40,
      n_success: 37,
      n_failed: 3,
      metrics: { tpot_s: { n: 37, p50: 0.1, p95: 0.15 } },
    });
    expect(judge(p, limit, study)).toEqual({
      state: "unknown",
      reason: "3 of 40 runs did not finish",
    });
  });
  it("reports a point where nothing finished as unknown", () => {
    const p = point({ n_success: 0, n_failed: 1, metrics: { tpot_s: null } });
    expect(judge(p, limit, study).reason).toContain("no run finished");
  });
  it("applies the reader's own limit", () => {
    const [own] = withOverrides([limit], { "interactive/tpot_s": 0.05 });
    expect(judge(point({}), own, study).state).toBe("misses");
    expect(limit.limits[0].max).toBe(0.2);
  });
});

describe("points on a chart", () => {
  it("keeps a series that does not depend on the fixed variable", () => {
    const free = point({ series: "single", x: {} });
    const s = {
      ...study,
      points: [point({ x: { latency_ms: 20, devices: 2 } }), free],
    };
    const chart = { where: { devices: 4 } } as never;
    expect(chartPoints(s, chart)).toEqual([free]);
  });
  it("compares with the baseline at the same conditions", () => {
    const base = (latency_ms: number, p50: number) =>
      point({
        series: "single",
        x: { latency_ms },
        metrics: { tpot_s: { n: 1, p50 } },
      });
    const s = { ...study, points: [base(10, 9), base(20, 0.4)] };
    expect(againstBaseline(s, point({}), "tpot_s")?.ratio).toBeCloseTo(4);
    expect(againstBaseline(s, s.points[0], "tpot_s")).toBeNull();
    expect(
      againstBaseline({ ...s, points: [base(10, 9)] }, point({}), "tpot_s"),
    ).toBeNull();
  });
  it("reports the worst match between prediction and simulation", () => {
    const s = {
      ...study,
      predictions: [
        {
          series: "pipeline",
          metric: "tpot_s",
          x: { latency_ms: 20 },
          value: 0.11,
        },
        {
          series: "pipeline",
          metric: "tpot_s",
          x: { latency_ms: 99 },
          value: 9,
        },
      ],
    } as Study;
    const found = predictionGap(s, [point({})], "tpot_s")!;
    expect(found.compared).toBe(1);
    expect(found.gap).toBeCloseTo(0.1);
    expect(predictionGap(s, [], "tpot_s")).toBeNull();
  });
  it("sorts numbers but keeps the author's order for names", () => {
    expect(order([100, 20, 100, 3])).toEqual([3, 20, 100]);
    expect(order(["LAN", "city", "ocean", "city"])).toEqual([
      "LAN",
      "city",
      "ocean",
    ]);
  });
  it("gives one color to a series across studies", () => {
    const other = { ...study, series: [...study.series].reverse() } as Study;
    expect(colorSlots([study, other])).toEqual({ pipeline: 0, single: 1 });
  });
});

describe("number wording", () => {
  it("never turns a missing value into zero", () => {
    expect(quantity(null, "s")).toBe("N/A");
    expect(quantity(0, "s")).toBe("0 s");
  });
  it("switches units at the rounded value", () => {
    expect(quantity(0.9999, "s")).toBe("1 s");
    expect(quantity(0.0021, "s")).toBe("2.1 ms");
    expect(quantity(100, "ms")).toBe("100 ms");
  });
  it("says which way a ratio points", () => {
    expect(ratioText(4, "s")).toBe("4× faster");
    expect(ratioText(0.5, "s")).toBe("2× slower");
    expect(ratioText(1, "s")).toBe("same");
  });
});
