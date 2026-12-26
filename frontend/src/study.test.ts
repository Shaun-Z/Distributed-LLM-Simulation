import { describe, expect, it } from "vitest";
import {
  againstBaselines,
  chartPoints,
  coordinate,
  crossing,
  delayParts,
  hidden,
  layout,
  causeIn,
  overtaking,
  reach,
  studyTarget,
  loadBehind,
  judge,
  liftOver,
  barsOf,
  linesOf,
  markOf,
  order,
  partColor,
  predictionGap,
  quantity,
  ranked,
  limitSentence,
  logTicks,
  rangeText,
  readingWithoutLimits,
  searchText,
  answerParts,
  sentences,
  seriesLooks,
  shareOfRuns,
  stacked,
  ratioText,
  standing,
  standingText,
  swapped,
  shareInterval,
  withOverrides,
  wordedAs,
  withMark,
  type ChartInfo,
  type Point,
  type Question,
  type Study,
  phrase,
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

const chart = {
  id: "time",
  title: "Time",
  kind: "line",
  x: "latency_ms",
  where: {},
  x_scale: "linear",
  y_scale: "linear",
} as ChartInfo;

describe("what lies between tested points", () => {
  const delay = { key: "latency_ms", label: "Delay", unit: "ms" };
  const line = (values: [number, number][], extra: Partial<Point> = {}) =>
    values.map(([latency_ms, p50]) =>
      point({
        x: { latency_ms },
        metrics: { tpot_s: { n: 1, p50 } },
        ...extra,
      }),
    );
  it("estimates a boundary between neighbours, and says so", () => {
    expect(
      reach(study, line([[0, 0.05], [100, 0.15], [200, 0.25]]), delay, limit), // prettier-ignore
    ).toEqual({
      headline: "Up to about 150 ms",
      detail:
        "interpolated between the tested 100 ms and 200 ms; limited by TPOT",
    });
    expect(
      reach(study, line([[10, 0.3], [20, 0.25], [30, 0.15]]), delay, limit) // prettier-ignore
      ?.headline,
    ).toBe("From about 25 ms");
  });
  it("does not estimate across points that are too far apart", () => {
    expect(crossing([1, 0.1], [1000, 0.3], 0.2)).toBeNull();
    expect(
      reach(study, line([[1, 0.1], [1000, 0.3]]), delay, limit), // prettier-ignore
    ).toEqual({
      headline: "Up to a point between 1 ms and 1,000 ms",
      detail: "nothing was tested in between; limited by TPOT",
    });
    // Nor between two numbers of requests.
    const count = { ...delay, unit: "" };
    expect(
      reach(study, line([[100, 0.15], [200, 0.25]]), count, limit)?.headline, // prettier-ignore
    ).toBe("Up to 100, not at 200");
  });
  it("gives a range where two ways to interpolate differ, so that rows compare", () => {
    // The faster of two set-ups must not seem to reach less far than the slower one.
    const one = { ...limit, limits: [{ metric: "tpot_s", max: 1 }] };
    const read = (low: number, high: number) =>
      reach(study, line([[30, low], [100, high]]), delay, one)?.headline; // prettier-ignore
    expect(read(0.941, 1.221)).toBe("Up to about 40 to 45 ms");
    expect(read(0.98, 1.33)).toBe("Up to about 34 ms");
    const why = (low: number, high: number) =>
      reach(study, line([[30, low], [100, high]]), delay, one)?.detail; // prettier-ignore
    expect(why(0.941, 1.221)).toContain("(a range, because");
    expect(why(0.98, 1.33)).not.toContain("range");
    const tokens = { ...delay, unit: "token" };
    expect(
      reach(study, line([[30, 0.941], [100, 1.221]]), tokens, one)?.headline, // prettier-ignore
    ).toBe("Up to about 40 to 45 tokens");
  });
  it("compares the tail of random runs apart from their median", () => {
    const own = point({
      stochastic: true,
      n_runs: 300,
      metrics: { tpot_s: { n: 300, p50: 0.16, p95: 26 } },
    });
    const single = point({
      series: "single",
      metrics: { tpot_s: { n: 1, p50: 0.4 } },
    });
    const ratio = (by?: "p50" | "p95", p = own) =>
      againstBaselines(study, p, "tpot_s", [p, single], by)[0]?.ratio;
    expect(ratio()).toBeCloseTo(2.5);
    expect(ratio("p95")).toBeCloseTo(0.4 / 26);
    // Too few runs for a tail: nothing to compare, and no median in its place.
    const few = { ...own, metrics: { tpot_s: { n: 5, p50: 0.16 } } };
    expect(ratio("p95", few)).toBeUndefined();
  });
  it("names the ends when every or no point meets the limits", () => {
    expect(
      reach(
        study,
        line([
          [1, 0.1],
          [9, 0.1],
        ]),
        delay,
        limit,
      ),
    ).toEqual({
      // prettier-ignore
      headline: "At every tested point",
      detail: "tested from 1 ms to 9 ms",
    });
    expect(
      reach(study, line([[1, 0.3], [9, 0.3]]), delay, limit)?.headline, // prettier-ignore
    ).toBe("At no tested point");
  });
  it("gives up when the limits hold in no single range, or there is no axis", () => {
    expect(
      reach(study, line([[1, 0.1], [5, 0.3], [9, 0.1]]), delay, limit), // prettier-ignore
    ).toBeNull();
    expect(reach(study, line([[1, 0.1]]), delay, limit)).toBeNull();
    expect(
      reach(
        study,
        [...line([[1, 0.1]]), point({ x: { latency_ms: "far" } })],
        delay,
        limit,
      ),
    ).toBeNull();
  });
  it("keeps a point that cannot be judged apart from a miss", () => {
    const [near, far] = line([[1, 0.1], [9, 0.1]]); // prettier-ignore
    const found = reach(
      study,
      [near, { ...far, n_success: 0, n_failed: 1, metrics: {} }],
      delay,
      limit,
    );
    expect(found).toEqual({
      headline: "Up to 1 ms, cannot tell at 9 ms",
      detail: "undecided at 9 ms because of unfinished runs",
    });
  });
  it("does not turn a doubt into a miss", () => {
    const random = (latency_ms: number, good: number) =>
      point({
        x: { latency_ms },
        stochastic: true,
        n_runs: 300,
        n_success: 300,
        runs: Array.from({ length: 300 }, (_, i) => ({
          status: "SUCCESS",
          tpot_s: i < good ? 0.1 : 0.3,
        })),
      });
    expect(
      reach(study, [random(30, 200), random(600, 291)], delay, limit),
    ).toEqual({
      // prettier-ignore
      headline: "At no tested point for certain",
      detail: "too few runs to be sure at 600 ms; otherwise limited by TPOT",
    });
    expect(
      reach(study, [random(1, 300), random(5, 279), random(20, 152)], delay, limit), // prettier-ignore
    ).toEqual({
      headline: "Up to 1 ms, cannot tell at 5 ms",
      detail:
        "279 of 300 runs pass at 5 ms, too few runs to be sure, 152 of 300 runs pass at 20 ms, limited by TPOT",
    });
  });
  it("cannot tell where the simulated and the calculated times disagree", () => {
    const both = {
      ...study,
      metrics: [...study.metrics, { key: "slow", label: "Slow", unit: "s", better: "lower" }], // prettier-ignore
      charts: [{ kind: "breakdown", mark: "slow" }],
    } as unknown as Study;
    const at = (
      series: string,
      latency_ms: number | undefined,
      p50: number,
      slow: number,
    ) =>
      point({
        series,
        x: latency_ms === undefined ? {} : { latency_ms },
        metrics: { tpot_s: { n: 1, p50 }, slow: { n: 0, p50: slow } },
      });
    const metric = both.metrics[0];
    const turn = (own: Point[], base: Point) =>
      overtaking(both, own, metric, delay, "single", [...own, base]);
    // A limit: the slower time meets it earlier, or misses it at a tested point.
    const own = [at("pipeline", 100, 0.1, 0.12), at("pipeline", 200, 0.3, 0.36)]; // prettier-ignore
    expect(reach(both, own, delay, limit)?.headline).toBe(
      "Up to about 130 to 150 ms",
    );
    const missed = judge(at("pipeline", 100, 0.18, 0.21), limit, both);
    expect([missed.state, missed.because]).toEqual(["unknown", ["TPOT"]]);
    expect(missed.reason).toBe(
      "The simulated 180 ms is within the limit, but Slow is 210 ms",
    );
    const three = [at("pipeline", 100, 0.1, 0.12), at("pipeline", 200, 0.18, 0.21), at("pipeline", 300, 0.3, 0.4)]; // prettier-ignore
    expect(reach(both, three, delay, limit)).toEqual({
      headline: "Up to 100 ms, cannot tell at 200 ms",
      detail: "undecided at 200 ms and fails at 300 ms because of TPOT",
    });
    // A baseline: one crossing for each time, between the same tested points.
    expect(turn(own, at("single", undefined, 0.2, 0.2))).toEqual({
      headline: "faster than Single up to about 130 to 150 ms, then slower",
      detail:
        "interpolated between the tested 100 ms and 200 ms (a range, because the simulated and the slower calculated times meet there at different places)",
    });
    const unsure = at("single", undefined, 0.11, 0.1);
    expect(turn(own, unsure)).toBeNull();
    const [first] = againstBaselines(both, own[0], "tpot_s", [...own, unsure]);
    expect(standingText(first.ratios, "s", "Single", first.second)).toEqual({
      headline: "cannot tell against Single",
      range: "1.1× faster as simulated, 1.2× slower with the calculated times",
    });
    expect(standingText([0.5, 1.1, 2], "s", "Single", [0.5, 0.8, 2])).toEqual({
      headline:
        "faster than Single at 1, slower at 1 and cannot tell at 1 of 3 tested points",
      range: "2× slower to 2× faster at the 2 points that are decided",
    });
  });
  it("says where a series falls behind a baseline", () => {
    const own = line([[100, 0.1], [200, 0.2]]); // prettier-ignore
    const base = (p50: number) =>
      point({ series: "single", x: {}, metrics: { tpot_s: { n: 1, p50 } } });
    const at = (p50: number) =>
      overtaking(study, own, study.metrics[0], delay, "single", [
        ...own,
        base(p50),
      ]);
    expect(at(0.15)).toEqual({
      headline: "faster than Single up to about 150 ms, then slower",
      detail: "interpolated between the tested 100 ms and 200 ms",
    });
    expect(
      overtaking(study, own, study.metrics[0], { ...delay, unit: "" }, "single", [...own, base(0.15)]), // prettier-ignore
    ).toEqual({
      headline: "faster than Single up to 100, slower from 200",
      detail: "",
    });
    // Where both change along the axis, their lines meet, not the ratio and 1.
    const meet = (from: number, to: number) => {
      const lines = [
        ...line([[from, 1], [to, 5]]), // prettier-ignore
        ...line([[from, 2], [to, 3.5]], { series: "single" }), // prettier-ignore
      ];
      const prompt = { key: "latency_ms", label: "Prompt", unit: "tokens" };
      return overtaking(study, lines.slice(0, 2), study.metrics[0], prompt, "single", lines)?.headline; // prettier-ignore
    };
    // 128 + 896 × 1 / (1 + 1.5) = 486; a line through the ratios gives 610.
    expect(meet(128, 1024)).toBe(
      "faster than Single up to about 490 tokens, then slower",
    );
    // Straight lines on logarithmic axes would meet near 100, not 400: no number.
    expect(meet(1, 1000)).toBe(
      "faster than Single up to 1 tokens, slower from 1,000 tokens",
    );
    // Never behind, and behind by too little to say.
    expect(at(0.5)).toBeNull();
    expect(at(0.195)).toBeNull();
  });
});

describe("where a chart is shown", () => {
  const questions = [
    { id: "Q1", evidence: [{ study: "s", chart: "a", main: true }, { study: "s", chart: "b" }] }, // prettier-ignore
    { id: "Q2", evidence: [{ study: "s", chart: "a", main: true }, { study: "s", chart: "b", main: true }, { study: "gone" }] }, // prettier-ignore
  ] as Question[];
  const studies = [
    { id: "s", charts: [{ id: "a" }, { id: "b" }] },
    { id: "alone", charts: [{ id: "c" }] },
  ] as Study[];
  const found = layout(questions, studies);
  it("draws each chart once, where it matters most", () => {
    const names = (id: string, part: "main" | "more" | "elsewhere") =>
      found[id][part].map((f) => f.chart);
    expect([names("Q1", "main"), names("Q1", "more")]).toEqual([["a"], []]);
    expect(found.Q1.elsewhere).toEqual([
      { study: "s", chart: "b", main: false, question: "Q2" },
    ]);
    expect([names("Q2", "main"), names("Q2", "elsewhere")]).toEqual([
      ["b"],
      ["a"],
    ]);
    expect(found.Q2.missing).toEqual(["gone"]);
  });
  it("leads from a study to its most important chart", () => {
    expect(studyTarget("s", found, studies)).toBe("figure-s-a");
    expect(studyTarget("alone", found, studies)).toBe("figure-alone-c");
    expect(studyTarget("other", found, studies)).toBeNull();
  });
});

describe("threshold verdicts", () => {
  it("uses the single value of a deterministic point", () => {
    expect(judge(point({}), limit, study).state).toBe("meets");
  });
  const both = {
    ...limit,
    limits: [...limit.limits, { metric: "ttft_s", max: 10 }],
  };
  /** One [TPOT, TTFT] per finished run, then the runs that did not finish. */
  const random = (values: [number, number][], unfinished = 0) =>
    point({
      stochastic: true,
      n_runs: values.length + unfinished,
      n_success: values.length,
      n_failed: unfinished,
      runs: [
        ...values.map(([tpot_s, ttft_s]) => ({
          status: "SUCCESS",
          tpot_s,
          ttft_s,
        })),
        ...Array.from({ length: unfinished }, () => ({ status: "TRUNCATED" })),
      ],
    });
  const good = (n: number) =>
    Array.from({ length: n }, (): [number, number] => [0.1, 5]);
  it("needs nearly every run to meet all limits before it says so", () => {
    const all = judge(random(good(100)), both, study);
    expect(all.state).toBe("meets");
    expect(all.reason).toContain("100 of 100 runs met both limits");
    expect(all.share!.low).toBeCloseTo(0.9638, 4);
    const one = judge(random([...good(99), [0.3, 5]]), both, study);
    expect(one.state).toBe("unknown");
    expect(one.share!.low).toBeCloseTo(0.9455, 4);
    expect(one.reason).toContain("99 of 100 runs met both limits");
    expect(one.reason).toContain("leaves open whether it reaches 95%");
    // Too few runs decide nothing even when all of them are fine.
    expect(judge(random(good(40)), both, study).state).toBe("unknown");
  });
  it("counts runs that meet both limits at once, not each limit alone", () => {
    const runs = [
      ...good(184),
      ...Array.from({ length: 8 }, (): [number, number] => [0.3, 5]),
      ...Array.from({ length: 8 }, (): [number, number] => [0.1, 11]),
    ];
    // Each limit alone holds in 96% of runs, so both p95 values would pass.
    const found = judge(random(runs), both, study);
    expect(found.share!.met).toBe(184);
    expect(found.state).toBe("unknown");
  });
  it("names what keeps a point from passing", () => {
    const runs = [
      ...good(60),
      ...Array.from({ length: 39 }, (): [number, number] => [0.3, 5]),
      ...Array.from({ length: 1 }, (): [number, number] => [0.1, 11]),
    ];
    expect(judge(random(runs), both, study)).toMatchObject({
      state: "misses",
      because: ["TPOT"],
    });
  });
  it("counts a run that did not finish as a miss", () => {
    const found = judge(random(good(80), 20), both, study);
    expect(found).toMatchObject({
      state: "misses",
      because: ["unfinished runs"],
    });
    expect(found.reason).toContain("80 of 100 runs");
    expect(found.reason).toContain("20 did not finish");
  });
  it("does not fall back to a percentile without the single runs", () => {
    const p = {
      ...random(good(100)),
      metrics: { tpot_s: { n: 100, p50: 0.1, p95: 0.1 } },
    };
    expect(judge({ ...p, runs: p.runs.slice(1) }, both, study)).toMatchObject({
      state: "unknown",
      because: ["missing values of single runs"],
    });
    const gap = p.runs.map((r, i) => (i ? r : { status: "SUCCESS" }));
    expect(judge({ ...p, runs: gap }, both, study).state).toBe("unknown");
  });
  it("names every limit a single deterministic run misses", () => {
    const at = (ttft: number) =>
      point({
        metrics: { tpot_s: { n: 1, p50: 0.3 }, ttft_s: { n: 1, p50: ttft } },
      });
    expect(judge(at(8), both, study)).toEqual({
      state: "misses",
      reason: "TPOT 300 ms is above 200 ms",
      because: ["TPOT"],
    });
    expect(judge(at(11), both, study).because).toEqual(["TPOT", "ttft_s"]);
  });
  it("computes the exact interval, also for many runs", () => {
    // Reference values from an independent bisection of the exact binomial sums.
    const [low, high] = shareInterval(97, 100);
    expect(low).toBeCloseTo(0.9148, 4);
    expect(high).toBeCloseTo(0.9938, 4);
    expect(shareInterval(0, 10)[0]).toBe(0);
    expect(shareInterval(0, 10)[1]).toBeCloseTo(0.3085, 4);
    expect(shareInterval(1900, 2000)[0]).toBeGreaterThan(0.9);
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
    expect(againstBaselines(s, point({}), "tpot_s")[0].ratio).toBeCloseTo(4);
    expect(againstBaselines(s, s.points[0], "tpot_s")).toEqual([]);
    expect(
      againstBaselines({ ...s, points: [base(10, 9)] }, point({}), "tpot_s"),
    ).toEqual([]);
  });
  it("lists every baseline and starts with the strongest", () => {
    const base = (series: string, p50: number) =>
      point({ series, x: {}, metrics: { tpot_s: { n: 1, p50 } } });
    const s = {
      ...study,
      series: [
        ...study.series,
        { key: "desktop", label: "Desktop", role: "baseline" },
      ],
      points: [base("single", 5), base("desktop", 0.05)],
    } as Study;
    const found = againstBaselines(s, point({}), "tpot_s");
    expect(found.map((c) => c.baseline.label)).toEqual(["Desktop", "Single"]);
    expect(found[0].ratio).toBeCloseTo(0.5);
  });
  it("compares with every value of a variable only the baseline depends on", () => {
    const base = (memory: number, p50: number) =>
      point({
        series: "single",
        x: { memory },
        metrics: { tpot_s: { n: 1, p50 } },
      });
    const s = { ...study, points: [base(16, 1), base(48, 0.05)] };
    const [found] = againstBaselines(s, point({ x: {} }), "tpot_s");
    expect(found.ratios).toEqual([10, 0.5]);
    expect(found.ratio).toBe(0.5);
    expect(rangeText(found.ratios, "s")).toBe("2× slower to 10× faster");
    // Each side leaves out a variable of the other: these are not the same conditions.
    expect(againstBaselines(s, point({}), "tpot_s")).toEqual([]);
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
  it("names lines that lie on top of each other", () => {
    const at = (series: string, p50: number) =>
      point({ series, metrics: { tpot_s: { n: 1, p50 } } });
    expect(
      hidden(
        study,
        chart,
        [at("pipeline", 0.1), at("single", 0.1001)],
        "tpot_s",
      ),
    ).toEqual([["pipeline", "single"]]);
    expect(
      hidden(study, chart, [at("pipeline", 0.1), at("single", 0.2)], "tpot_s"),
    ).toEqual([]);
    // 1% apart is nothing on an axis that also has to show a value 100 times as large.
    const far = point({ x: { latency_ms: 90 } });
    const wide = (y_scale: "log" | "linear") =>
      hidden(
        study,
        { ...chart, y_scale },
        [
          at("pipeline", 0.1),
          at("single", 0.101),
          { ...far, metrics: { tpot_s: { n: 1, p50: 10 } } },
        ],
        "tpot_s",
      );
    expect(wide("linear")).toEqual([["pipeline", "single"]]);
    expect(wide("log")).toEqual([["pipeline", "single"]]);
    // Bars stand next to each other.
    expect(
      hidden(
        study,
        { ...chart, x_scale: "category" },
        [at("pipeline", 0.1), at("single", 0.1)],
        "tpot_s",
      ),
    ).toEqual([]);
    // A control that stands beside the axis hides no line on it.
    const control = {
      ...study,
      series: [
        study.series[0],
        { key: "single", label: "On one LAN", role: "control" },
      ],
    } as Study;
    expect(
      hidden(
        control,
        chart,
        [at("pipeline", 0.1), { ...at("single", 0.1), x: {} }],
        "tpot_s",
      ),
    ).toEqual([]);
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
    expect(seriesLooks([study, other])).toEqual({
      pipeline: { slot: 0, variant: 0, marker: 0, stroke: "solid" },
      single: { slot: 1, variant: 0, marker: 1, stroke: "dashed" },
    });
  });
  it("draws a series dashed if its study says so, whatever its role", () => {
    const series = [
      { key: "narrow", label: "16 bits", role: "candidate", like: "pair" },
      { key: "wide", label: "32 bits", role: "candidate", like: "pair" },
    ];
    const strokes = (dashed?: boolean) => {
      const looks = seriesLooks([
        {
          series: [series[0], { ...series[1], dashed }],
          charts: [{ id: "c", series: null }],
        } as unknown as Study,
      ]);
      expect(looks.narrow.slot).toBe(looks.wide.slot);
      expect(looks.narrow.marker).not.toBe(looks.wide.marker);
      return [looks.narrow.stroke, looks.wide.stroke];
    };
    expect(strokes(true)).toEqual(["solid", "dashed"]);
    expect(strokes()).toEqual(["solid", "solid"]);
  });
  it("never shares a color inside one chart, even with many series", () => {
    const groups = [
      ["a", "b", "c", "d", "e", "f"],
      ["a", "g", "h", "i", "j"],
      ["a", "k", "l", "b", "j"],
    ];
    const looks = seriesLooks(
      groups.map(
        (keys) =>
          ({
            series: keys.map((key) => ({ key, label: key, role: "candidate" })),
            charts: [{ id: "c", series: null }],
          }) as unknown as Study,
      ),
    );
    for (const keys of groups)
      expect(new Set(keys.map((k) => looks[k].slot)).size).toBe(keys.length);
  });
});

describe("number wording", () => {
  it("does not call two options without any run the same", () => {
    const study = {
      series: [
        { key: "pipeline", label: "P", role: "candidate" },
        { key: "single", label: "S", role: "baseline" },
      ],
      metrics: [{ key: "speed", label: "Speed", unit: "x", better: "higher" }],
    } as unknown as Study;
    const at = (series: string, n: number, mean: number) =>
      point({
        series,
        n_runs: n,
        n_success: n,
        metrics: { speed: { n, mean } },
      });
    const [own, none] = [at("pipeline", 1, 5), at("pipeline", 0, 0)];
    const among = [at("single", 0, 0)];
    expect(againstBaselines(study, none, "speed", among)).toEqual([]);
    expect(againstBaselines(study, own, "speed", among)[0].ratio).toBe(
      Infinity,
    );
  });
  it("compares with a baseline at zero instead of calling it missing", () => {
    expect(ratioText(Infinity, "share")).toBe("higher (one of them is zero)");
    expect(ratioText(0, "share")).toBe("lower (one of them is zero)");
    expect(rangeText([2, Infinity], "share")).toBe(
      "2× higher; elsewhere one of them is zero",
    );
    const study = {
      metrics: [{ key: "ok", label: "", unit: "share", better: "higher" }],
      series: [
        { key: "pipeline", label: "", role: "candidate" },
        { key: "single", label: "", role: "baseline" },
      ],
      points: [],
    } as unknown as Study;
    const at = (series: string, mean: number) =>
      point({ series, metrics: { ok: { n: 1, mean } } } as Partial<Point>);
    const ratio = (own: number, base: number) =>
      againstBaselines(study, at("pipeline", own), "ok", [
        at("single", base),
      ])[0].ratio;
    expect([ratio(0, 0), ratio(0.5, 0), ratio(0, 0.5)]).toEqual([
      1,
      Infinity,
      0,
    ]);
  });
  it("moves labels of close lines apart and leaves the others", () => {
    const size = 15;
    expect(stacked([{ at: 20, size }, { at: 90, size }])).toEqual([0, 0]); // prettier-ignore
    // The upper of two close lines gives way, and pushes the next one if need be.
    expect(stacked([{ at: 26, size }, { at: 20, size }, { at: 40, size: 30 }])).toEqual([9, 0, 17.5]); // prettier-ignore
  });
  it("knows a share of runs from too few runs for a tail", () => {
    const at = (metrics: object) =>
      point({ stochastic: true, n_runs: 300, metrics } as Partial<Point>);
    const interval = { statistic: "mean", level: 0.95, low: 0.4, high: 0.6 };
    expect(
      shareOfRuns(
        at({ within_ok: { n: 300, mean: 0.5, ci: [interval] } }),
        "within_ok",
      ),
    ).toEqual(interval);
    expect(
      shareOfRuns(
        at({ t: { n: 9, mean: 1, p50: 1, p95: null, ci: [interval] } }),
        "t",
      ),
    ).toBeNull();
    expect(quantity(0.505, "share")).toBe("50.5%");
    // Nearly all of them is not all of them.
    expect(quantity(0.99988, "share")).toBe("99.99%");
    expect(quantity(0.9995, "share")).toBe("99.95%");
    expect(quantity(0.999994, "share")).toBe(">99.99%");
    // Nor is hardly any of them none, and more digits would only look exact.
    expect(quantity(0.000000093, "share")).toBe("<0.01%");
    expect(quantity(0.000124, "share")).toBe("0.0124%");
    expect(quantity(0, "share")).toBe("0%");
    expect(quantity(1, "share")).toBe("100%");
  });
  it("gives the same devices one color, and a pattern inside one chart", () => {
    const study = (id: string, series: object[]) =>
      ({ id, series, charts: [] }) as unknown as Study;
    const looks = seriesLooks([
      study("a", [{ key: "four" }, { key: "two" }]),
      study("b", [{ key: "share_two", like: "two" }, { key: "x" }]),
      study("c", [{ key: "steady", like: "four" }, { key: "four" }]),
      study("d", [{ key: "late", like: "share_two" }]),
    ]);
    expect(looks.share_two.slot).toBe(looks.two.slot);
    expect(looks.late.slot).toBe(looks.two.slot);
    expect(looks.four.variant).toBe(0);
    expect(looks.steady).toMatchObject({ slot: looks.four.slot, variant: 1 });
    expect(looks.steady.marker).not.toBe(looks.four.marker);
    expect(looks.x.slot).not.toBe(looks.two.slot);
  });
  it("gives published curves the same colors in every chart", () => {
    const series = ["mini", "desktop", "cards", "facility"].map((key) => ({
      key,
      label: key,
      role: "candidate",
    }));
    const looks = seriesLooks([
      {
        series,
        points: [
          { series: "mini" },
          { series: "cards", basis: "published" },
          { series: "facility", basis: "published" },
        ],
        charts: [{ id: "c", kind: "tradeoff" }],
      } as never,
    ]);
    expect([looks.cards.slot, looks.facility.slot]).toEqual([1, 4]);
    expect(new Set(Object.values(looks).map((l) => l.slot)).size).toBe(4);
  });
  it("gives up a shared color when its patterns run out", () => {
    const keys = ["a", "b", "c", "d"];
    const looks = seriesLooks([
      {
        id: "s",
        series: keys.map((key) => ({ key, like: key === "a" ? null : "a" })),
        charts: [],
      } as unknown as Study,
    ]);
    expect(new Set(Object.values(looks).map((l) => l.slot)).size).toBe(2);
    expect(
      new Set(Object.values(looks).map((l) => `${l.slot}/${l.variant}`)).size,
    ).toBe(4);
  });
  it("tells more devices apart than there are colors", () => {
    const keys = [..."abcdefghijkl"];
    const looks = seriesLooks([
      {
        id: "s",
        series: keys.map((key) => ({ key })),
        charts: [],
      } as unknown as Study,
    ]);
    expect(
      new Set(Object.values(looks).map((l) => `${l.slot}/${l.variant}`)).size,
    ).toBe(keys.length);
  });
  it("keeps colors apart within a question before reusing one", () => {
    const study = (id: string, keys: string[]) =>
      ({ id, series: keys.map((key) => ({ key })) }) as unknown as Study;
    const studies = [
      study("one", ["a", "b", "c", "d"]),
      study("two", ["e", "f", "g"]),
      study("three", ["h", "i", "j", "k", "l"]),
    ];
    const ask = (...ids: string[]) =>
      ({ evidence: ids.map((study) => ({ study })) }) as unknown as Question;
    const looks = seriesLooks(studies, [ask("one", "two"), ask("three")]);
    const first = ["a", "b", "c", "d", "e", "f", "g"];
    expect(new Set(first.map((k) => looks[k].slot)).size).toBe(7);
  });
  it("follows the reader's limits in words", () => {
    const limits = (id: string, max: number) => ({
      id,
      label: id,
      limits: [{ metric: "tpot_s", max }],
    });
    const both = [limits("Interactive", 0.2), limits("Tolerable", 1)];
    const metric = {
      key: "tpot_s",
      label: "TPOT",
      unit: "s",
      better: "lower" as const,
    };
    expect(limitSentence(both, {}, metric)).toBe(
      "Interactive needs at most 200 ms, Tolerable needs at most 1 s.",
    );
    const own = { "Interactive/tpot_s": 0.5 };
    expect(limitSentence(both, own, metric)).toContain(
      "Interactive needs at most 500 ms (your limit)",
    );
    expect(limitSentence(both, {}, { ...metric, key: "other" })).toBeNull();
    expect(
      readingWithoutLimits(
        "Lower is better. Interactive needs at most 0.2 s, tolerable 1 s.",
        both,
      ),
    ).toBe("Lower is better.");
    expect(swapped(both, own)).toEqual([]);
    expect(swapped(both, { ...own, "Tolerable/tpot_s": 0.1 })).toEqual([
      { strict: "Interactive", lax: "Tolerable", metric: "tpot_s" },
    ]);
  });
  it("compares with the baseline the study names before a stronger one", () => {
    const study = {
      series: [
        { key: "pipeline", label: "P", role: "candidate" },
        { key: "weak", label: "W", role: "baseline" },
        { key: "strong", label: "S", role: "baseline" },
      ],
      metrics: [{ key: "t", label: "T", unit: "s", better: "lower" }],
    } as unknown as Study;
    const at = (series: string, p50: number) =>
      point({ series, metrics: { t: { n: 1, p50 } } });
    const among = [at("weak", 4), at("strong", 1)];
    const first = (primary_baseline: string | null) =>
      againstBaselines(
        { ...study, primary_baseline },
        at("pipeline", 2),
        "t",
        among,
      )[0].baseline.key;
    expect(first(null)).toBe("strong");
    expect(first("weak")).toBe("weak");
  });
  it("ranks the best first and what found nothing last", () => {
    const point = (series: string, p50: number | null, n_runs = 1) =>
      ({
        series,
        n_runs,
        metrics: { m: { n: n_runs, p50 } },
      }) as unknown as Point;
    const points = [
      point("nothing", 0, 0),
      point("low", 2),
      point("unfinished", null),
      point("high", 9),
    ];
    const order = (better: "lower" | "higher") =>
      ranked(points, { key: "m", label: "M", unit: "s", better }).map(
        (p) => p.series,
      );
    expect(order("higher")).toEqual(["high", "low", "nothing", "unfinished"]);
    expect(order("lower")).toEqual(["low", "high", "nothing", "unfinished"]);
  });
  it("shows a setting as it was set", () => {
    expect(coordinate(1024, "token")).toBe("1,024 tokens");
    expect(coordinate(0.2, "ms")).toBe("0.2 ms");
  });
  it("gives each part of the time one color, with or without the others", () => {
    const keys = [
      "memory_read_s",
      "arithmetic_s",
      "operator_launch_s",
      "weight_loading_s",
      "host_copy_s",
      "network_transfer_s",
      "network_latency_s",
      "software_s",
      "other_s",
    ].map((key) => ({ key }));
    const fewer = keys.filter((p) => p.key !== "host_copy_s");
    for (const theme of ["dark", "light"] as const) {
      const colors = keys.map((p) => partColor(keys, p.key, theme));
      expect(new Set(colors).size).toBe(9);
      for (const p of fewer)
        expect(partColor(fewer, p.key, theme)).toBe(
          partColor(keys, p.key, theme),
        );
    }
    const others = [{ key: "compute_s" }, { key: "memory_read_s" }];
    expect(partColor(others, "compute_s", "dark")).not.toBe(
      partColor(others, "memory_read_s", "dark"),
    );
  });
  it("describes the load behind a point only if its runs agree on it", () => {
    const load = (...runs: object[]) =>
      loadBehind({ runs } as unknown as Point);
    const shared = { batch_size: 11, requests_in_flight: 3, devices_apart: 1 };
    expect(load(shared)).toBe("3 batches of 11 requests");
    expect(
      load({ batch_size: 14, requests_in_flight: 1, devices_apart: 2 }),
    ).toBe("1 batch of 14 requests per machine");
    expect(load({ batch_size: 1, requests_in_flight: 8 })).toBe(
      "8 separate requests",
    );
    expect(load(shared, { ...shared, batch_size: 2 })).toBeNull();
    expect(load({})).toBeNull();
    expect(load()).toBeNull();
    // A calculated point has no run that could say it.
    const calculated = { runs: [], load: { batch_size: 9, requests_in_flight: 4 } }; // prettier-ignore
    expect(loadBehind(calculated as unknown as Point)).toBe(
      "4 batches of 9 requests",
    );
  });
  it("labels a short logarithmic axis with more than powers of ten", () => {
    expect(logTicks(0.13, 9)).toEqual([0.2, 0.5, 1, 2, 5]);
    expect(logTicks(0.001, 1000)).toEqual([0.001, 0.01, 0.1, 1, 10, 100, 1000]);
    // Less than a decade with a single round number gets finer steps.
    expect(logTicks(0.21, 0.66)).toEqual([0.3, 0.4, 0.5, 0.6]);
  });
  it("words a setting as the study asks, or as label and value", () => {
    const delay = { label: "One-way delay", unit: "ms" };
    expect(phrase(delay, 30)).toBe("one-way delay 30 ms");
    const chain = {
      label: "Computers",
      unit: "",
      phrase: "{value} computers in the chain",
    };
    expect(phrase(chain, 4)).toBe("4 computers in the chain");
    const uploads = {
      label: "Transfers over one upload",
      unit: "",
      phrase: "{value}",
      values: { shared: "transfers over one upload share it" },
    };
    expect(phrase(uploads, "shared")).toBe(
      "transfers over one upload share it",
    );
    // A value without words of its own is shown as it is.
    expect(phrase(uploads, "in turn")).toBe("in turn");
    // Without a phrase the words follow the label.
    expect(
      phrase(
        { ...uploads, phrase: null, values: { shared: "shared" } },
        "shared",
      ),
    ).toBe("transfers over one upload shared");
  });
  it("calls a difference within 5% about the same, in counts and ratios", () => {
    expect([0.94, 0.96, 1.05, 1.06].map(standing)).toEqual([-1, 0, 0, 1]);
    expect(ratioText(1.05, "s")).toBe("about the same");
    expect(rangeText([0.9, 1.01], "s")).toBe("1.11× slower to about the same");
    expect(rangeText([2, 4], "s")).toBe("2× to 4× faster");
    expect(rangeText([2, Infinity], "token/s")).toBe(
      "2× higher; elsewhere one of them is zero",
    );
    expect(quantity(3, "token/s")).toBe("3 tokens/s");
    expect(quantity(1, "token/s")).toBe("1 token/s");
    expect(quantity(1.5, "token/s")).toBe("1.5 tokens/s");
    expect(rangeText([0.25, 0.5], "s")).toBe("2× to 4× slower");
    expect(standingText([1.01], "s").headline).toBe("about the same");
    expect(standingText([0.5, 1.01], "s").headline).toBe(
      "about the same at 1 of 2 tested points, otherwise slower",
    );
    expect(standingText([0.5, 2], "s")).toEqual({
      headline: "faster at 1 of 2 tested points",
      range: "2× slower to 2× faster",
    });
    expect(standingText([0.5, 0.25], "token/s").headline).toBe(
      "lower at both tested points",
    );
    // A ratio above 1 is always the better side, and a better cost is a lower one.
    expect(standingText([2], "USD").headline).toBe("2× lower");
    expect(standingText([0.5], "kWh").headline).toBe("2× higher");
  });
  it("calls a larger share of failures higher, though it is the worse one", () => {
    const share = (better: "lower" | "higher", value: number) => {
      const metric = { key: "left", label: "Left", unit: "share", better };
      const at = (series: string, p50: number) =>
        point({ series, x: {}, metrics: { left: { n: 1, p50 } } });
      const study = {
        metrics: [metric],
        series: [
          { key: "two", label: "Two", role: "candidate" },
          { key: "one", label: "One", role: "baseline" },
        ],
        points: [at("two", value), at("one", 0.01)],
      } as unknown as Study;
      const [{ ratios }] = againstBaselines(study, study.points[0], "left");
      return rangeText(ratios, wordedAs(metric), "One");
    };
    for (const better of ["lower", "higher"] as const) {
      expect(share(better, 0.05)).toBe("5× higher than One");
      expect(share(better, 0.002)).toBe("5× lower than One");
      expect(share(better, 0)).toBe("lower than One (one of them is zero)");
    }
  });
  it("names the baseline so that it cannot be taken for the faster one", () => {
    const b = "1 desktop, GPU + CPU";
    expect(standingText([2, 3, 4, 5], "s", b)).toEqual({
      headline: `faster than ${b} at all 4 tested points`,
      range: "2× to 5× faster",
    });
    expect(standingText([0.5, 1.01], "s", b).headline).toBe(
      `about the same as ${b} at 1 of 2 tested points, otherwise slower`,
    );
    expect(standingText([0.5, 0.25], "s", b).headline).toBe(
      `slower than ${b} at both tested points`,
    );
    expect(standingText([2], "token/s", b).headline).toBe(
      `2× higher than ${b}`,
    );
    expect(rangeText([0.9, 1.01], "s", b)).toBe(
      `1.11× slower to about the same as ${b}`,
    );
    expect(searchText([Infinity], "token/s", b).headline).toBe(
      `cannot be compared with ${b}: only one of them has a load within the limits`,
    );
  });
  it("marks a cause that the chart does not draw", () => {
    const wait = { key: "ttft_s", label: "TTFT", unit: "s", better: "lower" };
    const both = { ...study, metrics: [...study.metrics, wait] } as Study;
    const points = [0.3, 0.1].map((p50, i) =>
      point({
        x: { speed: 100 * (i + 1) },
        metrics: { tpot_s: { n: 1, p50 }, ttft_s: { n: 1, p50: 1 } },
      }),
    );
    const speed = { key: "speed", label: "Speed", unit: "GB/s" };
    const detail = (drawn?: Study["metrics"][number]) =>
      reach(both, points, speed, limit, drawn)!.detail;
    expect(detail(both.metrics[1])).toMatch(
      /limited by TPOT \(not in this chart\)$/,
    );
    expect(detail(both.metrics[0])).toMatch(/limited by TPOT$/);
    expect(causeIn(both, "TPOT", { ...both.metrics[1], unit: "share" })).toBe(
      "TPOT",
    );
    expect(causeIn(both, "too few runs to be sure", both.metrics[1])).toBe(
      "too few runs to be sure",
    );
  });
  it("compares only searches that found something", () => {
    const alone = "only one of them has a load within the limits";
    expect(searchText([Infinity, Infinity], "token/s")).toEqual({
      headline: alone,
      range: "",
    });
    expect(searchText([Infinity, 1.65], "token/s")).toEqual({
      headline: "1.65× higher",
      range: `elsewhere ${alone}`,
    });
    expect(searchText([1.65, 3.44], "token/s")).toEqual({
      headline: "higher at both tested points",
      range: "1.65× to 3.44× higher",
    });
  });
  it("splits an answer into sentences, not at decimals or abbreviated units", () => {
    expect(
      sentences("Only here. It takes 0.16 s per token. Why? Delay."),
    ).toEqual(["Only here.", ["It takes 0.16 s per token.", "Why?", "Delay."]]);
    expect(sentences("One")).toEqual(["One", []]);
  });
  it("groups an answer at its blank lines, with a heading where one is written", () => {
    const list = (heading: string | null, ...sentences: string[]) => ({
      heading,
      sentences,
    });
    expect(answerParts("One.")).toEqual({ first: "One.", groups: [] });
    expect(answerParts("One. Two. Three: a.")).toEqual({
      first: "One.",
      groups: [list(null, "Two.", "Three: a.")],
    });
    expect(
      answerParts(
        "One. Two.\n\nConditions:\nIt is on: always. It is\nfast.\n\nLast one. Really.\n",
      ),
    ).toEqual({
      first: "One.",
      groups: [
        list(null, "Two."),
        list("Conditions", "It is on: always.", "It is fast."),
        list(null, "Last one.", "Really."),
      ],
    });
  });
  it("compares a series with its own baseline first", () => {
    const at = (series: string, p50: number) =>
      point({ series, x: {}, metrics: { tpot_s: { n: 1, p50 } } });
    const study = {
      primary_baseline: "one",
      metrics: [{ key: "tpot_s", label: "TPOT", unit: "s", better: "lower" }],
      series: [
        { key: "two", label: "Two", role: "candidate" },
        { key: "one", label: "One", role: "baseline" },
        { key: "pair", label: "Pair", role: "baseline" },
      ],
      points: [at("two", 0.1), at("one", 0.4), at("pair", 0.2)],
    } as unknown as Study;
    const first = () =>
      againstBaselines(study, study.points[0], "tpot_s")[0].baseline.key;
    expect(first()).toBe("one");
    study.series[0].compare_with = "pair";
    expect(first()).toBe("pair");
  });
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
    expect(ratioText(1, "s")).toBe("about the same");
  });
  it("moves the number of a bar over a line that would strike it through", () => {
    const pixel = (v: number) => v * 100;
    expect(liftOver(1, [], pixel)).toBe(5);
    expect(liftOver(1, [1.1], pixel)).toBeCloseTo(15);
    expect(liftOver(1, [1.2, 1.1], pixel)).toBeCloseTo(25);
    expect(liftOver(1, [0.9, 2], pixel)).toBe(5);
  });
  it("splits the delay of a run only if its parts add up", () => {
    const study = {
      variables: [{ key: "one_way_latency_ms", label: "Delay", unit: "ms" }],
      fixed: [{ label: "Software time added to every hop", value: 7, unit: "ms" }], // prettier-ignore
    } as unknown as Study;
    const at = { x: { one_way_latency_ms: 30 } } as unknown as Point;
    expect(delayParts(study, at, 0.037)).toBe("30 ms network + 7 ms software");
    expect(delayParts(study, at, 0.03)).toBeNull();
    expect(delayParts({ ...study, fixed: [] }, at, 0.03)).toBeNull();
  });
  it("counts the lines of a name that wraps", () => {
    expect(linesOf("one machine", 16)).toBe(1);
    expect(linesOf("one machine alone", 16)).toBe(2);
    expect(linesOf("aa bb cc", 2)).toBe(3);
  });
  it("orders bars as the series or by their length", () => {
    const study = { series: [{ key: "a" }, { key: "b" }, { key: "c" }] } as unknown as Study; // prettier-ignore
    const bar = (series: string, net: number | null, x?: number) =>
      ({ series, x: x === undefined ? {} : { d: x }, breakdown: { net, other: null } }) as unknown as Point; // prettier-ignore
    const points = [
      bar("c", 2),
      bar("b", 1, 5),
      bar("a", 3, 5),
      bar("a", null),
    ];
    const keys = (sort?: "value") =>
      barsOf(study, { x: "d", sort } as ChartInfo, points).map((p) => p.series);
    expect(keys()).toEqual(["c", "a", "b"]);
    expect(keys("value")).toEqual(["b", "c", "a"]);
  });
  it("puts the marked time of a bar in brackets", () => {
    const chart = { mark: "slow" } as ChartInfo;
    const own = { metrics: { slow: { n: 0, p50: 0.0303 } } } as unknown as Point; // prettier-ignore
    expect(withMark(0.0179, markOf(own, chart))).toBe("17.9 ms (30.3 ms)");
    const bare = { metrics: {} } as unknown as Point;
    expect(withMark(0.0179, markOf(bare, chart))).toBe("17.9 ms");
    expect(markOf(own, {} as ChartInfo)).toBeNull();
  });
});
