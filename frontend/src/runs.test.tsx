import { cleanup, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { groupRuns } from "./Experiments";
import { Compare } from "./Compare";
import { RunOverview } from "./RunOverview";
import { median, oneToken, shortLoad, tooShortToSee } from "./runs";
import { ThemeProvider } from "./theme";
import type { Detail, Run } from "./types";

const place = (x: number) => ({
  id: "q1",
  title: "Distance",
  status: "final",
  point: 0,
  series: "Pipeline",
  where: [{ label: "Delay", value: x, unit: "ms" }],
  seed: 0,
});
const run = (directory: string, extra: Partial<Run> = {}) =>
  ({
    id: directory,
    directory,
    label: directory,
    workload: "w",
    status: "SUCCESS",
    metrics: {},
    modified_at: 0,
    ...extra,
  }) as Run;

describe("timeline of a run", () => {
  const request = { request_id: "r", ttft_s: 0.5, itl_s: [0.25, 1], delivered_tokens: 3 }; // prettier-ignore
  const run = (...requests: object[]) =>
    ({ llm_metrics: { requests } }) as unknown as Detail;
  it("finds the second token of a single request only", () => {
    expect(oneToken(run(request), [{ arrival_s: 1 }])).toEqual(["1.5", "1.75"]);
    expect(oneToken(run(request, request), [{ arrival_s: 1 }])).toBeNull();
    expect(oneToken(run({ ...request, itl_s: [] }), [{ arrival_s: 1 }])).toBeNull(); // prettier-ignore
    expect(oneToken(run(request))).toBeNull();
    expect(oneToken({}, [{ arrival_s: 0 }])).toBeNull();
  });
  it("notices steps that are too short for their length to show", () => {
    const step = (start_s: number, finish_s: number | null) => ({ start_s, finish_s }); // prettier-ignore
    expect(tooShortToSee([step(0, 1), step(1, 2)])).toBe(false);
    expect(tooShortToSee([step(0, 1), step(1, 1.001)])).toBe(true);
    expect(tooShortToSee([step(0, null)])).toBe(false);
    expect(tooShortToSee([])).toBe(false);
  });
});

describe("run list groups", () => {
  it("keeps single experiments first and folds a study into one group", () => {
    const groups = groupRuns([
      run("studies/q1/pipeline/d100", { study: place(100) }),
      run("studies/lost/a"),
      run("ui-1"),
      run("studies/q1/pipeline/d20", { study: place(20) }),
      run("demo/x"),
    ]);
    expect(groups.map((g) => [g.title, g.runs.length])).toEqual([
      ["Single experiments", 1],
      ["demo", 1],
      ["studies/lost", 1],
      ["Distance", 2],
    ]);
    expect(groups[3].runs[0].directory).toContain("d20");
  });
});

const detail = (id: string, extra: Partial<Detail> = {}): Detail => ({
  id,
  directory: id,
  label: id,
  summary: {
    status: "SUCCESS",
    makespan_s: 2,
    metrics: {
      completed_requests: 1,
      latency_samples: 1,
      p50_latency_s: 2,
      p95_latency_s: 2,
    },
  },
  manifest: { synthetic_hardware: true, model_level: "B", hashes: {} },
  resources: [],
  requests: [],
  artifacts: [],
  setup: [
    { label: "Scheduler", value: "fifo" },
    { label: "Delay", value: [0.02, 0.02], unit: "s" },
  ],
  tokens: {
    requests: 1,
    delivered_tokens: 9,
    ttft_s: { n: 1, p50: 4, max: 4 },
    tpot_s: { n: 1, p50: 0.5, max: 0.5 },
  },
  ...extra,
});
function show(page: React.ReactNode, details: Detail[], url = "/") {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (path: string) => {
      const found = details.find((d) => path.endsWith("/" + d.id));
      return new Response(JSON.stringify(found ?? { detail: "Missing" }), {
        status: found ? 200 : 404,
      });
    }),
  );
  render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <ThemeProvider>
        <MemoryRouter initialEntries={[url]}>{page}</MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>,
  );
}
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("comparing runs", () => {
  it("says which run is better and what differs", async () => {
    const slow = detail("slow");
    const fast = detail("fast", {
      tokens: {
        ...slow.tokens!,
        tpot_s: { n: 1, p50: 0.25, max: 0.25 },
      },
      setup: [
        { label: "Scheduler", value: "fifo" },
        { label: "Delay", value: [0.005, 0.005], unit: "s" },
      ],
    });
    show(<Compare />, [slow, fast], "/compare?runs=slow,fast");
    expect(await screen.findByText("2× faster (better)")).toBeVisible();
    // These two do not say how long their prompts were.
    expect(screen.getByText("The loads may differ.")).toBeVisible();
    const row = (name: RegExp) =>
      within(screen.getByRole("row", { name })).getAllByRole("cell");
    expect(row(/^Delay/).map((c) => c.textContent)).toEqual(["20 ms", "5 ms"]);
    expect(row(/first token/)[1]).toHaveTextContent("No change");
    expect(screen.getByText(/results of a model/)).toBeVisible();
    expect(screen.queryByText(/different loads/)).toBeNull();
  });
  it("claims nothing about runs it could not read", async () => {
    show(<Compare />, [detail("a")], "/compare?runs=a,gone");
    expect(await screen.findByText("Nothing to compare")).toBeVisible();
    expect(screen.queryByText(/All listed settings are the same/)).toBeNull();
  });
  it.each([
    ["Prompt tokens per request", [64, 64], [1024, 1024], "", /64 prompt/],
    ["Model weights", 38.5e9, 3.93e9, "byte", /38.5 GB model/],
    ["Requests per batch", [1, 1], [8, 8], "", /batch of 8/],
  ])(
    "calls nothing better if %s differs",
    async (label, one, two, unit, text) => {
      const load = (value: unknown) =>
        [
          { label: "Prompt tokens per request", value: [64, 64], unit: "" },
          { label: "Tokens generated per request", value: [9, 9], unit: "" },
          { label, value, unit },
        ].reverse() as Detail["setup"];
      const slow = {
        ...detail("a").tokens!,
        ttft_s: { n: 1, p50: 60, max: 60 },
      };
      show(
        <Compare />,
        [
          detail("a", { setup: load(one) }),
          detail("b", { setup: load(two), tokens: slow }),
        ],
        "/compare?runs=a,b",
      );
      expect(await screen.findByRole("alert")).toHaveTextContent(text);
      expect(
        screen.getByText("15× slower, with a different load"),
      ).toBeVisible();
      expect(screen.queryByText(/\((worse|better)\)/)).toBeNull();
      expect(
        screen.getAllByRole("row", { name: new RegExp("^" + label) }),
      ).not.toHaveLength(0);
    },
  );
  it("warns when the loads differ and never invents a missing value", async () => {
    const a = detail("a"),
      b = detail("b", { tokens: null });
    b.summary = {
      ...b.summary,
      metrics: { ...b.summary.metrics, completed_requests: 4 },
    };
    show(<Compare />, [a, b], "/compare?runs=a,b");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "different loads",
    );
    const cells = within(
      screen.getByRole("row", { name: /first token/ }),
    ).getAllByRole("cell");
    expect(cells[1]).toHaveTextContent("N/ACannot compare");
  });
});

describe("the load of a run", () => {
  const load = (asked: number, delivered: number, batch?: number, left = 0) =>
    shortLoad({
      metrics: { completed_requests: asked - left, unfinished_requests: left },
      tokens: { batch_size: batch, delivered_tokens: delivered },
    } as unknown as Run);
  it("counts requests as their users do, with the tokens of each", () => {
    expect(load(1, 130, 2)).toBe("1 batch of 2 requests, 65 output tokens");
    expect(load(4, 780, 3)).toBe("4 batches of 3 requests, 65 output tokens");
    expect(load(2, 130)).toBe("2 requests, 65 output tokens");
    // No length that all of them share.
    expect(load(2, 101)).toBe("2 requests, 101 output tokens in total");
    expect(load(2, 100, 1, 1)).toBe("2 requests, 100 output tokens in total");
  });
});

describe("run overview", () => {
  it("leads with token times and does not present one request as a tail", () => {
    const split = {
      scope: "token" as const,
      seconds: 0.5,
      intervals: 8,
      parts: [
        { key: "computing", label: "Computing", definition: "", seconds: 0.4 },
        { key: "delay", label: "Waiting", definition: "", seconds: 0.1 },
      ],
    };
    show(
      <RunOverview
        detail={detail("one", { time_split: split })}
        onTrace={() => {}}
      />,
      [],
    );
    expect(screen.getByText("4 s")).toBeVisible();
    expect(screen.getByText("After the first token, 2 tokens/s")).toBeVisible();
    expect(
      screen.getByRole("img", { name: "Computing 80%, Waiting 20%" }),
    ).toBeVisible();
    expect(
      screen.getByText("Not shown: 1 finished, at least 20 needed"),
    ).toBeInTheDocument();
    expect(screen.getByText(/^No limits to check/)).toBeVisible();
  });
  it("tells the waiting for a dropped link from moving data", () => {
    const parts = [
      { key: "moving", label: "Moving data", definition: "", seconds: 1 },
      { key: "down", label: "Link down", definition: "", seconds: 3 },
    ];
    show(
      <RunOverview
        detail={detail("one", {
          time_split: { scope: "run", seconds: 4, intervals: 1, parts },
        })}
        onTrace={() => {}}
      />,
      [],
    );
    expect(
      screen.getByRole("img", { name: "Moving data 25%, Link down 75%" }),
    ).toBeVisible();
    expect(screen.getByText("Total")).toBeVisible();
  });
  it("says assumptions in plain words and keeps the stored wording", () => {
    const stored =
      "Nonpreemptive fixed-duration kernels; exclusive kernel memory groups.";
    const base = detail("a");
    show(
      <RunOverview
        detail={{
          ...base,
          summary: { ...base.summary, assumptions: [stored, "Other."] },
          data_moved: { between_hosts: 1000, inside_hosts: 2000 },
        }}
        onTrace={() => {}}
      />,
      [],
    );
    expect(
      screen.getByText(/A computing step is never interrupted/),
    ).toBeVisible();
    // Wording without a translation is shown as it is.
    expect(screen.getAllByText("Other.")[0]).toBeVisible();
    expect(screen.getByText(stored)).not.toBeVisible();
    expect(
      screen.getByText("Data sent between hosts, over the network")
        .nextElementSibling,
    ).toHaveTextContent("1,000 B");
  });
  it("does not pass public figures off as a measurement", () => {
    const base = detail("a");
    show(
      <RunOverview
        detail={{
          ...base,
          manifest: { ...base.manifest, synthetic_hardware: false },
          study: {
            id: "real",
            title: "Real",
            series: "One",
            point: 0,
            where: [],
            hardware_note: "Speeds from published benchmarks.",
          } as unknown as Detail["study"],
        }}
        onTrace={() => {}}
      />,
      [],
    );
    expect(screen.queryByText(/The hardware is synthetic/)).toBeNull();
    expect(
      screen.getByText(/nothing was measured for this run/),
    ).toHaveTextContent("Speeds from published benchmarks.");
  });
  it("takes the usual median and calls a batch a batch", () => {
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(median([3, 1, 2])).toBe(2);
    expect(median([])).toBeNull();
    const base = detail("b9x4");
    const row = (i: number) => ({
      request_id: `request${i}`,
      ttft_s: 1,
      tpot_s: 0.1,
      itl_s: [0.1],
      delivered_tokens: 18,
    });
    show(
      <RunOverview
        detail={{
          ...base,
          study: {
            id: "apart",
            title: "Apart",
            series: "2 × 1 desktop",
            point: 0,
            where: [],
            machines: 2,
          } as unknown as Detail["study"],
          summary: {
            ...base.summary,
            metrics: { ...base.summary.metrics, latency_samples: 2 },
          },
          tokens: { ...base.tokens!, requests: 2, batch_size: 9 },
          requests: [{ latency_s: "10" }, { latency_s: "30" }],
          llm_metrics: { requests: [row(0), row(1)], output_tokens_per_s: 1 },
        }}
        onTrace={() => {}}
      />,
      [],
    );
    expect(screen.getByText("Batch 1 (9 requests)")).toBeVisible();
    expect(screen.getByText("Tokens of the whole batch")).toBeVisible();
    expect(screen.getAllByText("9 requests × 2")).toHaveLength(2);
    // The study counts two machines, the run has one of them.
    expect(
      screen.getByText("One of 2 equal machines is simulated.").parentElement,
    ).toHaveTextContent(
      "for “2 × 1 desktop” the study counts the requests in progress and the total speeds of all 2 together",
    );
    expect(screen.queryByText("request1")).toBeNull();
    expect(
      screen.getByText("Batch latency, median").nextElementSibling,
    ).toHaveTextContent("20 s");
  });
  it("puts the judged value first if it is not the median of the run", async () => {
    const batch = detail("b3x4", {
      study: {
        id: "sharing",
        title: "Sharing",
        series: "Two desktops",
        point: 0,
        where: [],
      } as unknown as Detail["study"],
      tokens: {
        requests: 4,
        batch_size: 3,
        delivered_tokens: 780,
        ttft_s: { n: 4, p50: 6.35, max: 9.97 },
        tpot_s: { n: 4, p50: 0.221, max: 0.274 },
      },
    });
    const study = {
      id: "sharing",
      metrics: [
        { key: "ttft_s", label: "Longest wait", unit: "s", better: "lower" },
        {
          key: "tpot_s",
          label: "Time per token",
          unit: "s",
          better: "lower",
          definition: "Measured while every request is being answered.",
        },
      ],
      thresholds: [
        {
          id: "interactive",
          label: "Interactive",
          limits: [
            { metric: "ttft_s", max: 10 },
            { metric: "tpot_s", max: 0.2 },
          ],
        },
      ],
      charts: [],
      breakdown_components: [],
      fixed: [
        { label: "Model", value: "M, 36 layers", note: "4 of 128 experts." },
        { label: "Prompt", value: 256, unit: "tokens" },
      ],
      points: [
        {
          series: "two",
          x: {},
          n_runs: 1,
          n_success: 1,
          n_failed: 0,
          stochastic: false,
          metrics: {},
          runs: [
            { status: "SUCCESS", run_id: "b3x4", ttft_s: 9.97, tpot_s: 0.194 },
          ],
        },
      ],
    };
    show(<RunOverview detail={batch} onTrace={() => {}} />, [
      { id: "sharing", study, warnings: [] } as unknown as Detail,
    ]);
    expect(
      await screen.findByText(
        /Longest wait 9.97 s \(at most 10 s\) and Time per token 194 ms \(at most 200 ms\)/,
      ),
    ).toBeVisible();
    expect(
      screen.getByText("Model in this study").parentElement,
    ).toHaveTextContent("M, 36 layers4 of 128 experts.");
    const [wait, token] = ["9.97 s", "194 ms"].map(
      (value) => screen.getByText(value, { selector: "strong" }).parentElement!,
    );
    expect(wait).toHaveTextContent("Longest wait");
    expect(wait).toHaveTextContent(
      "All waits: 6.35 s, median of 4 batches; slowest 9.97 s.",
    );
    expect(token).toHaveTextContent("Time per token");
    expect(token).toHaveTextContent(
      "Measured while every request is being answered. 5.15 tokens/s for each of the 3 requests in a batch. The limits below are checked on this.",
    );
    expect(token).toHaveTextContent(
      "Averaged over whole answers, as in the TPOT column below: 221 ms, median of 4 batches; slowest 274 ms. Those are longer because they include the stalls while the prompts of other batches are processed. The large number leaves the stalls out.",
    );
    // No other large number competes with the judged one.
    expect(screen.queryByText("221 ms", { selector: "strong" })).toBeNull();
    cleanup();
    // A run that stopped has medians, but not the figures that the limits are checked on.
    const stopped = structuredClone(study);
    stopped.points[0].runs = [
      { status: "NO_PROGRESS", run_id: "b3x4" },
    ] as unknown as (typeof study.points)[0]["runs"];
    show(
      <RunOverview
        detail={{
          ...batch,
          summary: { ...batch.summary, status: "NO_PROGRESS" },
        }}
        onTrace={() => {}}
      />,
      [
        {
          id: "sharing",
          study: stopped,
          warnings: [],
        } as unknown as Detail,
      ],
    );
    expect(await screen.findByText(/have no value/)).toBeVisible();
    expect(screen.queryByText("6.35 s")).toBeNull();
    expect(screen.queryByText(/Time to first token \(TTFT\)/)).toBeNull();
  });
  it("takes the figures of a run on slower devices and says what it is", async () => {
    const slow = detail("s1", {
      study: {
        id: "many",
        title: "Many",
        status: "pilot",
        series: "Four",
        point: 0,
        where: [],
        slow: true,
      },
      setup: [{ label: "Prompt tokens per request", value: 1 }],
      tokens: {
        requests: 2,
        batch_size: 1,
        delivered_tokens: 16,
        ttft_s: { n: 2, p50: 1, max: 1 },
        tpot_s: { n: 2, p50: 0.5, max: 0.5 },
      },
    });
    const metric = (key: string, label: string) => ({
      key,
      label,
      unit: "token/s",
      better: "higher",
      definition: key === "total_slow" ? "Every step takes longer." : null,
    });
    const study = {
      id: "many",
      metrics: [
        metric("speed", "Speed per user"),
        metric("total", "Total speed"),
        metric("speed_slow", "Speed per user, slower"),
        metric("total_slow", "Total speed, slower"),
      ],
      thresholds: [
        { id: "t", label: "Talk", limits: [{ metric: "speed", min: 5 }] },
      ],
      breakdown_components: [],
      fixed: [],
      charts: [
        {
          id: "c",
          kind: "tradeoff",
          x: "speed",
          metric: "total",
          slow: { x: "speed_slow", metric: "total_slow" },
          where: {},
        },
      ],
      points: [
        {
          series: "four",
          x: {},
          n_runs: 1,
          n_success: 1,
          n_failed: 0,
          stochastic: false,
          metrics: {},
          runs: [{ status: "SUCCESS", run_id: null, speed: 6, total: 60 }],
          slow_runs: [
            { status: "SUCCESS", run_id: "s1", speed_slow: 4, total_slow: 40 },
          ],
        },
      ],
    };
    show(<RunOverview detail={slow} onTrace={() => {}} />, [
      { id: "many", study, warnings: [] } as unknown as Detail,
    ]);
    expect(
      await screen.findByText(
        /Speed per user 4 tokens\/s \(at least 5 tokens\/s\)/,
      ),
    ).toBeVisible();
    expect(screen.getByText(/This run has slower devices/)).toBeVisible();
    expect(screen.getByText(/Every step takes longer/)).toBeVisible();
    expect(screen.getByText(/In the charts of the study/)).toHaveTextContent(
      "Total speed 40 tokens/s",
    );
    expect(screen.getByText(/The prompt has one token only/)).toBeVisible();
    expect(screen.queryByText(/No limits to check/)).toBeNull();
  });
  it("puts the failure before any number", () => {
    const failed = detail("failed", {
      tokens: null,
      failure: {
        initial_allocations: {
          ram0: { free_bytes: 1024, required_bytes: 2048 },
        },
      },
    });
    failed.summary = {
      status: "NO_PROGRESS",
      failure_reason: "INITIAL_CAPACITY_BLOCKED",
      metrics: {},
    };
    show(<RunOverview detail={failed} onTrace={() => {}} />, []);
    expect(screen.getAllByRole("heading").map((h) => h.textContent)[0]).toBe(
      "This run did not finish",
    );
    expect(screen.getByText(/does not fit, so nothing ran/)).toBeVisible();
    expect(screen.getByText(/2 KiB needed, 1 KiB free/)).toBeVisible();
    expect(screen.getByText("INITIAL_CAPACITY_BLOCKED")).toBeVisible();
    expect(screen.getAllByText("N/A").length).toBeGreaterThan(0);
  });
});
