import { cleanup, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { groupRuns } from "./Experiments";
import { Compare } from "./Compare";
import { RunOverview } from "./RunOverview";
import { shortLoad } from "./runs";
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
  it("names the value a limit was judged on if it is not the one above", async () => {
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
      breakdown_components: [],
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
    const note = screen.getByText("Judged on 194 ms").parentElement!;
    expect(note).toHaveTextContent(
      "not on the 221 ms above. Time per token: Measured while every request is being answered.",
    );
    expect(note).toHaveTextContent("includes stalls");
    // The wait was judged on the slowest batch, which the figures above already show.
    expect(screen.getAllByText(/^Judged on/)).toHaveLength(1);
    expect(screen.getByText(/median of 4 batches, slowest 274/)).toBeVisible();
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
