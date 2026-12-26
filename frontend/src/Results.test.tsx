import { act, cleanup, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { fireEvent } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { StudyCatalog, StudyResponse } from "./study";

// The canvas cannot run here; everything else on the page can.
const drawn = vi.hoisted(() => ({ option: null as any, click: null as any }));
vi.mock("./Charts", () => ({
  Chart: ({
    label,
    option,
    onClick,
  }: {
    label: string;
    option: unknown;
    onClick: unknown;
  }) => {
    drawn.option = option;
    drawn.click = onClick;
    return <div role="img" aria-label={label} />;
  },
}));
import { Results } from "./Results";
import { Explained } from "./ui";
import { DeviceFigures } from "./Devices";
import { kept, LineStyles, SeriesMark } from "./StudyCharts";

const run = { seed: 4, status: "SUCCESS", command: "uv run one --seed 4" };
const study = (): StudyResponse => ({
  warnings: [],
  study: {
    id: "latency",
    title: "Latency",
    question: "How does latency change token time?",
    question_ids: ["Q1"],
    status: "final",
    synthetic_hardware: true,
    provenance: {},
    variables: [
      { key: "latency_ms", label: "Latency", unit: "ms" },
      { key: "rate", label: "Rate", unit: "Mbit/s" },
    ],
    metrics: [{ key: "tpot_s", label: "TPOT", unit: "s", better: "lower" }],
    series: [
      { key: "pipeline", label: "Pipeline", role: "candidate" },
      { key: "single", label: "Single", role: "baseline" },
    ],
    thresholds: [
      {
        id: "interactive",
        label: "Interactive",
        limits: [{ metric: "tpot_s", max: 0.2 }],
      },
    ],
    threshold_statistic: "p95",
    fixed: [],
    assumptions: [],
    limitations: [],
    charts: [
      {
        id: "map",
        title: "Latency decides",
        kind: "heatmap",
        metric: "tpot_s",
        x: "latency_ms",
        y: "rate",
        where: {},
        x_scale: "linear",
        y_scale: "linear",
      },
    ],
    breakdown_components: [],
    points: [
      {
        series: "pipeline",
        x: { latency_ms: 20, rate: 100 },
        n_runs: 1,
        n_success: 1,
        n_failed: 0,
        stochastic: false,
        metrics: { tpot_s: { n: 1, p50: 0.1 } },
        runs: [{ ...run, run_id: "abc", tpot_s: 0.1 }],
      },
      {
        series: "pipeline",
        x: { latency_ms: 90, rate: 100 },
        n_runs: 1,
        n_success: 0,
        n_failed: 1,
        stochastic: false,
        metrics: { tpot_s: null },
        runs: [
          {
            ...run,
            status: "TRUNCATED",
            failure_reason: "Too long",
            run_id: null,
          },
        ],
      },
    ],
    predictions: [],
  },
});
const catalog = (): StudyCatalog => ({
  directory: "/somewhere",
  studies: ["latency"],
  problems: [],
  index: {
    status: "final",
    question: "Is it worth it?",
    answer: "Only nearby.",
    outcome: "mixed",
    synthetic_note: "Figures are assumed.",
    glossary: [{ term: "TPOT", definition: "Gap between tokens." }],
    questions: [
      {
        id: "Q1",
        label: "Usability",
        question: "When is it usable?",
        answer: "Below 50 ms.",
        outcome: "mixed",
        confidence: "low",
        confidence_note: "One run each.",
        explanations: [
          { text: "Every hop waits once.", basis: "simulation" },
          { text: "A lost device costs a rebuild.", basis: "calculation" },
          { text: "A new answer comes after 5 s.", basis: "program" },
        ],
        evidence: [{ study: "latency", chart: "map" }],
        assumptions: ["No failures."],
        limitations: ["Not measured."],
      },
      {
        id: "Q2",
        label: "Benefit",
        question: "Is it better?",
        answer: null,
        outcome: "open",
        confidence: "none",
        explanations: [],
        evidence: [{ study: "lost", chart: null }],
        assumptions: [],
        limitations: [],
      },
    ],
  },
});
function show(
  index: StudyCatalog,
  response?: StudyResponse | Record<string, StudyResponse>,
  address = "/",
) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const id = url.split("/").at(-1)!;
      const body =
        url === "/api/studies"
          ? index
          : response && id in response
            ? (response as Record<string, StudyResponse>)[id]
            : response;
      return new Response(JSON.stringify(body ?? { detail: "broken file" }), {
        status: body ? 200 : 422,
      });
    }),
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[address]}>
        <Results />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("results page", () => {
  it("states the answer, how sure it is and what it rests on", async () => {
    show(catalog(), study());
    expect(
      await screen.findByRole("heading", { name: "Is it worth it?" }),
    ).toBeVisible();
    expect(screen.getByText("Only nearby.")).toBeVisible();
    expect(screen.getByText("Figures are assumed.")).toBeVisible();
    expect(screen.getByText("One run each.", { exact: false })).toBeVisible();
    expect(screen.getByText("No failures.")).toBeVisible();
    expect(screen.getByText("Not measured.")).toBeVisible();
    const why = screen.getByText("A lost device costs a rebuild.");
    expect(why).not.toBeVisible();
    fireEvent.click(screen.getByText("Why is that?"));
    expect(why).toBeVisible();
    expect(why.parentElement).toHaveTextContent("Calculated, not simulated");
    const measured = screen.getByText("A new answer comes after 5 s.");
    expect(measured.parentElement).toHaveTextContent(/^Measured with our own program, on one computer/); // prettier-ignore
    expect(
      screen.getByText("Every hop waits once.").closest("aside"),
    ).toBeNull();
    expect(screen.queryByText(/Example data/)).toBeNull();
  });
  it("tells real products from assumed devices and how close the simulation is", async () => {
    const index = catalog();
    const [first, second] = index.index!.questions;
    first.group = "Real";
    second.group = "Sensitivity analysis";
    index.index!.glossary.push({
      term: "Desktop",
      definition: "Assumed figures.",
      questions: ["Q2"],
    });
    const from = (value: number, unit: string) => ({
      value,
      unit,
      basis: "benchmark" as const,
      sources: ["thread"],
      nominal: 120,
    });
    const row = {
      devices: ["mini"],
      setup: "One Mac mini",
      model: "7B",
      metric: "Decode speed",
      unit: "token/s",
      sources: ["thread"],
      used_for_calibration: true,
    };
    index.devices = {
      sources: {
        thread: { title: "Thread", url: "https://example.org/1", note: "one user's measurement" }, // prettier-ignore
      },
      devices: [
        {
          key: "mini",
          name: "Mac mini",
          parts: [
            {
              label: "Whole device",
              memory: { value: 12, unit: "GiB", basis: "assumed", note: "4 left to the system." }, // prettier-ignore
              bandwidth: from(100, "GB/s"),
            },
          ],
          other: [],
        },
      ],
      checks: [{ ...row, measured: 20, simulated: 20 }],
    };
    const response = study();
    response.study.synthetic_hardware = false;
    response.study.hardware_basis = {
      kind: "public_benchmarks",
      note: "From published benchmarks.",
      devices: ["mini"],
    };
    const { unmount } = show(index, response);
    expect(
      await screen.findByText("Which devices are these? (1 real product)"),
    ).toBeVisible();
    expect(screen.queryByText(/Simulated on synthetic hardware/)).toBeNull();
    expect(screen.getByText("12 GiB (12.9 GB)")).toBeInTheDocument();
    expect(screen.getByText("maker states 120 GB/s")).toBeInTheDocument();
    expect(screen.getByText(/values for them/)).toHaveTextContent(
      "The simulation used 2 values for them: 1 from public sources, 1 assumed.",
    );
    const [source] = screen.getAllByRole("link", { name: "Source 1: Thread" });
    expect(source).toHaveTextContent("[1]");
    expect(source).toHaveAttribute("href", "https://example.org/1");
    expect(
      screen.getAllByText(/: one user's measurement/)[0],
    ).toHaveTextContent("[1] Thread: one user's measurement");
    // A measurement that the figures were fitted to is no test of them.
    expect(screen.getByText(/none is left to check them/)).toBeInTheDocument();
    expect(
      within(screen.getByLabelText("Terms used on this page")).queryByText(
        "Desktop",
      ),
    ).toBeNull();
    expect(
      within(
        screen.getByLabelText("Terms used in Sensitivity analysis"),
      ).getByText("Desktop"),
    ).toBeVisible();
    unmount();
    index.devices.checks_note = "Another test used formulas.";
    // A group of checks named like another question is linked with it both ways.
    index.devices.checks.push({ ...row, group: "Benefit", used_for_calibration: false, measured: 10, simulated: 10 }); // prettier-ignore
    index.devices.checks.push({ ...row, used_for_calibration: false, measured: 10, simulated: 9 }); // prettier-ignore
    show(index, response);
    expect(
      await screen.findByText(
        /Of 1 published measurement .* too fast on 0, too slow on 1 and about right on 0/,
      ),
    ).toBeVisible();
    const back = screen.getByRole("link", { name: "To question Q2" });
    expect(back).toHaveAttribute("href", "/#Q2");
    expect(back.closest("tr")).toHaveAttribute("id", "checks-benefit");
    const note = screen.getByText("Another test used formulas.");
    expect(note).not.toBeVisible();
    fireEvent.click(screen.getByText(/^Other checks that the texts mention/));
    expect(note).toBeVisible();
    // The size of the misses is in sight without opening the table.
    const summary = screen.getByText(/^Results by kind of measurement/);
    expect(summary).toBeVisible();
    expect(summary).toHaveTextContent(
      "largest misses first: 1.11× too slow to about right",
    );
    expect(back).not.toBeVisible();
    fireEvent.click(summary);
    expect(back).toBeVisible();
    expect(
      screen.getAllByText("calculated, not simulated")[0].closest("details"),
    ).not.toBeNull();
  });
  it("folds the questions on assumed devices until they are asked for", async () => {
    const scroll = vi.fn();
    Element.prototype.scrollIntoView = scroll;
    const index = catalog();
    const [first, second] = index.index!.questions;
    index.studies = ["latency", "real"];
    Object.assign(first, { answer: "Below 50 ms. Above it is not." });
    Object.assign(second, {
      answer: "Yes. On real products.",
      evidence: [{ study: "real", chart: "map", main: true }],
    });
    const real = study();
    Object.assign(real.study, {
      id: "real",
      synthetic_hardware: false,
      hardware_basis: { kind: "public_benchmarks", note: "", devices: [] },
    });
    const both = { latency: study(), real } as Record<string, StudyResponse>;
    show(index, both, "/");
    const open = await screen.findByRole("button", { name: /^Open Q1: / });
    const section = within(open.closest("section")!);
    // The conclusion stays: question, outcome, confidence and the first sentence.
    expect(section.getByText("Below 50 ms.")).toBeVisible();
    expect(section.getByText("Depends on conditions")).toBeVisible();
    expect(section.queryByText("Above it is not.")).toBeNull();
    expect(section.queryByText("Latency decides")).toBeNull();
    // Real products are not folded.
    expect(screen.getByText("On real products.")).toBeVisible();
    expect(screen.queryByRole("button", { name: /Q2/ })).toBeNull();
    fireEvent.click(open);
    expect(section.getByText("Above it is not.")).toBeVisible();
    fireEvent.click(section.getByRole("button", { name: "Fold Q1 again" }));
    expect(section.queryByText("Above it is not.")).toBeNull();
    // So does its entry in the list of questions, also after folding it by hand.
    fireEvent.click(screen.getByRole("link", { name: /^Q1/ }));
    expect(section.getByText("Above it is not.")).toBeVisible();
    expect(section.getByText("Latency decides")).toBeVisible();
    cleanup();
    for (const [address, id] of [
      ["/#Q1", "Q1"],
      ["/#study-latency", "figure-latency-map"],
      ["/#figure-latency-map", "figure-latency-map"],
    ]) {
      show(index, both, address);
      expect(
        await screen.findByRole("button", { name: "Fold Q1 again" }),
      ).toBeVisible();
      expect(scroll.mock.contexts.at(-1)).toHaveAttribute("id", id);
      cleanup();
    }
  });
  it("compares medians and tails of random runs apart, and names them", async () => {
    const response = study();
    const s = response.study;
    s.charts = [{ ...s.charts[0], kind: "line", y: null }];
    const runs = Array.from({ length: 300 }, () => ({ ...run, tpot_s: 0.16 }));
    s.points = [
      {
        series: "pipeline",
        x: { latency_ms: 20, rate: 100 },
        n_runs: 300,
        n_success: 300,
        n_failed: 0,
        stochastic: true,
        metrics: { tpot_s: { n: 300, p50: 0.16, p95: 26, min: 0.1, max: 90 } },
        runs,
      },
      {
        ...s.points[0],
        series: "single",
        metrics: { tpot_s: { n: 1, p50: 0.4 } },
      },
    ];
    show(catalog(), response);
    expect(
      await screen.findByText("Median: 2.5× faster than Single", {
        selector: "strong",
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByText("95th percentile: 65× slower than Single", {
        selector: "strong",
      }),
    ).toBeInTheDocument();
  });
  it("says that a calculated value has no run", async () => {
    const response = study();
    const [point] = response.study.points;
    response.study.metrics.push({
      key: "slowed",
      label: "Slowed",
      unit: "×",
      better: "higher",
      definition: "Worked out with a formula.",
    });
    point.metrics.slowed = { n: 0, p50: 1.8 };
    show(catalog(), response);
    fireEvent.click(await screen.findByRole("button", { name: /^20 ms/ }));
    const panel = within(
      screen.getByRole("region", { name: "Selected point" }),
    );
    expect(panel.getByText("Calculated, no run")).toBeVisible();
    fireEvent.click(
      panel.getByText("How the calculated values were worked out"),
    );
    expect(panel.getByText(/Worked out with a formula/)).toBeVisible();
    expect(panel.queryByText("N/A")).toBeNull();
  });
  it("keeps the main evidence open and lists the rest", async () => {
    const index = catalog();
    const response = study();
    const [chart] = response.study.charts;
    response.study.charts = ["One", "Two", "Three"].map((title) => ({
      ...chart,
      id: title,
      title,
    }));
    index.index!.questions[0].evidence = [
      { study: "latency", chart: "One" },
      { study: "latency", chart: "Two", main: true },
      { study: "latency", chart: "Three" },
    ];
    show(index, response);
    expect(
      await screen.findByText("More evidence (2 charts from 1 study)"),
    ).toBeVisible();
    // Only the open one is drawn; the others are titles until they are opened.
    expect(
      screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent),
    ).toEqual(["Two", "More evidence (2 charts from 1 study)"]);
  });
  it("shows the best setting of a tradeoff, and the run on slower devices", async () => {
    const response = study();
    const value = (v: number) => ({ n: 1, p50: v });
    const metric = (
      key: string,
      label: string,
      unit: string,
      down = false,
    ) => ({
      key,
      label,
      unit,
      better: down ? ("lower" as const) : ("higher" as const),
    });
    Object.assign(response.study, {
      metrics: [
        metric("speed", "Speed per user", "token/s"),
        metric("cost", "Electricity", "USD", true),
        metric("speed_slow", "Speed per user, slow", "token/s"),
        metric("cost_slow", "Electricity, slow", "USD", true),
      ],
      series: [
        { key: "pipeline", label: "Pipeline", role: "candidate" },
        {
          key: "center",
          label: "Data center, graphics cards only",
          role: "reference",
          definition: "The median request.",
        },
      ],
      thresholds: [
        {
          id: "interactive",
          label: "Interactive",
          limits: [{ metric: "speed", min: 5 }],
        },
      ],
      limiters: [{ key: "delay", label: "Delay" }],
      limiters_basis: "simulation",
      charts: [
        {
          id: "map",
          title: "Sharing costs more",
          kind: "tradeoff",
          x: "speed",
          metric: "cost",
          curves: "latency_ms",
          slow: { x: "speed_slow", metric: "cost_slow" },
          where: {},
          x_scale: "log",
          y_scale: "log",
          reference_lines: [{ y: 3, label: "API price", note: "With profit." }],
        },
      ],
      points: [
        ...[
          [6, 2],
          [8, 4],
          [5.5, 3],
        ].map(([speed, cost]) => ({
          series: "pipeline",
          x: { latency_ms: 30 },
          n_runs: 1,
          n_success: 1,
          n_failed: 0,
          stochastic: false,
          metrics: {
            speed: value(speed),
            cost: value(cost),
            speed_slow: value(speed * 0.7),
            cost_slow: value(cost * 1.5),
          },
          limited_by: "delay",
          limited_by_slow: "delay",
          runs: [{ status: "SUCCESS", command: "as simulated" }],
          slow_runs: [{ status: "SUCCESS", command: "slower" }],
        })),
        {
          series: "center",
          x: {},
          n_runs: 0,
          n_success: 0,
          n_failed: 0,
          stochastic: false,
          basis: "published",
          metrics: { speed: value(10), cost: value(1) },
          runs: [],
        },
      ],
    });
    show(catalog(), response);
    const row = async (name: RegExp) =>
      (await screen.findAllByRole("row", { name }))[0];
    const own = await row(/^30 ms/);
    expect(own).toHaveTextContent("2 USD");
    expect(own).toHaveTextContent(
      "2× that of data center, graphics cards only",
    );
    expect(own).toHaveTextContent("with slower devices: 6 USD");
    expect(own).toHaveTextContent("limited by: delay");
    expect(await row(/^Data center/)).toHaveTextContent("1 USD");
    expect(screen.getByText(/With profit\./)).toBeVisible();
    expect(screen.getAllByText(/The median request\./)[0]).toBeVisible();
    expect(
      screen.getByText(/A row ends where no tested setting reaches further/),
    ).toBeVisible();
    fireEvent.click(
      screen.getByRole("button", { name: "With slower devices" }),
    );
    expect(await row(/^30 ms/)).toHaveTextContent("as simulated: 2 USD");
    const shown = drawn.option.series.flatMap((s: any) =>
      s.data.flatMap((d: any) => (d.index === undefined ? [] : [d.index])),
    );
    expect(shown).toHaveLength(4);
    fireEvent.click(screen.getByText("All values in this chart (4 points)"));
    expect(screen.getByText("Published, no run")).toBeVisible();
    fireEvent.click(screen.getAllByRole("button", { name: "Runs" })[0]);
    const panel = screen.getByRole("region", { name: "Selected point" });
    expect(within(panel).getByText("slower")).toBeVisible();
    expect(within(panel).queryByText("as simulated")).toBeNull();
  });
  it("keeps what the reader chose, also where there is no result", async () => {
    const { study: s, warnings } = study();
    const at = (load: string, place: string) => ({
      ...s.points[0],
      series: "pipeline",
      x: { latency_ms: 5, load, place },
    });
    s.variables.push({ key: "load", label: "Requests", unit: "" }, { key: "place", label: "Place", unit: "" }); // prettier-ignore
    s.points = [at("one", "home"), at("many", "home"), at("one", "away")];
    s.charts = [
      {
        ...s.charts[0],
        title: "Token time",
        kind: "line",
        where: {},
        choose: [
          { where: { load: "one", place: "home" }, title: "One is fast" },
          { where: { load: "many", place: "home" }, title: "Many are slow" },
          { where: { load: "one", place: "away" } },
          { where: { load: "many", place: "away" }, missing: "The model does not fit there." }, // prettier-ignore
          { where: { load: "most", place: "home" }, title: "Most" },
        ],
      },
    ];
    const index = catalog();
    index.index!.questions = [
      { ...index.index!.questions[0], evidence: [{ study: s.id, chart: s.charts[0].id, main: true }] }, // prettier-ignore
    ];
    show(index, { study: s, warnings });
    expect(
      await screen.findByRole("heading", { name: "One is fast" }),
    ).toBeVisible();
    const pick = (group: string, name: string) =>
      fireEvent.click(
        within(screen.getByRole("group", { name: group })).getByText(name),
      );
    pick("Requests", "many");
    expect(screen.getByRole("heading", { name: "Many are slow" })).toBeVisible(); // prettier-ignore
    pick("Place", "away");
    // No result, and the choice stays with its reason.
    expect(screen.getByRole("heading", { name: "Token time" })).toBeVisible();
    expect(screen.getByText("The model does not fit there.")).toBeVisible();
    for (const name of ["many", "away"])
      expect(screen.getByRole("button", { name })).toHaveAttribute("aria-pressed", "true"); // prettier-ignore
    expect(screen.queryByRole("img")).toBeNull();
    pick("Requests", "most");
    expect(screen.getByText("This combination was not studied.")).toBeVisible();
    pick("Requests", "one");
    expect(screen.queryByText(/No result for this/)).toBeNull();
    expect(screen.getByRole("img")).toBeVisible();
  });
  it("shows the other values of a point and does not decide between them", async () => {
    const { study: s, warnings } = study();
    const [metric] = s.metrics;
    const stat = (v: number) => ({ mean: v, p50: v, min: v, max: v, n: 1 });
    const [first] = s.points;
    s.points = [
      {
        ...first,
        stochastic: false,
        metrics: { [metric.key]: stat(0.1) },
        also: [
          {
            key: "slower_devices",
            metrics: { [metric.key]: stat(0.3) },
            runs: [],
            basis: "calculated",
          },
        ],
      } as unknown as (typeof s.points)[number],
    ];
    s.thresholds = [{ label: "Limit", limits: [{ metric: metric.key, max: 0.2 }] }] as typeof s.thresholds; // prettier-ignore
    s.charts = [{ ...s.charts[0], kind: "line", x_scale: "category", y: metric.key, where: {} }] as typeof s.charts; // prettier-ignore
    show(catalog(), { study: s, warnings });
    expect(await screen.findByText(/Thin line:/)).toHaveTextContent(
      "Thin line: slower devices",
    );
    expect(screen.getAllByText(/Cannot tell/i).length).toBeGreaterThan(1);
    expect(screen.getAllByText(/slower devices, calculated/).length).toBeGreaterThan(0); // prettier-ignore
  });
  it("says which end of an assumed range a value stands for", async () => {
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    const { study: s, warnings } = study();
    const [metric] = s.metrics;
    const stat = (v: number) => ({ mean: v, p50: v, min: v, max: v, n: 1 });
    const quick = { key: "link_high", words: "with 1 ms for each message instead of 7", name: "1 ms a message", metrics: { [metric.key]: stat(0.1) }, runs: [], basis: "calculated" }; // prettier-ignore
    s.points = [{ ...s.points[0], stochastic: false, metrics: { [metric.key]: stat(0.3) }, main_name: "7 ms a message", also: [quick] }] as unknown as typeof s.points; // prettier-ignore
    s.series = s.series.map((x) => x.key === s.points[0].series ? { ...x, assumed: "Nobody tried it.", assumed_short: "not tried here", sources: [{ title: "A test", url: "https://example.org/test", note: "Two computers." }] } : x); // prettier-ignore
    s.thresholds = [{ label: "Limit", limits: [{ metric: metric.key, max: 0.2 }] }] as typeof s.thresholds; // prettier-ignore
    s.charts = [{ ...s.charts[0], kind: "line", x_scale: "category", y: metric.key, where: {} }] as typeof s.charts; // prettier-ignore
    const { container } = show(catalog(), { study: s, warnings });
    expect(await screen.findByText(/Thin line:/)).toHaveTextContent(
      "Thin line: 1 ms a message instead of 7 ms a message",
    );
    expect(container).toHaveTextContent(
      /with 7 ms a message is outside the limit, but within it at .* with 1 ms for each message instead of 7/,
    );
    expect(container).not.toHaveTextContent("figures of the link");
    expect(container).toHaveTextContent("not tried here, with 7 ms a message");
    expect(screen.queryByText("assumed")).toBeNull();
    const link = screen.getByRole("link", { name: "A test", hidden: true });
    expect(link).toHaveAttribute("href", "https://example.org/test");
    expect(link.closest("details")).toHaveTextContent(/^Source for “.+”A test: Two computers\.$/); // prettier-ignore
    vi.restoreAllMocks();
  });
  it("opens the parts of a token's time by link as shares", async () => {
    const { study: s, warnings } = study();
    s.variables = [{ key: "link", label: "Link", unit: "" }];
    s.breakdown_components = [{ key: "wait_s", label: "Waiting" }] as typeof s.breakdown_components; // prettier-ignore
    s.points = ["Cable", "Internet"].map((link) => ({ ...s.points[0], x: { link }, breakdown: { wait_s: link === "Cable" ? 0.02 : 30 } })) as typeof s.points; // prettier-ignore
    s.charts = [{ ...s.charts[0], kind: "breakdown", x: "link", where: {}, series: null }] as typeof s.charts; // prettier-ignore
    show(catalog(), { study: s, warnings });
    const [time, share] = [await screen.findByRole("button", { name: "Time" }), screen.getByRole("button", { name: "Share" })]; // prettier-ignore
    expect(share).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(time);
    expect(time).toHaveAttribute("aria-pressed", "true");
    expect(share).toHaveAttribute("aria-pressed", "false");
  });
  it("does not explain a thin line where the other values equal the main one", async () => {
    const { study: s, warnings } = study();
    const [metric] = s.metrics;
    const metrics = { [metric.key]: { mean: 70, p50: 70, min: 70, max: 70, n: 1 } }; // prettier-ignore
    s.points = [{ ...s.points[0], stochastic: false, metrics, also: [{ key: "slower_devices", metrics, runs: [] }] }] as unknown as typeof s.points; // prettier-ignore
    s.charts = [{ ...s.charts[0], kind: "line", x_scale: "category", y: metric.key, where: {} }] as typeof s.charts; // prettier-ignore
    show(catalog(), { study: s, warnings });
    await screen.findAllByRole("img");
    expect(screen.queryByText(/Thin line:/)).toBeNull();
  });
  it("leaves the speed limits out of a chart by link that draws something else", async () => {
    const { study: s, warnings } = study();
    const [metric] = s.metrics;
    const stat = (v: number) => ({ mean: v, p50: v, min: v, max: v, n: 1 });
    const at = (series: string, cost: number) => ({ ...s.points[0], series, stochastic: false, x: { link: "Cable" }, metrics: { [metric.key]: stat(0.1), usd: stat(cost) } }) as unknown as (typeof s.points)[number]; // prettier-ignore
    s.variables = [{ key: "link", label: "Link", unit: "" }];
    s.metrics = [...s.metrics, { key: "usd", label: "Cost", unit: "USD", better: "lower" }]; // prettier-ignore
    s.series = [{ key: "a", label: "Alone", role: "baseline" }, { key: "b", label: "Shared", role: "candidate" }] as typeof s.series; // prettier-ignore
    s.points = [at("a", 2), at("b", 1)];
    s.predictions = [];
    s.thresholds = [{ label: "Quick enough", limits: [{ metric: metric.key, max: 0.2 }] }] as typeof s.thresholds; // prettier-ignore
    s.charts = [{ ...s.charts[0], kind: "line", x: "link", metric: "usd", where: {}, series: null }] as typeof s.charts; // prettier-ignore
    const { container } = show(catalog(), { study: s, warnings });
    await screen.findByRole("img");
    const table = container.querySelector(".glance")!;
    expect(table).toHaveTextContent("2× lower than the baseline");
    expect(table).not.toHaveTextContent("Quick enough");
  });
  it("says of a share of failures which one is higher, also in charts without limits", async () => {
    const { study: s, warnings } = study();
    const stat = (v: number) => ({ mean: v, p50: v, min: v, max: v, n: 1 });
    const at = (series: string, load: number, left: number) => ({ ...s.points[0], series, stochastic: false, x: { load }, metrics: { left: stat(left) } }) as unknown as (typeof s.points)[number]; // prettier-ignore
    s.variables = [{ key: "load", label: "Load", unit: "" }];
    s.metrics = [{ key: "left", label: "Found no home", unit: "share", better: "lower" }]; // prettier-ignore
    s.series = [{ key: "a", label: "Alone", role: "baseline" }, { key: "b", label: "Shared", role: "candidate" }] as typeof s.series; // prettier-ignore
    s.points = [at("a", 1, 0.01), at("b", 1, 0.05), at("a", 2, 0.01), at("b", 2, 0)]; // prettier-ignore
    s.predictions = [];
    s.thresholds = [];
    s.charts = [{ ...s.charts[0], kind: "line", x: "load", metric: "left", where: {}, series: null }] as typeof s.charts; // prettier-ignore
    const { container } = show(catalog(), { study: s, warnings });
    await screen.findByRole("img");
    expect(container).toHaveTextContent("5× higher than Alone");
    expect(container).toHaveTextContent(
      "Lower than Alone (one of them is zero)",
    );
    expect(container).not.toHaveTextContent("a load within the limits");
  });
  /** Two ways over three links and two loads; only one link has a value of both. */
  const byLink = () => {
    // Bars of calculated points have a pattern, which needs a canvas.
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    const response = study();
    const s = response.study;
    const stat = (v: number) => ({ mean: v, p50: v, min: v, max: v, n: 1 });
    const at = (series: string, link: string, v: number, slow = v) => ({ ...s.points[0], series, stochastic: false, n_runs: 1, n_success: 1, x: { link, load: "Highest load" }, metrics: { speed: stat(v) }, also: slow === v ? [] : [{ key: "slower_devices", metrics: { speed: stat(slow) }, runs: [] }], runs: [{ ...run, batch_size: series === "a" ? 13 : 93, requests_in_flight: series === "a" ? 11 : 1 }] }) as unknown as (typeof s.points)[number]; // prettier-ignore
    s.variables = [{ key: "link", label: "Link", unit: "" }, { key: "load", label: "Load", unit: "" }]; // prettier-ignore
    s.metrics = [{ key: "speed", label: "Speed", unit: "token/s", better: "higher" }]; // prettier-ignore
    s.series = [{ key: "a", label: "Layers", role: "baseline" }, { key: "b", label: "Tensor", role: "candidate" }] as typeof s.series; // prettier-ignore
    s.points = [at("a", "Internet", 1), at("a", "Cable", 6, 4), at("a", "Fast", 7, 4), at("b", "Cable", 2), at("b", "Card", 12)]; // prettier-ignore
    Object.assign(s.points[4], { n_runs: 0, basis: "calculated", load: s.points[4].runs[0], runs: [] }); // prettier-ignore
    s.predictions = [];
    s.thresholds = [{ id: "talk", label: "Talk", limits: [{ metric: "speed", min: 5 }] }] as typeof s.thresholds; // prettier-ignore
    const chart = { ...s.charts[0], id: "one", title: "First", kind: "line", x: "link", x_scale: "category", metric: "speed", where: {}, series: null, choose: [{ where: { load: "Highest load" } }, { where: { load: "One request" }, missing: "Not studied." }] }; // prettier-ignore
    s.charts = [chart, { ...chart, id: "two", title: "Second" }] as unknown as typeof s.charts; // prettier-ignore
    s.gaps = [{ series: "a", x: { link: "Card", load: "Highest load" }, why: "impossible", reason: "The program cannot use it." }] as typeof s.gaps; // prettier-ignore
    const index = catalog();
    index.index!.questions[0].evidence = ["one", "two"].map((chart) => ({ study: s.id, chart, main: true })); // prettier-ignore
    return { index, response };
  };
  it("counts every result of a table and says which link a ratio is from", async () => {
    const { index, response } = byLink();
    const { container } = show(index, response);
    await screen.findAllByRole("img");
    const [layers, tensor] =
      container.querySelectorAll<HTMLElement>(".glance tbody tr");
    expect(layers).toHaveTextContent("Cannot tell on 2 links, no on 1");
    expect(layers).toHaveTextContent("Cannot tell: Cable and Fast (Speed)");
    expect(layers).toHaveTextContent("No: Internet (limited by Speed)");
    expect(tensor).toHaveTextContent("Yes on 1 link, no on 1");
    expect(tensor).toHaveTextContent("Yes: Card");
    expect(tensor).toHaveTextContent("On Cable: 3× lower than the baseline");
    expect(tensor).toHaveTextContent("no value on the other link");
    expect(tensor).toHaveTextContent(
      "not compared: its best value, 12 tokens/s (calculated) on Card",
    );
  });
  it("gives the requests of a load by name and repeats no text on the next chart", async () => {
    const { index, response } = byLink();
    const { container } = show(index, response);
    await screen.findAllByRole("img");
    const [one, two] = container.querySelectorAll<HTMLElement>(".figure");
    for (const chart of [one, two]) {
      expect(chart).toHaveTextContent("Requests at once here: 143 (Layers), 93 (Tensor)."); // prettier-ignore
      // The place without a bar is named in sight, its reason one click away.
      expect(within(chart).getByText("Not possible:")).toBeVisible();
      expect(within(chart).getByText(/cannot use it/)).not.toBeVisible();
    }
    // The limit has its name and value on its line, so no sentence repeats them.
    const named = drawn.option.series
      .flatMap((x: any) => x.markLine?.data ?? [])
      .map((line: any) => line.label.formatter());
    expect(named).toContain("Talk ≥ 5 tokens/s");
    for (const chart of [one, two])
      expect(chart).not.toHaveTextContent("Talk needs at least");
    fireEvent.change(screen.getByLabelText("Talk Speed limit"), {
      target: { value: "3" },
    });
    expect(two).toHaveTextContent("Talk needs at least 3 tokens/s (your limit)"); // prettier-ignore
  });
  it.each([
    [2, false],
    [3, true],
  ])(
    "repeats a prediction of %d for 2 on the next chart: %s",
    async (value, again) => {
      const { index, response } = byLink();
      response.study.predictions = [{ series: "b", metric: "speed", x: { link: "Cable", load: "Highest load" }, value }] as unknown as typeof response.study.predictions; // prettier-ignore
      const { container } = show(index, response);
      await screen.findAllByRole("img");
      const [one, two] = container.querySelectorAll<HTMLElement>(".figure");
      const said = /^Prediction against simulation/;
      expect(within(one).getByText(said)).toBeVisible();
      // It stays with the values of the chart, or in sight if the match is poor.
      if (again) expect(within(two).getByText(said)).toBeVisible();
      else expect(within(two).getByText(said)).not.toBeVisible();
    },
  );
  it("marks the point that was selected in a chart", async () => {
    const response = study();
    Object.assign(response.study.charts[0], { kind: "line", y: null });
    const { container } = show(catalog(), response);
    await screen.findByRole("img");
    // The chart library works on a copy of its data.
    const point = structuredClone(response.study.points[0]);
    act(() => drawn.click({ point }));
    expect(
      screen.getByRole("region", { name: "Selected point" }),
    ).toBeInTheDocument();
    expect(container.querySelectorAll("tr.selected")).toHaveLength(1);
  });
  it("opens the first two charts when none is marked", async () => {
    const index = catalog();
    const response = study();
    const [chart] = response.study.charts;
    response.study.charts = ["One", "Two", "Three"].map((title) => ({
      ...chart,
      id: title,
      title,
    }));
    index.index!.questions[0].evidence = [{ study: "latency", chart: null }];
    show(index, response);
    expect(
      await screen.findByText("More evidence (1 chart from 1 study)"),
    ).toBeVisible();
    expect(
      screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent),
    ).toEqual(["One", "Two", "More evidence (1 chart from 1 study)"]);
    expect(screen.getByText("Three")).not.toBeVisible();
    fireEvent.click(screen.getByText(/^More evidence/));
    expect(screen.getByText("Three")).toBeVisible();
  });
  it("marks every written answer that rests on a changed limit", async () => {
    const index = catalog();
    index.index!.questions[1].answer = "Unrelated.";
    show(index, study());
    const input = await screen.findByLabelText("Interactive TPOT limit");
    const note = /^Written for the original limits/;
    expect(screen.queryByText(note)).toBeNull();
    fireEvent.change(input, { target: { value: "0.05" } });
    // The overall answer and the first question; the second cites another study.
    const places = screen
      .getAllByText(note)
      .map((n) => n.closest("section")?.id ?? "overall");
    expect(places).toEqual(["overall", "Q1"]);
  });
  it("tells a search without a result from a run that failed", async () => {
    const response = study();
    const [, failed] = response.study.points;
    response.study.charts[0] = {
      ...response.study.charts[0],
      kind: "line",
      x: "rate",
      y: null,
      x_scale: "category",
    };
    response.study.points = [
      { ...failed, x: { rate: "Interactive" }, n_runs: 0, n_failed: 0, runs: [] }, // prettier-ignore
      { ...failed, series: "single", x: { rate: "Interactive" } },
    ];
    show(catalog(), response);
    expect(
      await screen.findByText(/no tested load is within the limits/),
    ).toHaveTextContent("Pipeline");
    expect(screen.getByText(/because no run finished/)).toHaveTextContent(
      "Single",
    );
  });
  it("puts the first sentence of an answer ahead of the others", async () => {
    const index = catalog();
    index.index!.questions[0].answer = "Below 50 ms. Above 0.2 s it is not.";
    show(index, study());
    expect(
      await screen.findByRole("heading", { name: "Below 50 ms." }),
    ).toBeVisible();
    expect(
      screen.getByText("Above 0.2 s it is not.", { selector: "li" }),
    ).toBeVisible();
  });
  it("shows shares as they are, what is needed and what is held fixed", async () => {
    const response = study();
    const s = response.study;
    const share = (mean: number) => ({
      within_interactive: {
        n: 4,
        mean,
        ci: [{ statistic: "mean", level: 0.95, low: 0, high: 1 }],
      },
    });
    s.metrics.push({
      key: "within_interactive",
      label: "Passing",
      unit: "share",
      better: "higher",
    });
    s.charts[0] = {
      ...s.charts[0],
      kind: "line",
      metric: "within_interactive",
      y: null,
      where: { rate: 100 },
    };
    const runs = Array.from({ length: 4 }, () => ({ ...run, tpot_s: 0.1 }));
    const base = {
      n_runs: 4,
      n_success: 4,
      n_failed: 0,
      stochastic: true,
      runs,
    };
    s.points = [
      {
        ...base,
        series: "pipeline",
        x: { latency_ms: 20, rate: 100 },
        metrics: share(0.5),
      },
      {
        ...base,
        series: "single",
        x: { latency_ms: 20, rate: 100 },
        metrics: share(1),
      },
    ];
    show(catalog(), response);
    expect(await screen.findByText("Needed: 95% of runs")).toBeVisible();
    // A multiple of another share would say little.
    expect(screen.queryByText(/against the baseline/)).toBeNull();
    expect(screen.getByText("Rate: 100 Mbit/s.")).toBeVisible();
    expect(screen.getByText(/the share of 4 random runs/)).toBeVisible();
  });
  it("leaves out figures that no point of a chart has", async () => {
    const response = study();
    response.study.metrics.push({ key: "cost", label: "Cost of other charts", unit: "USD", better: "lower" }); // prettier-ignore
    show(catalog(), response);
    fireEvent.click((await screen.findAllByText(/^All values in/))[0]);
    fireEvent.click(screen.getAllByRole("button", { name: /^Runs/ })[0]);
    expect(
      screen.getByRole("region", { name: "Selected point" }),
    ).toBeVisible();
    expect(screen.queryByText("Cost of other charts")).toBeNull();
    expect(screen.queryByText(/^Other figures of this setting/)).toBeNull();
  });
  it("explains the names of the limits before they are used", async () => {
    show(catalog(), study());
    fireEvent.click(await screen.findByText(/^The limits “Interactive”:/));
    const word = screen.getByText("Interactive (used in Q1):");
    expect(word).toBeVisible();
    expect(word.nextElementSibling).toHaveTextContent("TPOT at most 200 ms.");
    fireEvent.change(screen.getByLabelText("Interactive TPOT limit"), {
      target: { value: "0.5" },
    });
    expect(word.nextElementSibling).toHaveTextContent(
      "TPOT at most 500 ms (your limit; the written answers use 200 ms).",
    );
  });
  it("says what each level of confidence requires", async () => {
    show(catalog(), study());
    const list = await screen.findByLabelText("How sure an answer is");
    expect(list).toHaveTextContent("No answer here reaches this yet.");
    expect(within(list).getByText(/too few runs to decide/)).toBeVisible();
  });
  it("shows a chart once and links to it from the other question", async () => {
    const index = catalog();
    const evidence = [{ study: "latency", chart: "map", main: true }];
    for (const q of index.index!.questions) q.evidence = evidence;
    show(index, study());
    const link = await screen.findByRole("link", { name: "Latency decides" });
    expect(link).toHaveAttribute("href", "/#figure-latency-map");
    expect(link.closest("section")).toHaveAttribute("id", "Q2");
    expect(link.parentElement).toHaveTextContent("shown under Q1, Usability");
    expect(
      screen.getAllByRole("heading", { name: "Latency decides" }),
    ).toHaveLength(1);
  });
  it("opens the chart that the address points to", async () => {
    const scroll = vi.fn();
    Element.prototype.scrollIntoView = scroll;
    const index = catalog();
    const response = study();
    const [chart] = response.study.charts;
    response.study.charts = ["One", "Two", "Three"].map((title) => ({
      ...chart,
      id: title,
      title,
    }));
    index.index!.questions[0].evidence = [{ study: "latency", chart: null }];
    show(index, response, "/#figure-latency-Three");
    const folded = (await screen.findByText("Three")).closest("details")!;
    expect(folded).toHaveAttribute("open");
    expect(screen.getByText("Three")).toBeVisible();
    expect(scroll.mock.contexts[0]).toBe(folded);
    cleanup();
    // A run knows its study only; that leads to the first main chart.
    show(index, response, "/#study-latency");
    await screen.findByText("Three");
    expect(scroll.mock.contexts.at(-1)).toHaveAttribute(
      "id",
      "figure-latency-One",
    );
  });
  it("does not call a partial answer unanswered", async () => {
    const partial = catalog();
    partial.index!.outcome = "open";
    show(partial, study());
    expect(await screen.findByText("Not settled yet")).toBeVisible();
  });
  it("shows an unanswered question and missing evidence as such", async () => {
    show(catalog(), study());
    expect(
      await screen.findByRole("heading", { name: "No answer yet." }),
    ).toBeVisible();
    expect(
      screen.getByText("The evidence lost could not be found."),
    ).toBeVisible();
  });
  it("leads from a point to its seed, command and stored run", async () => {
    show(catalog(), study());
    fireEvent.click(await screen.findByRole("button", { name: /^20 ms/ }));
    const panel = within(
      screen.getByRole("region", { name: "Selected point" }),
    );
    expect(panel.getByText("uv run one --seed 4")).toBeVisible();
    expect(panel.getByRole("link", { name: "Open run" })).toHaveAttribute(
      "href",
      "/runs/abc",
    );
  });
  it("says which load a value was reached with", async () => {
    const response = study();
    Object.assign(response.study.points[0].runs[0], {
      batch_size: 11,
      requests_in_flight: 3,
    });
    show(catalog(), response);
    expect(
      await screen.findByRole("cell", { name: "3 batches of 11 requests" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^20 ms/ }));
    expect(
      within(screen.getByRole("region", { name: "Selected point" })).getByText(
        "Load: 3 batches of 11 requests",
      ),
    ).toBeVisible();
  });
  it("does not check points against the limit they were chosen by", async () => {
    const response = study();
    show(catalog(), response);
    expect(
      await screen.findAllByRole("columnheader", { name: "Interactive" }),
    ).not.toHaveLength(0);
    cleanup();
    response.study.variables[1].key = "limit";
    response.study.charts[0].y = "limit";
    for (const p of response.study.points)
      p.x = { latency_ms: p.x.latency_ms, limit: "Interactive" };
    show(catalog(), response);
    await screen.findByText("Latency decides");
    expect(
      screen.queryAllByRole("columnheader", { name: "Interactive" }),
    ).toHaveLength(0);
  });
  it("says when a point is missing because its data does not fit in memory", async () => {
    const response = study();
    const failed = response.study.points.find((p) => p.n_failed > 0)!;
    failed.runs[0].failure_reason = "INITIAL_CAPACITY_BLOCKED";
    show(catalog(), response);
    expect(
      (await screen.findAllByText(/does not fit in memory/))[0],
    ).toHaveTextContent("Pipeline");
    expect(screen.queryByText(/because no run finished/)).toBeNull();
  });
  it("keeps a failed point visible and does not link to an absent run", async () => {
    show(catalog(), study());
    fireEvent.click(await screen.findByRole("button", { name: /^90 ms/ }));
    const panel = within(
      screen.getByRole("region", { name: "Selected point" }),
    );
    expect(panel.getByText("Too long")).toBeVisible();
    expect(panel.getByText("Not stored here")).toBeVisible();
    expect(panel.getAllByText("N/A").length).toBeGreaterThan(0);
  });
  it("rechecks every point against the reader's limit and says so", async () => {
    show(catalog(), study());
    const cell = await screen.findByRole("button", { name: /^20 ms/ });
    expect(cell).toHaveAccessibleName(/Meets Interactive/);
    fireEvent.change(screen.getByLabelText("Interactive TPOT limit"), {
      target: { value: "0.05" },
    });
    expect(screen.getByRole("button", { name: /^20 ms/ })).toHaveAccessibleName(
      /Meets no limit/,
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      "written answers still refer to the original",
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Restore original limits" }),
    );
    expect(screen.getByLabelText("Interactive TPOT limit")).toHaveValue(0.2);
  });
  it("keeps the last limit while the field holds none", async () => {
    show(catalog(), study());
    const input = await screen.findByLabelText("Interactive TPOT limit");
    const type = (value: string) =>
      fireEvent.change(input, { target: { value } });
    type("0.5");
    type("");
    expect(input).toHaveValue(null);
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Enter a number above 0. Until then 500 ms still applies.",
    );
    expect(
      screen.getByText(/Interactive needs at most 500 ms \(your limit\)/),
    ).toBeVisible();
    type("0.15");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(input).toHaveValue(0.15);
  });
  it("says which charts cannot follow the reader's limits", async () => {
    const response = study();
    for (const p of response.study.points)
      p.x = { latency_ms: p.x.latency_ms, rate: "Interactive" };
    show(catalog(), response);
    const input = await screen.findByLabelText("Interactive TPOT limit");
    expect(screen.queryByText(/does not follow your limits/)).toBeNull();
    fireEvent.change(input, { target: { value: "0.5" } });
    expect(screen.getByText(/does not follow your limits/)).toHaveTextContent(
      "original Interactive limits",
    );
  });
  it("gives no range of a variable that changes nothing", async () => {
    const response = study();
    const [point] = response.study.points;
    response.study.charts = [
      { ...response.study.charts![0], kind: "line", y: null },
    ];
    response.study.points = [20, 90].map((latency_ms) => ({
      ...point,
      x: { latency_ms, rate: 100 },
      runs: [{ ...run, run_dir: "studies/latency/one" }],
    }));
    show(catalog(), response);
    expect(
      await screen.findByText(/does not depend on the latency/),
    ).toBeInTheDocument();
    expect(screen.getByText("Yes")).toBeInTheDocument();
    expect(screen.queryByText("At every tested point")).toBeNull();
  });
  it.each(["log", "category"] as const)(
    "draws a reference line on a %s axis, also far from the data",
    async (x_scale) => {
      const response = study();
      response.study.charts = [
        {
          ...response.study.charts![0],
          kind: "line",
          y: null,
          x_scale,
          reference_lines: [
            { y: 9, label: "Equally fast", above: "sharing is faster" },
          ],
        },
      ];
      show(catalog(), response);
      expect(
        await screen.findByText("9 s: Equally fast (above: sharing is faster)"),
      ).toBeInTheDocument();
      expect(
        screen.getByRole("img", {
          name: /Reference line at 9 s: Equally fast \(above: sharing is faster\)\./,
        }),
      ).toBeInTheDocument();
      expect(drawn.option.yAxis.max).toBeGreaterThan(9);
      const line = drawn.option.series.find(
        (s: any) => s.name === "Equally fast",
      ).markLine;
      expect(line.data).toEqual([{ yAxis: 9 }]);
      expect(line.lineStyle.type).toBe("solid");
      expect(line.label.formatter().split("\n")).toEqual([
        "↑ sharing is faster",
        "Equally fast",
        " ",
      ]);
    },
  );
  it("leads no line to a search that found nothing", async () => {
    const response = study();
    const [point] = response.study.points;
    response.study.charts = [
      { ...response.study.charts![0], kind: "line", y: null },
    ];
    response.study.points = [
      point,
      {
        ...point,
        x: { latency_ms: 90, rate: 100 },
        n_runs: 0,
        runs: [],
        metrics: { tpot_s: { n: 0, mean: 0 } },
      },
    ];
    show(catalog(), response);
    await screen.findByText(/Select a point to see its runs/);
    const { series, tooltip } = drawn.option;
    const of = (name: string) => series.find((s: any) => s.name === name);
    expect(of("Pipeline").data).toHaveLength(1);
    expect(of("Pipeline nothing found").data[0].value).toEqual([90, 0]);
    expect(tooltip.formatter([{ value: [90, 0] }])).toContain(
      "none within the limits",
    );
  });
  it("ranks set-ups and says which of them found nothing", async () => {
    const response = study();
    const [point] = response.study.points;
    response.study.metrics[0] = {
      ...response.study.metrics[0],
      unit: "token/s",
      better: "higher",
    };
    response.study.charts = [
      { ...response.study.charts![0], kind: "ranking", y: null },
    ];
    response.study.points = [
      { ...point, n_runs: 0, runs: [], metrics: { tpot_s: { n: 0, mean: 0 } } },
      { ...point, series: "single", metrics: { tpot_s: { n: 1, p50: 12 } } },
    ];
    show(catalog(), response);
    expect(
      await screen.findByText("Baseline: what it has to beat"),
    ).toBeInTheDocument();
    const { yAxis, xAxis, series } = drawn.option;
    expect(yAxis.data).toEqual(["Single", "Pipeline"]);
    expect(xAxis.name).toBe("TPOT (tokens/s)");
    const words = (dataIndex: number) =>
      series[0].label.formatter({ dataIndex });
    expect([words(0), words(1)]).toEqual([
      "12 tokens/s",
      "none within the limits",
    ]);
  });
  it("compares nothing where a chart only has baselines and references", async () => {
    const alone = (role: "candidate" | "reference") => {
      const response = study();
      response.study.series[0].role = role;
      response.study.points[1] = {
        ...response.study.points[0],
        series: "single",
        x: { latency_ms: 50, rate: 100 },
      };
      return response;
    };
    show(catalog(), alone("reference"));
    expect(await screen.findByText(/all limits hold/)).toBeInTheDocument();
    expect(screen.queryByText(/TPOT against/)).toBeNull();
    cleanup();
    show(catalog(), alone("candidate"));
    expect(
      await screen.findByText("No baseline at the same conditions"),
    ).toBeInTheDocument();
  });
  it("marks example data and its contradictions", async () => {
    const response = study();
    response.study.status = "example";
    response.warnings = ["pipeline: n is 3 but its runs give 2"];
    show(catalog(), response);
    expect(
      await screen.findByText("Example data, not research results."),
    ).toBeVisible();
    expect(screen.getByText("EXAMPLE DATA")).toBeInTheDocument();
    expect(
      screen.getByText(/1 problem was found in the data of this study/),
    ).toBeVisible();
  });
  it("names a study that cannot be read", async () => {
    show(catalog());
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "latency/study.json: broken file",
    );
  });
  it("explains an empty results directory", async () => {
    show({ ...catalog(), index: null, studies: [] });
    expect(
      await screen.findByRole("heading", { name: "No study results yet" }),
    ).toBeVisible();
    expect(screen.getByText(/\/somewhere/)).toBeVisible();
  });
});

it("explains terms as whole words only", () => {
  render(
    <p>
      <Explained
        text="TPOT, not STPOTS"
        terms={[{ term: "TPOT", definition: "Gap between tokens." }]}
      />
    </p>,
  );
  expect(screen.getAllByRole("tooltip", { hidden: true })).toHaveLength(1);
});

it("does not call a line a baseline because its study marks it as dashed", () => {
  const look = (stroke: "solid" | "dashed") => ({ slot: 0, variant: 0, marker: 0, stroke }); // prettier-ignore
  const slots = { narrow: look("solid"), wide: look("dashed"), alone: look("dashed") }; // prettier-ignore
  const narrow = {
    key: "narrow",
    label: "Two, 16 bits",
    role: "candidate" as const,
  };
  const wide = {
    key: "wide",
    label: "Two, 32 bits",
    role: "candidate" as const,
    dashed: true,
  };
  const alone = { key: "alone", label: "Alone", role: "baseline" as const };
  const { container, rerender } = render(
    <LineStyles series={[narrow, wide]} slots={slots} />,
  );
  expect(container).toHaveTextContent("solid: 16 bits; dashed: 32 bits.");
  // Without a common setting the names in the legend have to do.
  rerender(<LineStyles series={[narrow, { ...wide, label: "Other" }]} slots={slots} />); // prettier-ignore
  expect(container).toBeEmptyDOMElement();
  rerender(<LineStyles series={[narrow, wide, alone]} slots={slots} />);
  expect(container).toHaveTextContent(
    "dashed: a baseline, which does not share, or another setting, which its name says.",
  );
  rerender(<LineStyles series={[narrow, alone]} slots={slots} />);
  expect(container).toHaveTextContent(
    "dashed: a baseline, which does not share.",
  );
});

describe("devices of a run", () => {
  it("lists power and price of its devices with where they come from", () => {
    const file = {
      sources: { shop: { title: "Shop", url: "https://example.org/shop" } },
      devices: [
        {
          key: "desk",
          name: "Desktop",
          parts: [],
          other: [
            { label: "Power under load", value: 500, unit: "W", basis: "assumed" as const, sources: ["shop"] }, // prettier-ignore
            { label: "Price of one computer", value: 4000, unit: "USD", basis: "assumed" as const }, // prettier-ignore
          ],
        },
        { key: "other", name: "Other", parts: [], other: [] },
      ],
      checks: [],
    };
    render(<DeviceFigures keys={["desk", "missing"]} file={file} />);
    const [item] = screen.getAllByRole("listitem");
    // The explanation of "assumed" is in the text too, for screen readers.
    expect(item).toHaveTextContent(
      /^Desktop, each one in this run, as the study counts it: power under load 500 W assumed.*\[1\]; price of one computer 4,000 USD assumed.*\.$/,
    );
    expect(screen.getByRole("link", { name: "Source 1: Shop" })).toBeVisible();
    cleanup();
    const { container } = render(
      <DeviceFigures keys={["other"]} file={file} />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});

it("tells three bars of one color apart by their edge", () => {
  const slots = Object.fromEntries(
    ["own", "second", "third"].map((key, variant) => [
      key,
      { slot: 0, variant, marker: 0, stroke: "solid" as const, hollow: false },
    ]),
  );
  const { container } = render(
    <>
      {Object.keys(slots).map((key) => (
        <SeriesMark key={key} series={key} slots={slots} />
      ))}
    </>,
  );
  const looks = [...container.querySelectorAll<HTMLElement>(".swatch")].map(
    (box) => [box.style.background !== "", box.style.borderStyle],
  );
  expect(looks).toEqual([
    [true, ""],
    [false, "solid"],
    [false, "dashed"],
  ]);
});

it("keeps a number and its unit on one line of an answer", async () => {
  const { study: s, warnings } = study();
  const c = catalog();
  c.index!.answer = "It depends. Then it takes 13 s and gives 5 tokens/s.";
  show(c, { study: s, warnings });
  expect((await screen.findByText(/^Then it takes/)).textContent).toBe(
    "Then it takes 13\u00a0s and gives 5\u00a0tokens/s.",
  );
});

it("stripes the bars of an assumed series and names it once in full", async () => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  const { study: s, warnings } = study();
  const [metric] = s.metrics;
  const stat = { mean: 0.1, p50: 0.1, min: 0.1, max: 0.1, n: 1 };
  s.variables = [{ key: "link", label: "Link", unit: "" }];
  s.points = ["A cable with a long name", "Internet"].map((link) => ({ ...s.points[0], x: { link }, stochastic: false, metrics: { [metric.key]: stat } })) as typeof s.points; // prettier-ignore
  s.series = s.series.map((x) => x.key === s.points[0].series ? { ...x, assumed: "Nobody tried it.", assumed_short: "hypothetical program" } : x); // prettier-ignore
  s.charts = [{ ...s.charts[0], kind: "line", x: "link", x_scale: "category", where: {}, series: null }] as typeof s.charts; // prettier-ignore
  show(catalog(), { study: s, warnings });
  expect(await screen.findByText(/^Striped:/)).toHaveTextContent(
    "Striped: assumed",
  );
  const { series } = drawn.option;
  const values = series.find((x: any) => x.name === "values");
  const { children } = values.renderItem(null, {
    value: (i: number) => values.data[0][i],
    coord: ([x, y]: number[]) => [x, y],
  });
  const beside = children.at(-1).style.text;
  expect(beside).toContain("assumed");
  expect(beside).not.toContain("hypothetical");
  vi.restoreAllMocks();
});

it("tells the value of a bar and the rest of its range where a phone has little room", async () => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  vi.stubGlobal("innerWidth", 390);
  vi.stubGlobal("matchMedia", () => ({ matches: true, addEventListener() {}, removeEventListener() {} })); // prettier-ignore
  const { study: s, warnings } = study();
  const [metric] = s.metrics;
  metric.unit = "s";
  const stat = (v: number) => ({ mean: v, p50: v, min: v, max: v, n: 1 });
  const at = (link: string, value: number, slow: number) => ({ ...s.points[0], x: { link }, stochastic: false, metrics: { [metric.key]: stat(value) }, also: [{ key: "slower_devices", metrics: { [metric.key]: stat(slow) }, runs: [] }] }); // prettier-ignore
  s.variables = [{ key: "link", label: "Link", unit: "" }];
  s.points = [
    at("A cable with a long name", 81.4, 91.5),
    at("Another long cable name", 81.4, 71.3),
  ] as unknown as typeof s.points;
  s.charts = [{ ...s.charts![0], kind: "line", x: "link", x_scale: "category", where: {}, series: null }] as typeof s.charts; // prettier-ignore
  show(catalog(), { study: s, warnings });
  await screen.findByText(/Thin line:/);
  const values = drawn.option.series.find((x: any) => x.name === "values");
  const beside = values.data.map(
    (row: number[]) =>
      values
        .renderItem(null, {
          value: (i: number) => row[i],
          coord: (c: number[]) => c,
        }) // prettier-ignore
        .children.at(-1).style.text,
  );
  expect(beside).toEqual(["81.4 s (to 91.5 s)", "81.4 s (from 71.3 s)"]);
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("says from how many runs points are put together, and promises none for measured ones", async () => {
  const { study: s, warnings } = study();
  const [first] = s.points;
  const run = first.runs[0];
  const of = (latency_ms: number, n: number) => ({ ...first, x: { latency_ms }, stochastic: false, n_runs: n, n_success: n, n_failed: 0, runs: Array(n).fill(run), composed: n > 1 ? "Parts." : null }); // prettier-ignore
  const measured = { ...of(40, 0), basis: "published" as const };
  s.charts = [{ ...s.charts![0], kind: "line", where: {}, series: null }];
  s.points = [of(10, 1), of(20, 2), of(30, 6), measured];
  const { unmount } = show(catalog(), { study: s, warnings });
  expect(
    await screen.findByText(
      /each simulated point is a single run, or put together from 2 to 6 runs, and has no spread. Select a point to see its details/,
    ),
  ).toBeVisible();
  unmount();
  s.points = [of(10, 1), of(20, 2)];
  show(catalog(), { study: s, warnings });
  expect(
    await screen.findByText(
      /each point is a single run, or put together from two runs, and has no spread. Select a point to see its runs/,
    ),
  ).toBeVisible();
});

it("names a simulation of another kind and promises no page for its runs", async () => {
  const { study: s, warnings } = study();
  s.charts = [{ ...s.charts![0], kind: "line", where: {}, series: null }];
  const runs = s.points[0].runs.map((r) => ({ ...r, run_id: null, run_dir: null })); // prettier-ignore
  s.points = [{ ...s.points[0], runs }];
  const open = async () => {
    fireEvent.click(await screen.findByText(/^All values in this chart/));
    fireEvent.click(screen.getByRole("button", { name: "Runs" }));
    return screen.getByRole("region", { name: "Selected point" });
  };
  const { unmount } = show(catalog(), { study: s, warnings });
  expect(await open()).toHaveTextContent("Not stored here");
  expect(screen.queryByText(/no page of their own/)).toBeNull();
  unmount();
  s.simulation = { name: "Request-level simulation", note: "Each request is one job." }; // prettier-ignore
  show(catalog(), { study: s, warnings });
  const panel = await open();
  expect(screen.getByText("Request-level simulation:").closest("p")).toHaveTextContent("Request-level simulation: Each request is one job."); // prettier-ignore
  expect(panel).toHaveTextContent("Request-level simulation: these runs have no page of their own."); // prettier-ignore
  expect(panel).not.toHaveTextContent("Not stored here");
  expect(within(panel).queryByText("Run details")).toBeNull();
  for (const name of ["Seed", "Outcome", "Command to repeat it"])
    expect(within(panel).getByRole("columnheader", { name })).toBeVisible();
});

it("tells the runs of a real program from the simulation that predicted them", async () => {
  const { study: s, warnings } = study();
  const [metric] = s.metrics;
  const [first] = s.points;
  const runs = [{ ...first.runs[0], run_id: null, run_dir: null, seed: null }];
  const range = { statistic: "runs", level: 0.95, low: 0.02, high: 0.04 };
  s.simulation = { name: "Request-level simulation", note: "Each request is one job." }; // prettier-ignore
  s.series = [
    { key: "told", label: "Predicted", role: "candidate" },
    { key: "real", label: "Program", role: "candidate", measured: "One run of each list on one computer." }, // prettier-ignore
  ];
  s.metrics = [{ ...metric, key: "bad", label: "Not answered well", unit: "share", better: "lower" }]; // prettier-ignore
  s.variables = [{ key: "list", label: "List", unit: "" }];
  s.thresholds = [];
  s.predictions = [];
  s.points = [
    { ...first, series: "told", x: { list: "Quiet" }, n_runs: 200, n_success: 200, n_failed: 0, stochastic: true, metrics: { bad: { n: 200, mean: 0.03, ci: [range] } }, runs }, // prettier-ignore
    { ...first, series: "real", x: { list: "Quiet" }, n_runs: 1, n_success: 1, n_failed: 0, stochastic: false, metrics: { bad: { n: 1, p50: 0.025 } }, runs }, // prettier-ignore
  ] as typeof s.points;
  s.charts = [{ ...s.charts![0], kind: "line", x: "list", x_scale: "category", metric: "bad", where: {}, series: null }] as typeof s.charts; // prettier-ignore
  const { container } = show(catalog(), { study: s, warnings });
  fireEvent.click(await screen.findByText(/^All values in this chart/));
  expect(container).toHaveTextContent("The dots of the simulation are means of 200 random runs; the bars hold 95% of the runs."); // prettier-ignore
  expect(container).toHaveTextContent("Program, not simulated: One run of each list on one computer."); // prettier-ignore
  const [, told, real] = screen.getAllByRole("row");
  expect(told).toHaveTextContent("3%95% of runs 2% to 4%");
  expect(real).toHaveTextContent("2.5%");
  expect(real).not.toHaveTextContent("of runs");
  fireEvent.click(within(told).getByRole("button", { name: "Runs" }));
  let panel = screen.getByRole("region", { name: "Selected point" });
  expect(panel).toHaveTextContent("mean of 200 runs95% of runs 2% to 4%");
  expect(panel).toHaveTextContent("Request-level simulation: these runs have no page of their own."); // prettier-ignore
  fireEvent.click(within(real).getByRole("button", { name: "Runs" }));
  panel = screen.getByRole("region", { name: "Selected point" });
  expect(panel).toHaveTextContent("A real program ran here");
  expect(panel).not.toHaveTextContent("Request-level simulation");
  expect(within(panel).queryByText("Run details")).toBeNull();
});

it("names what is the same in every row once, above the table of values", async () => {
  const { study: s, warnings } = study();
  const at = (load: number, x: object) => ({ ...s.points[0], x: { load, ...x } }); // prettier-ignore
  s.variables = [
    { key: "load", label: "Load", unit: "" },
    { key: "delay", label: "Delay", unit: "ms" },
    { key: "place", label: "Place", unit: "" },
  ];
  s.predictions = [];
  s.charts = [{ ...s.charts![0], kind: "line", x: "load", where: {}, series: null }] as typeof s.charts; // prettier-ignore
  const open = async () => {
    fireEvent.click(await screen.findByText(/^All values in this chart/));
    const table = document.querySelector<HTMLElement>("table.values")!;
    return (name: string) => within(table).queryByRole("columnheader", { name }); // prettier-ignore
  };
  // A row without a place has "any" in its column, so that column stays.
  s.points = [at(1, { delay: 20, place: "Home" }), at(2, { delay: 20 })];
  const { unmount } = show(catalog(), { study: s, warnings });
  let column = await open();
  expect(
    screen.getByText("The same in every row: Delay: 20 ms."),
  ).toBeVisible();
  expect(column("Delay")).toBeNull();
  expect(column("Load")).toBeVisible();
  expect(column("Place")).toBeVisible();
  unmount();
  // Another choice for a point is a row too, and may be of another setting.
  s.points[0].other_settings = [{ label: "Farther", x: { load: 1, delay: 90 }, metrics: s.points[0].metrics }] as unknown as (typeof s.points)[number]["other_settings"]; // prettier-ignore
  show(catalog(), { study: s, warnings });
  column = await open();
  expect(column("Delay")).toBeVisible();
  expect(screen.queryByText(/The same in every row/)).toBeNull();
});

it("explains the method and a metric at the first chart and folds them at the next", async () => {
  const { study: s, warnings } = study();
  s.simulation = { name: "Request-level simulation", note: "One job each." };
  const chart = { ...s.charts![0], kind: "line", where: {}, series: null } as (typeof s.charts)[number]; // prettier-ignore
  s.charts = ["one", "two"].map((id) => ({ ...chart, id, title: id }));
  s.metrics = s.metrics.map((m) => m.key === chart.metric ? { ...m, definition: "Time for each token." } : m); // prettier-ignore
  const index = catalog();
  index.index!.questions[0].evidence = ["one", "two"].map((chart) => ({ study: s.id, chart, main: true })); // prettier-ignore
  show(index, { study: s, warnings });
  const [first, second] = await screen.findAllByText(/One job each\./);
  expect(first).toBeVisible();
  expect(first.closest("details")).toBeNull();
  const folded = second.closest("details")!;
  expect(folded).toHaveTextContent(/^Explained above: “.+” and “Request-level simulation”/); // prettier-ignore
  expect(folded).toHaveTextContent("Time for each token.");
  expect(folded.open).toBe(false);
  expect(screen.getAllByText(/Time for each token\./)).toHaveLength(2);
});

it("shows the mean of random runs with its interval where a study gives no median", async () => {
  const { study: s, warnings } = study();
  s.charts = [{ ...s.charts![0], kind: "line", metric: "good", where: {}, series: null }]; // prettier-ignore
  s.metrics = [{ key: "good", label: "Answered", unit: "share", better: "higher" }]; // prettier-ignore
  s.thresholds = [];
  s.simulation = { name: "Request-level simulation", note: "One job each." };
  s.predictions = [];
  const good = { n: 4, mean: 0.94, p50: null, p95: null, min: 0.9, max: 0.97, ci: [{ statistic: "mean", level: 0.95, low: 0.93, high: 0.96 }] }; // prettier-ignore
  const runs = Array.from({ length: 4 }, (_, seed) => ({ seed, status: "SUCCESS" })); // prettier-ignore
  s.points = [{ ...s.points[0], n_runs: 4, n_success: 4, n_failed: 0, stochastic: true, metrics: { good }, runs }] as unknown as typeof s.points; // prettier-ignore
  show(catalog(), { study: s, warnings });
  expect(await screen.findByText(/Dots are means of 4 random runs/)).toHaveTextContent("95% confidence interval of the mean"); // prettier-ignore
  expect(screen.queryByText(/medians|Hollow dots|Needed/)).toBeNull();
  fireEvent.click(screen.getByText(/^All values in this chart/));
  expect(screen.getByText("95% interval 93% to 96%")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Runs" }));
  expect(screen.getByRole("region", { name: "Selected point" })).toHaveTextContent("mean of 4 runs · range 90% to 97%"); // prettier-ignore
  // The whole range is drawn, not only the side of a tail that is the better one here.
  const spread = drawn.option.series.find((x: any) => x.name?.endsWith(" spread")); // prettier-ignore
  expect(spread.data[0].slice(1, 3)).toEqual([0.9, 0.97]);
  expect(spread.data[0].slice(5, 7)).toEqual([0.93, 0.96]);
});

it("speaks of machines that share a model only for runs of the engine", async () => {
  const { study: s, warnings } = study();
  s.charts = [{ ...s.charts![0], kind: "line", where: {}, series: null }];
  s.series = s.series.map((x, i) => ({ ...x, role: i ? "baseline" : "candidate" })) as typeof s.series; // prettier-ignore
  s.points = s.series.map((x) => ({ ...s.points[0], series: x.key }));
  const { container, unmount } = show(catalog(), { study: s, warnings });
  await screen.findByText(/^All values in this chart/);
  expect(container.querySelector(".line-styles")).toHaveTextContent("solid: machines that share one model"); // prettier-ignore
  unmount();
  s.points = s.points.map((p) => ({ ...p, basis: "calculated", stochastic: false, n_runs: 0, n_success: 0, n_failed: 0, runs: [] })); // prettier-ignore
  const next = show(catalog(), { study: s, warnings });
  await screen.findByText(/^All values in this chart/);
  expect(next.container.querySelector(".line-styles")).toHaveTextContent("solid: the options compared; dashed: the baseline."); // prettier-ignore
});

it("says in words that no load is good enough, also if a whole row has no value", async () => {
  const { study: s, warnings } = study();
  const [first] = s.points;
  const ci = [{ statistic: "mean", level: 0.95, low: 90, high: 110 }];
  s.series = [{ key: "good", label: "Good up to", role: "candidate" }];
  s.metrics = [{ key: "limit", label: "Load", unit: "requests/h", better: "higher" }]; // prettier-ignore
  s.variables = [{ key: "level", label: "Level", unit: "" }];
  s.thresholds = [];
  s.predictions = [];
  s.points = [{ ...first, series: "good", x: { level: "Usual" }, n_runs: 16, n_success: 16, n_failed: 0, stochastic: true, metrics: { limit: { n: 16, mean: 100, ci } } }] as typeof s.points; // prettier-ignore
  s.gaps = [{ series: "good", x: { level: "Severe" }, why: "impossible", words: "no load is good enough", reason: "Even at 1 request an hour too few are answered.", reached: 0.69, needed: 0.95 }]; // prettier-ignore
  s.charts = [{ ...s.charts![0], kind: "line", x: "level", x_scale: "category", metric: "limit", where: {}, series: null }] as typeof s.charts; // prettier-ignore
  const { container } = show(catalog(), { study: s, warnings });
  const words = await screen.findByText("No load is good enough:");
  expect(words.closest("summary")).toHaveTextContent("Good up to (Severe)");
  // No run has a limit of its own, so there is no mean and no lowest or highest run.
  expect(container).toHaveTextContent("Each dot is one value found from 16 random runs together; the shaded box"); // prettier-ignore
  expect(container).not.toHaveTextContent("lowest");
  // In the chart the words stand beside the scale, where they cannot be taken for a value.
  const { grid, series } = drawn.option;
  const place = series.find((s: any) => s.name === "Without a value");
  expect(place.data).toEqual([[1]]);
  const [plot, width] = [{ x: 100, width: 500 }, 600 + grid.right];
  const { children } = place.renderItem({ coordSys: plot }, { value: () => 1, coord: () => [0, 50], getWidth: () => width }); // prettier-ignore
  const said = children.filter((c: any) => c.type === "text");
  expect(said.map((c: any) => c.style.text)).toEqual(["no load is good enough", "at best 69%, 95% needed"]); // prettier-ignore
  for (const c of said) expect(c.style.x).toBeGreaterThan(plot.x + plot.width);
});

it("keeps the share in the name of a row together and sets no brackets inside brackets", async () => {
  expect(kept("Small ones too (on 73%)")).toBe("Small ones too (on\u00a073%)");
  const { study: s, warnings } = study();
  const [first] = s.points;
  s.metrics = [{ key: "limit", label: "Load", unit: "requests/h", better: "higher" }]; // prettier-ignore
  s.variables = [{ key: "level", label: "Level", unit: "" }];
  s.thresholds = [];
  s.predictions = [];
  s.points = [{ ...first, x: { level: "Usual (on 74%)" }, n_runs: 16, n_success: 16, n_failed: 0, stochastic: true, metrics: { limit: { n: 16, mean: 100 } } }] as typeof s.points; // prettier-ignore
  s.gaps = [{ series: first.series, x: { level: "Severe (on 47%)" }, why: "impossible", words: "no load", reason: "Too few." }]; // prettier-ignore
  s.charts = [{ ...s.charts![0], kind: "line", x: "level", x_scale: "category", metric: "limit", where: {}, series: null }] as typeof s.charts; // prettier-ignore
  show(catalog(), { study: s, warnings });
  const words = await screen.findByText("No load:");
  expect(words.closest("summary")).toHaveTextContent("Pipeline: Severe (on 47%)"); // prettier-ignore
});

it("puts the small headings of a written answer above their sentences", async () => {
  const c = catalog();
  c.index!.answer = "It works. Mostly.\n\nConditions:\nThe home is on."; // prettier-ignore
  show(c, study());
  const heading = await screen.findByRole("heading", { name: "Conditions" });
  expect(heading.nextElementSibling).toHaveTextContent(/^The home is on\.$/);
  expect(screen.getByText("It works.")).toHaveClass("answer");
  expect(screen.getByText("Mostly.").closest("ul")!.previousElementSibling).toBeNull(); // prettier-ignore
});

it("names the bar from one limit to the other and keeps the intervals", async () => {
  const { study: s, warnings } = study();
  const at = (series: string, mean: number) => ({ ...s.points[0], series, x: { level: "Usual" }, n_runs: 16, n_success: 16, n_failed: 0, stochastic: true, metrics: { limit: { n: 16, mean, ci: [{ statistic: "mean", level: 0.95, low: mean - 1, high: mean + 1 }] } } }); // prettier-ignore
  s.series = [{ key: "good", label: "Good up to", role: "candidate" }, { key: "cheap", label: "Cheaper from", role: "reference" }] as typeof s.series; // prettier-ignore
  s.metrics = [{ key: "limit", label: "Load", unit: "requests/h", better: "higher" }]; // prettier-ignore
  s.variables = [{ key: "level", label: "Level", unit: "" }];
  s.thresholds = [];
  s.predictions = [];
  s.points = [at("good", 99.4), at("cheap", 30.6)] as typeof s.points;
  s.charts = [{ ...s.charts![0], kind: "line", x: "level", x_scale: "category", metric: "limit", where: {}, series: null, range: { start: "cheap", end: "good", label: "Good and cheaper" } }] as typeof s.charts; // prettier-ignore
  const { container } = show(catalog(), { study: s, warnings });
  const bar = await screen.findByText("Good and cheaper");
  expect(bar.querySelector(".works")).not.toBeNull();
  expect(container).toHaveTextContent("point at a row to see the 95% confidence intervals"); // prettier-ignore
  // Nothing is lost by the bar: the table has each limit with its interval.
  fireEvent.click(screen.getByText(/^All values in this chart/));
  expect(container).toHaveTextContent("99.4 requests/h");
  expect(container).toHaveTextContent(/29\.6 (requests\/h )?to 31\.6/);
});
