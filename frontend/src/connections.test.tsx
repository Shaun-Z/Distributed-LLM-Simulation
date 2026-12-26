import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Links } from "./Links";
import {
  fasterWay,
  linkRange,
  linksOf,
  linkValue,
  speedsAt,
  type LinkFile,
} from "./connections";
import { LinkMap } from "./LinkMap";
import {
  chartGaps,
  chosen,
  cutOff,
  dotsSideways,
  hidden,
  withoutResult,
  otherSettings,
  rangeWords,
  sharedSetting,
  gapReached,
  gapText,
  madeFrom,
  sideways,
  type ChartInfo,
  type Point,
  type Study,
  versions,
} from "./study";

const from = { basis: "measured" as const, sources: ["page"] };
const file: LinkFile = {
  accessed: "2026-12-22",
  sources: { page: { title: "Page", url: "https://example.org/1" } },
  links: [
    {
      key: "wifi",
      name: "Wi-Fi 6",
      short_name: "Wi-Fi 6",
      group: "Wi-Fi",
      values: {
        wire_delay_s: { value: 0.002, low: 0.001, high: 0.004, unit: "s", ...from }, // prettier-ignore
        software_delay_s: [
          { value: 0.003, unit: "s", program: "llama.cpp", machines: "Macs", includes_wire: false, ...from }, // prettier-ignore
          { value: 0.0021, unit: "s", program: "MLX", includes_wire: true, basis: "assumed", note: "As Ethernet." }, // prettier-ignore
        ],
        rate_send_Bps: { value: 65e6, unit: "B/s", ...from },
        rate_receive_Bps: { value: 65e6, unit: "B/s", ...from },
        duplex: { value: "shared", ...from },
        medium: { value: "air", ...from },
        copies: { value: null, note: "Nobody says." },
        delay_spread: { value: { median: 0.002, p99: 0.006, unit: "s" }, ...from }, // prettier-ignore
        most_computers: { value: null, note: "No ports." },
      },
    },
  ],
};

describe("links between the computers", () => {
  it("writes rates in bits and never turns a missing value into a number", () => {
    expect(linkValue(1177.5e6, "B/s")).toBe("9.42 Gbit/s");
    expect(linkValue(65e6, "B/s")).toBe("520 Mbit/s");
    expect(linkValue(124.99e6, "B/s")).toBe("1 Gbit/s");
    expect(linkValue(21.3e-6, "s")).toBe("21.3 µs");
    expect(linkValue(null, "B/s")).toBe("not found");
    const figure = { value: 1.1125e9, unit: "B/s" };
    expect(linkRange({ ...figure, high: 1.175e9 })).toBe(
      "8.9 Gbit/s to 9.4 Gbit/s",
    );
    expect(linkRange(figure)).toBeNull();
    expect(linkRange({ ...figure, low: 1.1125e9, high: 1.1125e9 })).toBeNull();
  });
  it("shows the links that the studies of a question use", () => {
    const question = { evidence: [{ study: "a" }] };
    const of = (links?: string[]) => [{ id: "a", links } as Study];
    expect(linksOf(question, of(["wifi", "lost"]), file)).toHaveLength(1);
    expect(linksOf(question, of(), file)).toHaveLength(0);
  });
  it("marks what is assumed and gives the origin of every value", () => {
    render(<Links links={file.links} file={file} />);
    fireEvent.click(screen.getByText(/Which links are these/));
    expect(
      screen.getByText(/Of 8 values, 7 come from public sources/),
    ).toHaveTextContent("and 1 is assumed");
    const row = screen.getByRole("button", { name: "Wi-Fi 6" }).closest("tr")!;
    expect(within(row).getAllByLabelText("assumed")).toHaveLength(1);
    expect(row).toHaveTextContent(
      "varies: half above 2 ms, 1 in 100 above 6 ms",
    );
    fireEvent.click(screen.getByRole("button", { name: "Wi-Fi 6" }));
    const details = screen.getByText("With MLX:").closest("ul")!;
    expect(details).toHaveTextContent("its delay is already in it");
    expect(details).toHaveTextContent("(sources give 1 ms to 4 ms)");
    expect(details).toHaveTextContent(/Data goes.*: not found. Nobody says./);
    expect(
      within(details).getAllByRole("link", { name: "Source 1: Page" })[0],
    ).toHaveAttribute("href", "https://example.org/1");
  });
  it("keeps the links without usable values apart, at the end", () => {
    const [link] = file.links;
    const rate = { value: null, unit: "B/s", note: "Nobody says." };
    const values = { ...link.values, rate_send_Bps: rate, rate_receive_Bps: rate }; // prettier-ignore
    const [mlx] = link.values.software_delay_s.slice(1);
    const like = { ...mlx, program: "A program like MLX (does not exist)", machines: "other" }; // prettier-ignore
    const known = { ...link, values: { ...link.values, software_delay_s: [like] } }; // prettier-ignore
    const { container } = render(
      <Links links={[{ ...link, key: "lost", name: "Lost", values }, known]} file={file} />, // prettier-ignore
    );
    const text = container.querySelector("table")!.textContent!;
    expect(text).toMatch(/Wi-Fi 6.*Looked at, not studied.*Lost/);
    expect(text).toContain("a program like MLX*, other computers");
    expect(text).not.toContain("does not exist");
    expect(within(container).getByText(/^\* A program like MLX: does not exist/)).toBeTruthy(); // prettier-ignore
    // The values that are nearly the same everywhere are still there.
    expect(text).not.toContain("all together, by air");
    fireEvent.click(within(container).getByRole("button", { name: "Wi-Fi 6" }));
    expect(within(container).getByText(/all together, by air/)).toBeTruthy();
  });
  it("does not call a delay missing that was measured with the program", () => {
    const [link] = file.links;
    const wire_delay_s = { value: null, unit: "s" };
    const row = (software_delay_s: typeof link.values.software_delay_s) => {
      const values = { ...link.values, wire_delay_s, software_delay_s };
      const { container, unmount } = render(
        <Links links={[{ ...link, values }]} file={file} />,
      );
      const text = container.querySelector("tbody td")!.textContent;
      unmount();
      return text;
    };
    const [apart, together] = link.values.software_delay_s;
    expect(row([apart, together])).toMatch(/^only known with the program/);
    expect(row([apart])).toMatch(/^not found/);
  });
});

describe("bars on their side", () => {
  const chart = { x: "link", metric: "speed", x_scale: "category", y_scale: "linear" } as ChartInfo; // prettier-ignore
  const study = { series: [{ key: "a" }] } as Study;
  const at = (...names: string[]) =>
    names.map((link) => ({ series: "a", x: { link }, metrics: {} }) as unknown as Point); // prettier-ignore
  const limit = [
    { id: "l", label: "L", limits: [{ metric: "speed", min: 5 }] },
  ];
  it("gives long names, many names and names of limits room", () => {
    const short = at("16 bits", "32 bits");
    expect(sideways(study, chart, short, limit, false)).toBe(false);
    expect(sideways(study, chart, short, limit, true)).toBe(true);
    expect(sideways(study, chart, short, [], true)).toBe(false);
    expect(
      sideways(study, chart, at("Thunderbolt 5, as a network"), [], false),
    ).toBe(true);
    expect(sideways(study, chart, at(..."abcdef"), [], false)).toBe(true);
  });
  it("gives dots of random runs a row each if there are many names", () => {
    const line = { ...chart, kind: "line", where: {} } as ChartInfo;
    const all = { ...study, series: [{ key: "a" }, { key: "b" }], predictions: [] } as unknown as Study; // prettier-ignore
    const random = (...names: string[]) =>
      at(...names).map((p) => ({ ...p, n_runs: 32, stochastic: true, metrics: { speed: { n: 32, mean: 1, min: 1, max: 1 } } }) as unknown as Point); // prettier-ignore
    const many = random(..."abcdef");
    expect(dotsSideways(all, line, many, [])).toBe(true);
    expect(dotsSideways(all, line, random(..."abcde"), [])).toBe(false);
    // A place where nothing works is a row as well.
    const gaps = [{ series: "a", x: { [line.x]: "f" }, why: "impossible", reason: "No." }] as Study["gaps"]; // prettier-ignore
    expect(dotsSideways({ ...all, gaps }, line, random(..."abcde"), [])).toBe(true); // prettier-ignore
    const range = { start: "a", end: "b", label: "Works" };
    expect(dotsSideways(all, { ...line, range }, random("a"), [])).toBe(true);
    // Limits, points without a place on the axis and bars belong to the other charts.
    expect(dotsSideways(all, line, many, limit)).toBe(false);
    expect(dotsSideways(all, line, [...many, { ...many[0], x: {} }], [])).toBe(false); // prettier-ignore
    expect(dotsSideways(all, line, at(..."abcdef"), [])).toBe(false);
    // Equal dots hide each other on one place, not in rows of their own.
    const both = (points: Point[]) => [
      ...points,
      ...points.map((p) => ({ ...p, series: "b" })),
    ];
    expect(hidden(all, line, both(random(..."abcde")), "speed")).toEqual([["a", "b"]]); // prettier-ignore
    expect(hidden(all, line, both(many), "speed")).toEqual([]);
  });
});

describe("the map of links", () => {
  const grid = {
    x: [1e-6, 1e-4, 1e-2],
    y: [1e6, 1e10],
    layers: [
      [4, 4, 4],
      [16, 16, 4],
    ],
    tensor: [
      [1, 1, 1],
      [64, 4, null],
    ],
  };
  it("reads between the calculated values, and nothing where one is missing", () => {
    expect(speedsAt({ grid }, 1e-6, 1e6)).toEqual({ layers: 4, tensor: 1 });
    const middle = speedsAt({ grid }, 1e-5, 1e10);
    expect(middle.layers).toBeCloseTo(16);
    expect(middle.tensor).toBeCloseTo(16);
    expect(speedsAt({ grid }, 1e-6, 1e8).layers).toBeCloseTo(8);
    // Beyond the edge it stays at the edge and does not go on.
    expect(speedsAt({ grid }, 1e-9, 1e12).tensor).toBeCloseTo(64);
    const gap = speedsAt({ grid }, 1e-3, 1e9);
    expect(gap.tensor).toBeNull();
    expect(fasterWay(gap)).toBeNull();
  });
  it("gives the speeds of every link and marks one in the wrong area", () => {
    const area = (users: number, wrong_colour: boolean) => ({
      devices: "4 x Mac mini",
      users,
      command: "make map",
      assumptions: "Computers on a switch.",
      grid,
      boundaries: [
        { key: "conversation", threshold: 5, points: [] },
        { key: "split_change", points: [[[1e-6, 1e9], [1e-4, 1e10]]] as [number, number][][] }, // prettier-ignore
      ],
      points: [
        {
          link: "wifi",
          x: 2e-4,
          y: 65e6,
          layers: 12,
          tensor: 3,
          x_basis: "assumed" as const,
          wrong_colour,
        },
      ],
    });
    const study = {
      series: [
        { key: "a", label: "Each computer holds some of the layers, MLX" },
        { key: "b", label: "All computers work on every layer, MLX" },
      ],
    } as Study;
    const chart = { title: "Map", series: ["a", "b"], maps: [area(1, false), area(36, true)] } as unknown as ChartInfo; // prettier-ignore
    // The test browser cannot paint; the areas are then left out and the rest stays.
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    render(<LinkMap study={study} chart={chart} file={file} slots={{}} />);
    expect(screen.getByText("Calculated, not simulated.")).toBeVisible();
    expect(screen.queryByText(/The area is wrong/)).toBeNull();
    const point = screen.getByRole("img", { name: /^Wi-Fi 6: / });
    fireEvent.focus(point);
    expect(screen.getByText(/200 µs assumed, 520 Mbit\/s/)).toHaveTextContent(
      "Each computer holds some of the layers: 12 tokens/s; all computers work on every layer: 3 tokens/s.",
    );
    fireEvent.click(
      screen.getByRole("button", { name: "36 requests at once" }),
    );
    expect(screen.getByText(/The area is wrong for Wi-Fi 6/)).toHaveTextContent(
      "Faster there: each computer holds some of the layers.",
    );
    const row = screen.getByRole("row", { name: /^Wi-Fi 6 200 µs ?assumed/ });
    expect(row).toHaveTextContent("12 tokens/s, faster");
  });
});

describe("places without a bar", () => {
  const study = {
    series: [{ key: "a" }, { key: "b" }],
    gaps: [
      { series: "b", x: { link: "Cable", model: "m" }, why: "impossible", reason: "No port." }, // prettier-ignore
      { series: "b", x: { link: "Cable", model: "n" }, why: "not_run", reason: "Too big." }, // prettier-ignore
      { series: "b", x: { link: "Radio", model: "m" }, why: "not_run", reason: "Slow." }, // prettier-ignore
    ],
  } as unknown as Study;
  const chart = { x: "link", metric: "speed", x_scale: "category", y_scale: "linear", where: { model: "m" } } as unknown as ChartInfo; // prettier-ignore
  const point = { series: "a", x: { link: "Cable" }, metrics: {}, n_runs: 1 } as unknown as Point; // prettier-ignore
  it("gives the reason for a setting of this chart only", () => {
    const found = chartGaps(study, chart, [point]);
    expect(found.map((g) => g.reason)).toEqual(["No port."]);
    expect(gapText(found[0])).toBe("not possible");
    expect(gapText({ ...found[0], words: "no port" })).toBe("no port");
    // How near it came is said only if the study says it.
    expect(gapReached(found[0])).toBeNull();
    expect(gapReached({ ...found[0], reached: 0.944, needed: 0.95 })).toBe(
      "at best 94.4%, 95% needed",
    );
    expect(chartGaps(study, { ...chart, series: ["a"] }, [point])).toEqual([]);
    expect(chartGaps({ ...study, gaps: undefined }, chart, [point])).toEqual(
      [],
    );
    // Random runs get dots, which keep a row that has reasons only.
    const dots = { ...point, stochastic: true };
    const line = { ...chart, kind: "line" } as ChartInfo;
    const places = (p: Point) =>
      chartGaps(study, line, [p]).map((g) => g.x.link);
    expect(places(dots)).toEqual(["Cable", "Radio"]);
    expect(places(point)).toEqual(["Cable"]);
    // Upright bars have no room for the words.
    expect(sideways(study, chart, [point], [], false)).toBe(true);
    expect(sideways({ ...study, gaps: [] }, chart, [point], [], false)).toBe(false); // prettier-ignore
  });
  it("says where a value comes from, unless it is one run", () => {
    expect(madeFrom(point)).toBe("");
    expect(madeFrom({ ...point, basis: "calculated" })).toBe("calculated");
    expect(madeFrom({ ...point, n_runs: 2, composed: "Parts." })).toBe("from two runs"); // prettier-ignore
  });
});

describe("a chart for several settings", () => {
  const choices = [
    { where: { group: "Macs", load: "one" }, title: "Macs are fast" },
    { where: { group: "Macs", load: "many" }, series: ["a"] },
    { where: { group: "Cards", load: "one" } },
  ];
  it("stands for one chart for each setting", () => {
    const chart = { title: "Speed", series: ["a", "b"], where: { model: "m" }, choose: choices } as unknown as ChartInfo; // prettier-ignore
    const [first, second] = versions(chart);
    expect(first).toMatchObject({ title: "Macs are fast", series: ["a", "b"] });
    expect(second).toMatchObject({ title: "Speed", series: ["a"] });
    expect(second.where).toEqual({ model: "m", group: "Macs", load: "many" });
    const single = { ...chart, choose: undefined };
    expect(versions(single)).toEqual([single]);
  });
  it("tells a calculated point from a search that found nothing", () => {
    const at = (n_runs: number, basis?: string) =>
      withoutResult({ n_runs, basis } as Point);
    expect([at(0), at(0, "calculated"), at(1)]).toEqual([true, false, false]);
  });
  it("cuts a few bars that are many times as long as the others", () => {
    expect(cutOff([1.2, 0.8, 1.3, 1.2, 4, 8, 26, 173])).toBe(4);
    expect(cutOff([1, 2, 3, 8])).toBeNull();
    expect(cutOff([1, 100])).toBeNull();
    expect(cutOff([])).toBeNull();
  });
  it("names the grouping of the requests once, or on each point", () => {
    const point = (setting_name: string) => ({ series: "a", runs: [], setting_name }) as unknown as Point; // prettier-ignore
    const [four, two] = [point("4 batches of 9"), point("2 batches of 18")];
    expect(sharedSetting([four, four], "a")).toBe("4 batches of 9");
    expect(sharedSetting([four, two], "a")).toBeNull();
    const other = { label: "9 batches of 4", metrics: {}, runs: [{ status: "SUCCESS" }] }; // prettier-ignore
    const [found] = otherSettings({ ...four, basis: "calculated", other_settings: [other] } as unknown as Point); // prettier-ignore
    expect(found).toMatchObject({ setting_name: "9 batches of 4", n_success: 1, n_failed: 0 }); // prettier-ignore
    expect(found.basis).toBeUndefined();
  });
  it("names what the thin line on a bar covers", () => {
    expect(
      rangeWords([
        { key: "slower_devices" },
        { key: "link_low" },
        { key: "link_high" },
      ]),
    ).toBe(
      "slower devices, and the slowest and fastest published figures of the link",
    );
    expect(rangeWords([{ key: "link_low" }])).toBe(
      "the slowest published figures of the link",
    );
    // A setting of the program is no figure of the link, though it is the fast end.
    const quick = { key: "link_high", name: "1 ms a message", main: "7 ms a message" } as const; // prettier-ignore
    expect(rangeWords([{ key: "slower_devices" }, quick, quick])).toBe(
      "slower devices, and 1 ms a message instead of 7 ms a message",
    );
    expect(rangeWords([{ key: "link_high" }, quick])).toBe(
      "the fastest published figures of the link, and 1 ms a message instead of 7 ms a message",
    );
  });
  it("finds only the very settings that were chosen", () => {
    expect(chosen(choices, choices[1].where)).toBe(1);
    // Many requests on cards were not studied.
    expect(chosen(choices, { ...choices[1].where, group: "Cards" })).toBe(-1);
  });
});
