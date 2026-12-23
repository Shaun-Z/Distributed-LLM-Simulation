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
import { sideways, type ChartInfo, type Point, type Study } from "./study";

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
    expect(row).toHaveTextContent("not found");
    fireEvent.click(screen.getByRole("button", { name: "Wi-Fi 6" }));
    const details = screen.getByText("With MLX:").closest("ul")!;
    expect(details).toHaveTextContent("its delay is already in it");
    expect(details).toHaveTextContent("(sources give 1 ms to 4 ms)");
    expect(details).toHaveTextContent("Data goes: not found. Nobody says.");
    expect(
      within(details).getAllByRole("link", { name: "Source 1: Page" })[0],
    ).toHaveAttribute("href", "https://example.org/1");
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
