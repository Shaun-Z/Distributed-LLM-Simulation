import { describe, expect, it } from "vitest";
import { labelBox, networkNames, overlap, topology } from "./topology";
import type { Channel, HardwareNode, Specs } from "./types";

const hardware = (hosts: number, latency = (_a: number, _b: number) => 0.03) =>
  ({
    nodes: Array.from({ length: hosts }, (_, i) =>
      ["gpu", "mem", "ssd"].map(
        (name) =>
          ({
            id: `d${i}/${name}`,
            host_id: `d${i}`,
            kind: name === "gpu" ? "compute" : "memory",
          }) as HardwareNode,
      ),
    ).flat(),
    resources: [{ id: "d0/up", kind: "rate", unit: "byte/s", capacity: 5e6 }],
    channels: Array.from({ length: hosts }, (_, a) => [
      channel(`d${a}/load`, `d${a}/mem`, `d${a}/gpu`, "memory_access", 1e11, 0),
      ...Array.from({ length: hosts }, (_, b) => b)
        .filter((b) => b !== a)
        .map((b) =>
          channel(
            `net/${a}-${b}`,
            `d${a}/mem`,
            `d${b}/mem`,
            "network",
            12.5e6,
            latency(a, b),
            a === 0 && hosts === 2 ? [["d0/up", 1]] : [],
          ),
        ),
    ]).flat(),
  }) as Pick<Specs["hardware"], "nodes" | "channels" | "resources">;
const channel = (
  id: string,
  src: string,
  dst: string,
  kind: string,
  payload_Bps: number,
  latency_s: number,
  resource_demands: [string, number][] = [],
): Channel => ({
  id,
  src,
  dst,
  kind,
  payload_Bps,
  latency_s,
  setup_s: 0,
  resource_demands,
});
describe("topology", () => {
  it("draws one box per host and one line per pair of hosts", () => {
    const { hosts, links } = topology(hardware(4));
    expect(hosts.map((h) => h.id)).toEqual(["d0", "d1", "d2", "d3"]);
    const between = links.filter((l) => l.between);
    expect(between).toHaveLength(6);
    expect(between[0]).toMatchObject({ label: "100 Mbit/s · 30 ms" });
    expect(between[0].channels).toHaveLength(2);
  });
  it("keeps boxes apart, and labels readable while all are shown", () => {
    for (const n of [1, 2, 3, 4, 5, 8, 16]) {
      const { hosts, nodes, links } = topology(hardware(n));
      for (const boxes of [hosts, nodes])
        boxes.forEach((a, i) =>
          boxes
            .slice(i + 1)
            .forEach((b) =>
              expect(overlap(a, b), `${n}: ${a.id} ${b.id}`).toBe(false),
            ),
        );
      const boxes = links
        .filter((l) => l.between)
        .map((l) => labelBox(l.at, l.label));
      // More hosts than this only label the links that differ.
      if (n <= 4)
        boxes.forEach((label, i) =>
          [...hosts, ...boxes.slice(i + 1)].forEach((other) =>
            expect(overlap(label, other), `${n}: ${other.id}`).toBe(false),
          ),
        );
    }
  });
  it("names both directions when they differ, limited by what they share", () => {
    const spec = hardware(2, (a) => (a ? 0.05 : 0.03));
    expect(topology(spec).links.find((l) => l.between)!.label).toBe(
      "d0 → d1: 40 Mbit/s · 30 ms\nd1 → d0: 100 Mbit/s · 50 ms",
    );
    expect([...networkNames(spec)]).toEqual([
      ["channel:net/0-1", "d0 → d1"],
      ["channel:net/1-0", "d1 → d0"],
      ["d0/up", "d0/up"],
    ]);
  });
});
