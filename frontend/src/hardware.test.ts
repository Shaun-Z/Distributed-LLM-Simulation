import { describe, expect, it } from "vitest";
import {
  checkGroups,
  devicesOf,
  hardwareOf,
  optimism,
  optimismRange,
  optimismText,
  type Check,
  type DeviceFile,
} from "./hardware";
import type { Study } from "./study";

const check = (measured: number, simulated: number, more: object = {}) =>
  ({ measured, simulated, unit: "token/s", metric: "Decode speed", model: "Llama 70B, Q4", ...more }) as Check; // prettier-ignore
const real = (id: string, devices: string[]) =>
  ({ id, hardware_basis: { kind: "public_benchmarks", note: "", devices } }) as Study; // prettier-ignore
const assumed = { id: "old", synthetic_hardware: true } as Study;

describe("real hardware", () => {
  it("says on which side of a measurement the simulation is", () => {
    const text = (c: Check) => optimismText(optimism(c));
    expect(text(check(10, 12))).toBe("1.2× too fast");
    expect(text(check(12, 10))).toBe("1.2× too slow");
    expect(text(check(10, 10.4))).toBe("about right");
    // A shorter time is a faster simulation.
    expect(text(check(3, 1, { unit: "s" }))).toBe("3× too fast");
  });
  it("gives the range of several checks, from the slowest to the fastest", () => {
    expect(optimismRange([check(10, 12), check(10, 13)])).toBe(
      "1.2× to 1.3× too fast",
    );
    expect(optimismRange([check(12, 10), check(15, 10)])).toBe(
      "1.2× to 1.5× too slow",
    );
    expect(optimismRange([check(12, 10), check(10, 13)])).toBe(
      "1.2× too slow to 1.3× too fast",
    );
    expect(optimismRange([check(10, 10), check(10, 13)])).toBe(
      "about right to 1.3× too fast",
    );
    expect(optimismRange([check(10, 10), check(10, 10.2)])).toBe("about right");
  });
  it("groups checks by metric and model size, the worst first", () => {
    const groups = checkGroups([
      check(10, 10),
      check(10, 12, { model: "Llama 405B" }),
      check(13, 10),
      check(10, 11, { model: "Mistral" }),
      check(3, 1, { metric: "Time per step", unit: "s" }),
    ]);
    expect(groups.map((g) => [g.title, g.checks.length])).toEqual([
      ["Time per step, 70B model", 1],
      ["Decode speed, 70B model", 2],
      ["Decode speed, 405B model", 1],
      ["Decode speed, Mistral", 1],
    ]);
    expect(groups[1].checks[0].measured).toBe(13);
  });
  it("keeps checks with a group of their own apart, after the others", () => {
    const own = { group: "Experts", model: "gpt-oss-20b, F16" };
    const groups = checkGroups([
      check(10, 30, own),
      check(10, 20, { ...own, model: "gpt-oss-20b, MXFP4" }),
      check(10, 40, { group: "Experts" }),
      check(10, 10),
    ]);
    expect(groups.map((g) => [g.group, g.title, g.checks.length])).toEqual([
      [undefined, "Decode speed, 70B model", 1],
      ["Experts", "Decode speed, Llama 70B", 1],
      ["Experts", "Decode speed, gpt-oss-20b", 2],
    ]);
  });
  it("lists the devices of the main charts before the others", () => {
    const file = {
      devices: ["a", "b", "c", "d"].map((key) => ({ key })),
    } as unknown as DeviceFile;
    const question = {
      evidence: [
        { study: "more", chart: "x", main: false },
        { study: "main", chart: "x", main: true },
        { study: "old", chart: "x", main: false },
      ],
    };
    const studies = [real("main", ["c", "a"]), real("more", ["b", "a"]), assumed]; // prettier-ignore
    const { main, others } = devicesOf(question, studies, file);
    expect(main.map((d) => d.key)).toEqual(["a", "c"]);
    expect(others.map((d) => d.key)).toEqual(["b"]);
    expect([...hardwareOf(question, studies)].sort()).toEqual([
      "public",
      "synthetic",
    ]);
  });
});
