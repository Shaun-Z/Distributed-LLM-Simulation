import { describe, expect, it } from "vitest";
import {
  deviation,
  deviationRange,
  devicesOf,
  hardwareOf,
  signedPercent,
  type Check,
  type DeviceFile,
} from "./hardware";
import type { Study } from "./study";

const check = (measured: number, simulated: number) =>
  ({ measured, simulated }) as Check;
const real = (id: string, devices: string[]) =>
  ({ id, hardware_basis: { kind: "public_benchmarks", note: "", devices } }) as Study; // prettier-ignore
const assumed = { id: "old", synthetic_hardware: true } as Study;

describe("real hardware", () => {
  it("says on which side of a measurement the simulation is", () => {
    expect(signedPercent(deviation(check(10, 12)))).toBe("+20%");
    expect(signedPercent(deviation(check(16.1, 14.2)))).toBe("−12%");
    expect(signedPercent(deviation(check(10, 10.001)))).toBe("0%");
    expect(deviationRange([check(10, 12), check(10, 9)])).toBe(
      "off by between −10% and +20%",
    );
    expect(deviationRange([check(10, 12)])).toBe("off by +20%");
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
