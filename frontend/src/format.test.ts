import { describe, expect, it } from "vitest";
import {
  duration,
  bytes,
  fact,
  memory,
  number,
  delta,
  percent,
} from "./format";
describe("scientific display semantics", () => {
  it("keeps missing values unavailable instead of inventing zero", () => {
    expect(duration(null)).toBe("N/A");
    expect(bytes(undefined)).toBe("N/A");
    expect(number(null)).toBe("N/A");
    expect(delta(undefined, 2)).toBe("N/A");
    expect(percent("")).toBe("N/A");
  });
  it("preserves meaningful scale and zero", () => {
    expect(duration(0.0061)).toBe("6.1 ms");
    expect(duration(0.000001)).toBe("1 µs");
    expect(duration(0)).toBe("0 s");
    expect(bytes(1024)).toBe("1 KiB");
    expect(bytes(0)).toBe("0 B");
    expect(delta(3, 2)).toBe("+50.0%");
    expect(delta(1, 0)).toBe("N/A");
    expect(delta(1.0001, 1)).toBe("no change");
    expect(delta(0.9999, 1)).toBe("no change");
    expect(delta(11448, 1)).toBe("11,400× as much");
  });
  it("writes setup values and ranges in the units people use", () => {
    expect(fact([100e6, 100e6], "bit/s")).toBe("100 Mbit/s");
    expect(fact([24e9, 56e9], "byte")).toBe("24 GB to 56 GB");
    // Sold as 24 GB; alone, "25.2 GB" would seem to be more than that.
    expect(fact([23.5 * 1024 ** 3, 23.5 * 1024 ** 3], "memory byte")).toBe(
      "23.5 GiB (25.2 GB)",
    );
    expect(memory(1024)).toBe("1 KiB");
    expect(memory(null)).toBe("N/A");
    expect(fact([0.03, 0.03], "s")).toBe("30 ms");
    expect(fact(999.9, "bit/s")).toBe("1 kbit/s");
    expect(fact(0, "")).toBe("0");
    expect(fact("fifo")).toBe("fifo");
    expect(fact(null, "s")).toBe("N/A");
  });
});
