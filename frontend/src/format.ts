export function duration(value: unknown): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value)))
    return "N/A";
  const n = Number(value);
  return n === 0
    ? "0 s"
    : Math.abs(n) < 0.001
      ? `${(n * 1e6).toLocaleString("en", { maximumFractionDigits: 2 })} µs`
      : Math.abs(n) < 1
        ? `${(n * 1e3).toLocaleString("en", { maximumFractionDigits: 3 })} ms`
        : `${n.toLocaleString("en", { maximumFractionDigits: 3 })} s`;
}
export function bytes(value: unknown): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value)))
    return "N/A";
  const n = Number(value);
  const i =
    n === 0
      ? 0
      : Math.max(
          0,
          Math.min(4, Math.floor(Math.log(Math.abs(n)) / Math.log(1024))),
        );
  return `${(n / 1024 ** i).toLocaleString("en", { maximumFractionDigits: 2 })} ${["B", "KiB", "MiB", "GiB", "TiB"][i]}`;
}
export function number(value: unknown): string {
  return value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
    ? "N/A"
    : Number(value).toLocaleString("en", { maximumFractionDigits: 2 });
}
export function percent(value: unknown): string {
  return value === null || value === undefined || value === ""
    ? "N/A"
    : `${(Number(value) * 100).toFixed(1)}%`;
}
const decimal = (value: number, unit: string) => {
  const prefixes = ["", "k", "M", "G", "T", "P"];
  let i = 0;
  while (Math.abs(value) >= 999.5 && i < prefixes.length - 1) {
    value /= 1000;
    i++;
  }
  return `${Number(value.toPrecision(3)).toLocaleString("en")} ${prefixes[i]}${unit}`;
};
const units: Record<string, string> = {
  byte: "B",
  "byte/s": "B/s",
  "bit/s": "bit/s",
  FLOP: "FLOP",
};
/** Device memory is sold in GB and filled in GiB, so a size is always given in both. */
export const memory = (value: unknown): string =>
  typeof value === "number" && Number.isFinite(value) && value >= 1024 ** 3
    ? `${bytes(value)} (${decimal(value, "B")})`
    : bytes(value);
/** A value that describes the setup: text, a number, or a [lowest, highest] range. */
export function fact(value: unknown, unit?: string | null): string {
  if (Array.isArray(value)) {
    const [low, high] = value.map((v) => fact(v, unit));
    return low === high ? low : `${low} to ${high}`;
  }
  if (typeof value !== "number") return value == null ? "N/A" : String(value);
  if (unit === "memory byte") return memory(value);
  if (unit === "s") return duration(Number(value.toPrecision(4)));
  return unit && units[unit]
    ? decimal(value, units[unit])
    : number(value) + (unit ? " " + unit : "");
}
export function delta(value: unknown, baseline: unknown): string {
  if (
    value === null ||
    value === undefined ||
    baseline === null ||
    baseline === undefined ||
    Number(baseline) === 0
  )
    return "N/A";
  const ratio = Number(value) / Number(baseline);
  if (ratio >= 10)
    return `${Number(ratio.toPrecision(3)).toLocaleString("en")}× as much`;
  const p = (ratio - 1) * 100;
  // A difference that rounds away is not a direction.
  return Math.abs(p) < 0.05
    ? "no change"
    : `${p > 0 ? "+" : ""}${p.toFixed(1)}%`;
}
export const colors = [
  "#32d5c7",
  "#9b9dff",
  "#f6b65b",
  "#fb8297",
  "#79aeea",
  "#9bd98c",
];
