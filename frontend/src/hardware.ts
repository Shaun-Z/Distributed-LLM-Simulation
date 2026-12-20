import { quantity, type Question, type Study } from "./study";

/** Worked out from a public benchmark of that device, its maker's specification, or neither. */
export type Basis = "benchmark" | "specification" | "assumed";
export type Origin = {
  basis?: Basis | null;
  sources?: string[];
  note?: string | null;
};
export type DeviceFigure = Origin & {
  value: number;
  unit: string;
  basis: Basis;
  nominal?: number | null;
};
export type Source = { title: string; url: string; note?: string | null };
export type Device = {
  key: string;
  name: string;
  parts: {
    label: string;
    memory?: DeviceFigure | null;
    bandwidth?: DeviceFigure | null;
    compute?: DeviceFigure | null;
  }[];
  other: (DeviceFigure & { label: string })[];
};
/** A published measurement beside the simulation of the same setup. */
export type Check = {
  devices: string[];
  setup: string;
  model: string;
  metric: string;
  unit: string;
  measured: number;
  simulated: number;
  used_for_calibration: boolean;
  sources: string[];
  note?: string | null;
  /** Checks that belong together whatever their model, such as those of another kind. */
  group?: string | null;
  command?: string | null;
  run_id?: string | null;
};
export type DeviceFile = {
  accessed?: string | null;
  sources: Record<string, Source>;
  devices: Device[];
  checks: Check[];
  /** How the checks relate to other tests that the texts mention. */
  checks_note?: string | null;
};

export const partFigures = [
  { key: "memory", label: "Usable memory" },
  { key: "bandwidth", label: "Memory bandwidth" },
  { key: "compute", label: "Compute" },
] as const;

export const figuresOf = (device: Device): DeviceFigure[] => [
  ...device.parts.flatMap((p) => partFigures.flatMap((f) => p[f.key] ?? [])),
  ...device.other,
];

/**
 * How many times as fast as the measurement the simulation is. For a time, less is faster,
 * so that "too fast" always means that the simulation is too optimistic.
 */
export const optimism = (c: Pick<Check, "measured" | "simulated" | "unit">) =>
  c.unit === "s" ? c.measured / c.simulated : c.simulated / c.measured;
/** Differences up to this share say nothing: testers differ by as much. */
export const close = 0.05;
const size = (ratio: number) => Math.max(ratio, 1 / ratio);
const right = (ratio: number) => size(ratio) <= 1 + close;
/** "1.31× too fast", "1.07× too slow" or "about right". */
export const optimismText = (ratio: number): string =>
  right(ratio)
    ? "about right"
    : `${quantity(size(ratio), "×")} too ${ratio > 1 ? "fast" : "slow"}`;
/** From the slowest to the fastest of several. */
export function optimismRange(checks: Check[]): string {
  const all = checks.map(optimism);
  const [low, high] = [Math.min(...all), Math.max(...all)];
  const [from, to] = [low, high].map(optimismText);
  if (from === to) return from;
  if (!right(low) && !right(high) && low > 1 === high > 1) {
    const [a, b] = [size(low), size(high)].sort((x, y) => x - y);
    return `${quantity(a, "×")} to ${quantity(b, "×")} too ${low > 1 ? "fast" : "slow"}`;
  }
  return `${from} to ${to}`;
}
export type CheckGroup = {
  title: string;
  checks: Check[];
  group?: string | null;
};
/**
 * Checks of the same metric on models of the same size belong together: a good fit in one
 * says nothing about another. The worst comes first, both among the groups and inside them.
 * Checks with a group of their own follow the others, so neither hides the misses of the other.
 */
export function checkGroups(checks: Check[]): CheckGroup[] {
  const groups = new Map<string, Check[]>();
  for (const c of checks) {
    const parameters = /\b(\d+B)\b/.exec(c.model)?.[1];
    const title = `${c.metric}, ${c.group ? c.model.split(",")[0] : parameters ? `${parameters} model` : c.model}`;
    const key = JSON.stringify([c.group ?? null, title]);
    groups.set(key, [...(groups.get(key) ?? []), c]);
  }
  const worst = (list: Check[]) =>
    Math.max(...list.map((c) => size(optimism(c))));
  return [...groups]
    .map(([key, list]) => ({
      title: JSON.parse(key)[1] as string,
      group: list[0].group,
      checks: list.sort((a, b) => size(optimism(b)) - size(optimism(a))),
    }))
    .sort(
      (a, b) =>
        (a.group ?? "").localeCompare(b.group ?? "") ||
        worst(b.checks) - worst(a.checks),
    );
}

export type Hardware = "public" | "synthetic";
/** What the studies behind an answer ran on. */
export const hardwareOf = (
  question: Pick<Question, "evidence">,
  studies: Study[],
): Set<Hardware> =>
  new Set(
    studies
      .filter((s) => question.evidence.some((e) => e.study === s.id))
      .flatMap((s): Hardware[] =>
        s.hardware_basis
          ? ["public"]
          : s.synthetic_hardware
            ? ["synthetic"]
            : [],
      ),
  );
/** Devices of the studies that a question cites: those of its main charts, then the others. */
export function devicesOf(
  question: Pick<Question, "evidence">,
  studies: Study[],
  file: DeviceFile,
): { main: Device[]; others: Device[] } {
  const used = (evidence: Question["evidence"]) =>
    new Set(
      evidence.flatMap(
        (e) =>
          studies.find((s) => s.id === e.study)?.hardware_basis?.devices ?? [],
      ),
    );
  const main = used(question.evidence.filter((e) => e.main));
  const all = used(question.evidence);
  return {
    main: file.devices.filter((d) => main.has(d.key)),
    others: file.devices.filter((d) => all.has(d.key) && !main.has(d.key)),
  };
}
