import type { Question, Study } from "./study";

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
  command?: string | null;
  run_id?: string | null;
};
export type DeviceFile = {
  accessed?: string | null;
  sources: Record<string, Source>;
  devices: Device[];
  checks: Check[];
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

/** How far the simulation is above (+) or below (−) the measurement. */
export const deviation = (c: Pick<Check, "measured" | "simulated">) =>
  (c.simulated - c.measured) / c.measured;
export function signedPercent(share: number): string {
  const size = Number(Math.abs(100 * share).toPrecision(2));
  return size < 0.1 ? "0%" : `${share < 0 ? "−" : "+"}${size}%`;
}
/** "off by +3%" for one, "between −12% and +9%" for several. */
export function deviationRange(checks: Check[]): string {
  const all = checks.map(deviation);
  const ends = [Math.min(...all), Math.max(...all)].map(signedPercent);
  return ends[0] === ends[1]
    ? `off by ${ends[0]}`
    : `off by between ${ends[0]} and ${ends[1]}`;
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
