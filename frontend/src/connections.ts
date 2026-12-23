import type { Source } from "./hardware";
import { quantity, type Question, type Study } from "./study";

/** Published as such, worked out from published measurements, stated by the maker, or none. */
export type LinkBasis = "measured" | "derived" | "specification" | "assumed";
export type LinkOrigin = {
  basis?: LinkBasis | null;
  sources?: string[];
  note?: string | null;
  date?: string | null;
};
export type LinkFigure = LinkOrigin & {
  /** Without a value nothing was found, and the note says so. */
  value: number | null;
  low?: number | null;
  high?: number | null;
  unit: string;
};
export type ProgramDelay = LinkFigure & {
  program: string;
  machines?: string | null;
  /** A measurement with the program holds the delay of the link too. */
  includes_wire: boolean;
};
type Choice<T> = LinkOrigin & { value: T | null };
export type LinkInfo = {
  key: string;
  name: string;
  short_name: string;
  group: string;
  note?: string | null;
  values: {
    wire_delay_s: LinkFigure;
    software_delay_s: ProgramDelay[];
    rate_send_Bps: LinkFigure;
    rate_receive_Bps: LinkFigure;
    duplex: Choice<"full" | "shared">;
    medium: Choice<"port" | "cable" | "air">;
    copies: Choice<"direct" | "staged">;
    delay_spread: Choice<Record<string, number | string | null>>;
    most_computers: Choice<number>;
  };
};
export type LinkFile = {
  accessed?: string | null;
  sources: Record<string, Source>;
  /** From slow to fast. */
  links: LinkInfo[];
};

/** Networks are sold in bits, while files and the simulator count bytes. */
export function linkValue(value: number | null | undefined, unit: string) {
  if (value == null) return "not found";
  if (unit !== "B/s") return quantity(value, unit);
  const megabits = (value * 8) / 1e6;
  // Compare the rounded value, so 999.9 Mbit/s reads as 1 Gbit/s.
  return Number(megabits.toPrecision(3)) >= 1000
    ? quantity(megabits / 1000, "Gbit/s")
    : quantity(megabits, "Mbit/s");
}
/** "8.9 Gbit/s to 9.4 Gbit/s", if the sources differ. */
export const linkRange = (f: LinkFigure) =>
  f.value === null || (f.low ?? f.value) === (f.high ?? f.value)
    ? null
    : `${linkValue(f.low ?? f.value, f.unit)} to ${linkValue(f.high ?? f.value, f.unit)}`;
export const originsOf = ({ values }: LinkInfo): LinkOrigin[] =>
  Object.values(values).flat();
/** The links of the studies that a question cites, in the order of the file. */
export function linksOf(
  question: Pick<Question, "evidence">,
  studies: Study[],
  file: LinkFile,
): LinkInfo[] {
  const used = new Set(
    question.evidence.flatMap(
      (e) => studies.find((s) => s.id === e.study)?.links ?? [],
    ),
  );
  return file.links.filter((l) => used.has(l.key));
}

type Line = [number, number][];
/** What two ways to share a model reach over any link, calculated and not simulated. */
export type LinkMap = {
  devices: string;
  users: number;
  command: string;
  assumptions: string;
  /** What a reader must know about this group of computers. */
  note?: string | null;
  /** Tokens per second for each user: a row for each rate, a column for each delay. */
  grid: {
    x: number[];
    y: number[];
    layers: (number | null)[][];
    tensor: (number | null)[][];
  };
  boundaries: { key: string; threshold?: number | null; points: Line[] }[];
  points: MapPoint[];
};
export type MapPoint = {
  link: string;
  /** Seconds until a small message has arrived, and byte per second. */
  x: number;
  /** Where the delay comes from, if the map says so. */
  x_basis?: LinkBasis | null;
  y: number;
  layers: number | null;
  tensor: number | null;
  /** Today's programs are slower there than the map assumes: the other way is faster. */
  wrong_colour: boolean;
};
export type Way = "layers" | "tensor";
/** The faster way to share, or null if one of the two speeds is missing. */
export const fasterWay = (at: Record<Way, number | null>): Way | null =>
  at.layers === null || at.tensor === null
    ? null
    : at.tensor > at.layers
      ? "tensor"
      : "layers";

/** Where a value lies between two neighbors on a logarithmic axis: index and share. */
function between(axis: number[], value: number): [number, number] {
  let i = axis.findIndex((v) => v > value) - 1;
  if (i === -2) i = axis.length - 2;
  i = Math.max(0, i);
  const share = Math.log(value / axis[i]) / Math.log(axis[i + 1] / axis[i]);
  return [i, Math.min(1, Math.max(0, share))];
}
/** The calculated speeds at a place of the map, read between the four nearest values. */
export function speedsAt(
  { grid }: Pick<LinkMap, "grid">,
  x: number,
  y: number,
): Record<Way, number | null> {
  const [i, a] = between(grid.x, x);
  const [j, b] = between(grid.y, y);
  const read = (rows: (number | null)[][]) => {
    const four = [
      [rows[j]?.[i], (1 - a) * (1 - b)],
      [rows[j]?.[i + 1], a * (1 - b)],
      [rows[j + 1]?.[i], (1 - a) * b],
      [rows[j + 1]?.[i + 1], a * b],
    ] as [number | null | undefined, number][];
    // A gap in the calculation stays a gap.
    if (four.some(([v]) => v == null || v <= 0)) return null;
    return Math.exp(four.reduce((sum, [v, w]) => sum + w * Math.log(v!), 0));
  };
  return { layers: read(grid.layers), tensor: read(grid.tensor) };
}
