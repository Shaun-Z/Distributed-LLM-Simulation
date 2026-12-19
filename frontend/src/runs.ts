import type { Detail, Place, Run, Tokens } from "./types";
import { coordinate } from "./study";
import { number } from "./format";

export const placeText = (place: Place) =>
  [
    ...place.where.map(
      (w) => `${w.label} ${coordinate(w.value, w.unit ?? "")}`,
    ),
    place.seed != null && `seed ${place.seed}`,
  ]
    .filter(Boolean)
    .join(", ");
/** A name that says what was simulated; directories only where nothing better is known. */
export const runName = (run: {
  label: string;
  directory: string;
  study?: Place | null;
}) =>
  run.study && run.label === run.directory
    ? `${run.study.series}: ${placeText(run.study)}`
    : run.label;

export type Load = { requests: number; tokens: number | null };
export function loadOf(run: {
  metrics?: Run["metrics"];
  summary?: Detail["summary"];
  tokens?: Tokens | null;
}): Load | null {
  const m = run.metrics ?? run.summary?.metrics ?? {};
  if (m.completed_requests === undefined) return null;
  return {
    requests:
      m.completed_requests +
      (m.unfinished_requests ?? 0) +
      Number(m.not_arrived_requests ?? 0),
    tokens: run.tokens?.delivered_tokens ?? null,
  };
}
const plural = (n: number, word: string) =>
  `${number(n)} ${word}${n === 1 ? "" : "s"}`;
export const loadText = (load: Load | null) =>
  load
    ? plural(load.requests, "request") +
      (load.tokens !== null ? `, ${plural(load.tokens, "token")}` : "")
    : "Not recorded";
