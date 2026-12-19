import type { Detail, Place, Run } from "./types";
import { coordinate } from "./study";
import { fact, number } from "./format";

export const placeText = (place: Place) =>
  [
    ...place.where.map(
      (w) => `${w.label} ${coordinate(w.value, w.unit ?? "")}`,
    ),
    place.seed != null && `seed ${place.seed}`,
    place.machines && `1 of ${place.machines} equal machines simulated`,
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

const plural = (n: number, word: string) =>
  `${number(n)} ${word}${n === 1 ? "" : "s"}`;
/** Requests a run was given, whether or not it finished them. */
function requests(m: Run["metrics"] = {}): number | null {
  if (m.completed_requests === undefined) return null;
  return (
    m.completed_requests +
    (m.unfinished_requests ?? 0) +
    Number(m.not_arrived_requests ?? 0)
  );
}
/** What the list of runs knows of a load: not the prompts and not the model. */
export const shortLoad = (run: Run) => {
  const asked = requests(run.metrics);
  const tokens = run.tokens?.delivered_tokens;
  if (asked === null) return "Not recorded";
  const size = run.tokens?.batch_size ?? 1;
  const each = (tokens ?? 0) / (asked * size);
  // Unfinished or unequal requests have no common length.
  const whole =
    Number.isInteger(each) && !run.metrics?.unfinished_requests && each > 0;
  return (
    asWork(asked, number(size)) +
    (tokens == null
      ? ""
      : whole
        ? `, ${plural(each, "output token")}`
        : `, ${plural(tokens, "output token")} in total`)
  );
};
/** The engine calls a batch one request; here a request is what a user sends. */
const asWork = (asked: number, batch?: string | null) =>
  batch && batch !== "1"
    ? `${number(asked)} ${asked === 1 ? "batch" : "batches"} of ${batch} requests`
    : plural(asked, "request");
/**
 * A name for one "request" of the engine. Of a batch it says how many requests it holds, or
 * a run of 36 requests would seem to show only 4. The number is the one in the identifier.
 */
export const requestName = (id: string, batch?: number | null) =>
  (batch ?? 1) > 1
    ? `Batch ${id.match(/^request(\d+)$/)?.[1] ?? id} (${batch} requests)`
    : id;
/** The usual median: between the two middle values if there is no single one. */
export function median(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const half = sorted.length / 2;
  return half % 1
    ? sorted[Math.floor(half)]
    : (sorted[half - 1] + sorted[half]) / 2;
}
/** Latencies of the finished requests of a run; the others have none. */
export const latencies = (d: Pick<Detail, "requests">) =>
  d.requests
    .map((r) => r.latency_s)
    .filter((v) => v !== "" && v != null)
    .map(Number);
/** What one latency of a run belongs to. */
export const latencyUnit = (tokens?: { batch_size?: number } | null) =>
  (tokens?.batch_size ?? 1) > 1 ? "batches" : "requests";
/**
 * The work a run had to do, in words. Times of two runs are comparable only if these agree.
 * "partly" tells that the files do not say how long the prompts were.
 */
export function loadOf(run: Detail): { text: string; partly: boolean } {
  const asked = requests(run.summary.metrics);
  if (asked === null) return { text: "Not recorded", partly: true };
  const known = (label: string) => {
    const found = run.setup?.find((f) => f.label === label);
    return found && fact(found.value, found.unit);
  };
  const [prompt, output, batch, weights] = [
    "Prompt tokens per request",
    "Tokens generated per request",
    "Requests per batch",
    "Model weights",
  ].map(known);
  if (!run.tokens && !output) {
    const work = [known("Workload"), known("Arithmetic in the workload")];
    return {
      text: [plural(asked, "request"), ...work].filter(Boolean).join(", "),
      partly: !run.setup,
    };
  }
  return {
    text: [
      asWork(asked, batch),
      prompt ? `${prompt} prompt tokens` : "prompt length not recorded",
      output
        ? `${output} output tokens`
        : plural(run.tokens!.delivered_tokens, "output token"),
      weights && `${weights} model`,
    ]
      .filter(Boolean)
      .join(", "),
    partly: !prompt,
  };
}
