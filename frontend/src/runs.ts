import type { Detail, Place, Run } from "./types";
import { coordinate } from "./study";
import { fact, number } from "./format";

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
