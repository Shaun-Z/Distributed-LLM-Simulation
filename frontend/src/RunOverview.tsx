import { plainAssumptions } from "./terms";
import type { ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { TriangleAlert } from "lucide-react";
import { api } from "./api";
import type { Detail } from "./types";
import {
  calculated,
  chartPoints,
  delayParts,
  judge,
  lower,
  partColor,
  quantity,
  secondOf,
  sentences,
  type Metric as StudyMetric,
  type Point,
  type Study,
  type StudyCatalog,
  type StudyResponse,
  type Threshold,
  otherSettings,
  variantWords,
} from "./study";
import { DeviceFigures } from "./Devices";
import {
  Card,
  ErrorBox,
  JsonView,
  TermTip,
  VerdictMark,
  TableWrap,
} from "./ui";
import { bytes, fact, memory, number } from "./format";
import { latencies, loadOf, median, requestName } from "./runs";
import { useTheme } from "./theme";

/** Below this many requests a percentile is one of the slowest requests, not a tail. */
const enough = 20;

type Part = {
  key: string;
  label: string;
  definition?: string | null;
  seconds: number;
  color: string;
};
/** The colors of the matching parts on the results page, so both read the same. */
const sameAs: Record<string, string> = {
  computing: "memory_read_s",
  moving: "network_transfer_s",
  delay: "network_latency_s",
  idle: "other",
};

/** No study has this part. Stripes, because every plain color stands for work or a delay. */
const standstill =
  "repeating-linear-gradient(45deg, var(--fg) 0 2px, transparent 2px 6px)";

/** This run alone, in the shape the limits are checked in. */
function ownPoint(
  study: Study,
  place: NonNullable<Detail["study"]>,
  d: Detail,
) {
  const shared = study.points[place.point];
  const runs = place.slow
    ? shared?.slow_runs
    : place.variant
      ? shared?.also?.find((v) => v.key === place.variant)?.runs
      : shared && [shared, ...otherSettings(shared)].flatMap((p) => p.runs);
  const run = runs?.find((r) => r.run_id === d.id);
  if (!shared || !run) return null;
  const metrics = Object.fromEntries(
    study.metrics.map((m) => {
      // A run on slower devices stores the same figures under names of their own.
      const key = place.slow ? m.key + "_slow" : m.key;
      const value = (run as Record<string, unknown>)[key];
      // A time calculated for the point belongs to its only run.
      const given =
        shared.n_runs === 1 && calculated(shared, key)
          ? shared.metrics[key]
          : null;
      return [m.key, typeof value === "number" ? { n: 1, p50: value } : given];
    }),
  );
  const ok = run.status === "SUCCESS";
  const point: Point = {
    ...shared,
    n_runs: 1,
    n_success: ok ? 1 : 0,
    n_failed: ok ? 0 : 1,
    stochastic: false,
    metrics,
    runs: [run],
    // This run is judged by its own values only.
    also: undefined,
    composed: undefined,
  };
  return { point, shared };
}

/** The metrics on the axes of charts of two metrics, without those that have a limit. */
function chartedOf(
  study: Study,
  { point, shared }: Record<"point" | "shared", Point>,
) {
  const keys = study.charts
    .filter(
      (c) => c.kind === "tradeoff" && chartPoints(study, c).includes(shared),
    )
    .flatMap((c) => [c.x, c.metric]);
  const limited = study.thresholds.flatMap((t) =>
    t.limits.map((l) => l.metric),
  );
  return study.metrics.flatMap((info) => {
    const value = point.metrics[info.key]?.p50;
    return value != null &&
      keys.includes(info.key) &&
      !limited.includes(info.key)
      ? [{ info, value }]
      : [];
  });
}

export function RunOverview({
  detail: d,
  onTrace,
}: {
  detail: Detail;
  onTrace: () => void;
}) {
  const { theme } = useTheme();
  const place = d.study;
  const studyQuery = useQuery({
    queryKey: ["study", place?.id],
    queryFn: () =>
      api<StudyResponse>("/studies/" + encodeURIComponent(place!.id)),
    enabled: !!place,
  });
  const study = studyQuery.data?.study;
  // The files of a run hold its operators, not the settings the model was built from.
  const modelOf = study?.fixed.find((f) => f.label === "Model");
  const own = study && place ? ownPoint(study, place, d) : null;
  /** The devices of this run in the file of public figures, where the study names them. */
  const devices =
    study?.series?.find((s) => s.key === own?.shared.series)?.devices ?? [];
  const catalog = useQuery({
    queryKey: ["studies"],
    queryFn: () => api<StudyCatalog>("/studies"),
    enabled: devices.length > 0,
  });
  /** The real products of the study, in place of the name of a profile. */
  const named = (catalog.data?.devices?.devices ?? [])
    .filter((x) => devices.includes(x.key))
    .map((x) => x.name);
  const profile = d.setup?.find((f) => f.label === "Hardware profile");
  const m = d.summary.metrics ?? {};
  const assumed = d.summary.assumptions ?? [];
  const ok = d.summary.status === "SUCCESS";
  const waits = latencies(d);
  const samples = Number(m.latency_samples ?? 0);
  const size = d.tokens?.batch_size ?? 1;
  const color = (key: string) =>
    key === "down" ? standstill : partColor([], sameAs[key], theme);
  const detailed =
    own && own.shared.n_runs === 1 && own.shared.breakdown
      ? study!.breakdown_components.flatMap((c): Part[] => {
          const seconds = own.shared.breakdown![c.key];
          return typeof seconds === "number"
            ? [
                {
                  ...c,
                  seconds,
                  color: partColor(study!.breakdown_components, c.key, theme),
                },
              ]
            : [];
        })
      : null;
  const split = d.time_split;
  const parts: Part[] | null = detailed?.length
    ? detailed
    : (split?.parts.map((p) => ({ ...p, color: color(p.key) })) ?? null);
  const inBatches = size > 1;
  /** The network and the software in the delay, where the study names both. */
  const parted = (f: { label: string; value: unknown }) => {
    const [low, high] = Array.isArray(f.value) ? f.value : [];
    return own &&
      f.label.startsWith("Fixed delay") &&
      typeof low === "number" &&
      low === high
      ? delayParts(study!, own.shared, low)
      : null;
  };
  /** What the study checks its limits on, if it checks this one. */
  const judged = (key: string) => {
    const value = own?.point.metrics[key]?.p50;
    const info = study?.metrics.find((s) => s.key === key);
    const limited = study?.thresholds.some((t) =>
      t.limits.some((l) => l.metric === key),
    );
    return value != null && info && limited ? { value, info } : undefined;
  };
  // The study checks another figure than the median, and a run that stopped does not have it.
  const unjudged = (key: string) =>
    !ok &&
    !judged(key) &&
    !!study?.thresholds.some((t) => t.limits.some((l) => l.metric === key));
  // What the charts of the study show of this run, if the page does not say it otherwise.
  const charted = study && own ? chartedOf(study, own) : [];
  const slower =
    place?.slow &&
    study?.charts
      .flatMap((c) => study.metrics.filter((s) => s.key === c.slow?.metric))
      .find((s) => s.definition);
  const prompt = d.setup?.find((f) => f.label === "Prompt tokens per request");
  const cards = (["ttft_s", "tpot_s"] as const).filter((key) => !unjudged(key));
  const perToken = !!detailed?.length || split?.scope === "token";
  return (
    <>
      {!ok && <FailureCard d={d} onTrace={onTrace} />}
      <Card
        title={d.tokens ? "How fast are the tokens?" : "How long did it take?"}
        subtitle={`Load: ${loadOf(d).text}.`}
        className="answer-card"
      >
        {place?.machines && (
          <p className="limits-note one-of">
            <TriangleAlert size={15} />
            <span>
              <strong>
                One of {place.machines} equal machines is simulated.
              </strong>{" "}
              Each works alone on its own requests and would take the same
              times. This page shows this machine only; for “{place.series}” the
              study counts the requests in progress and the total speeds of all{" "}
              {place.machines} together.
            </span>
          </p>
        )}
        {place?.variant && (
          <p className="limits-note one-of">
            <TriangleAlert size={15} />
            <span>
              <strong>
                This run repeats a setting{" "}
                {variantWords({
                  key: place.variant,
                  words: place.variant_words,
                })}
                .
              </strong>{" "}
              The study shows it as a part of the thin line on the bar of that
              setting.
            </span>
          </p>
        )}
        {place?.slow && (
          <p className="limits-note one-of">
            <TriangleAlert size={15} />
            <span>
              <strong>This run has slower devices.</strong>{" "}
              {slower && slower.definition + " "}
              The study shows it under “With slower devices”.
            </span>
          </p>
        )}
        <div className="figures">
          {d.tokens ? (
            <>
              {cards.map((key) => (
                <TokenFigure
                  key={key}
                  d={d}
                  metric={key}
                  judged={judged(key)}
                />
              ))}
              {cards.length < 2 && (
                <p className="hint">
                  The run stopped early, so the figures that the limits below
                  are checked on have no value. What was measured until then is
                  in the table below.
                </p>
              )}
              {d.tokens.requests > 1 &&
                (ok || d.tokens.output_tokens_per_s != null) && (
                  <Figure
                    label="All requests together"
                    value={
                      d.tokens.output_tokens_per_s == null
                        ? "N/A"
                        : `${number(d.tokens.output_tokens_per_s)} tokens/s`
                    }
                    foot="Output tokens divided by the time from the first arrival to the last token"
                  />
                )}
            </>
          ) : (
            <>
              <Figure
                label={<TermTip term="makespan" />}
                value={quantity(d.summary.makespan_s, "s")}
              />
              <Figure
                label="Request latency"
                value={quantity(median(waits), "s")}
                foot={
                  samples > 1
                    ? `Median of ${samples} requests; slowest ${quantity(waits.length ? Math.max(...waits) : null, "s")}`
                    : samples === 1
                      ? "The only request"
                      : "No request finished"
                }
              />
            </>
          )}
        </div>
        {d.tokens && prompt && [prompt.value].flat().every((n) => n === 1) && (
          <p className="hint">
            The prompt has one token only, so the time to first token leaves out
            how long a real prompt takes to read.
          </p>
        )}
        {charted.length > 0 && (
          <p className="hint">
            In the charts of the study:{" "}
            {charted.map(({ info, value }, i) => (
              <span key={info.key}>
                {i > 0 && "; "}
                {info.definition ? (
                  <TermTip
                    term={{ term: info.label, definition: info.definition }}
                  />
                ) : (
                  info.label
                )}{" "}
                {quantity(value, info.unit)}
              </span>
            ))}
            .
            {charted
              .filter(
                ({ info, value }) =>
                  info.unit === "token/s" &&
                  info.definition &&
                  d.tokens?.output_tokens_per_s != null &&
                  Math.abs(value / d.tokens.output_tokens_per_s - 1) > 0.01,
              )
              .map(({ info }) => (
                <span key={info.key}>
                  {" "}
                  {info.label} is not “All requests together” above, because the
                  study counts it another way: {lower(info.definition!)}
                </span>
              ))}
          </p>
        )}
        {catalog.data?.devices && (
          <DeviceFigures keys={devices} file={catalog.data.devices} />
        )}
        {place && <ErrorBox error={studyQuery.error} />}
        {own ? (
          <Limits
            study={study!}
            point={own.point}
            thresholds={study!.thresholds}
            runs={own.shared.n_runs}
            random={own.shared.stochastic}
          />
        ) : (
          d.tokens &&
          !studyQuery.isLoading && (
            <p className="hint">
              No limits to check: this run is not part of a study that defines
              what counts as usable.
            </p>
          )
        )}
      </Card>
      {parts && (
        <Card
          title={
            perToken
              ? "Where does the time of one token go?"
              : "Where did the time go?"
          }
          subtitle={
            perToken
              ? "Average over the tokens after the first. Each moment is counted once, under the first part that applies."
              : "From the first arrival to the end of the run. Each moment is counted once, under the first part that applies."
          }
        >
          <SplitBar
            parts={parts}
            total={perToken ? "Total per token" : "Total"}
          />
        </Card>
      )}
      <div className="builder-grid">
        <Card title="What was simulated">
          {d.setup ? (
            <dl className="facts">
              {modelOf && (
                <div>
                  <dt>Model in this study</dt>
                  <dd>
                    {String(modelOf.value)}
                    {modelOf.note && <small>{modelOf.note}</small>}
                  </dd>
                </div>
              )}
              {named.length > 0 && (
                <div>
                  <dt>Kind of computer</dt>
                  <dd>
                    {named.join("; ")}
                    {profile && (
                      <small>hardware profile {String(profile.value)}</small>
                    )}
                  </dd>
                </div>
              )}
              {d.setup
                .filter((f) => !(named.length && f === profile))
                .map((f) => (
                  <div key={f.label}>
                    <dt>{f.label}</dt>
                    <dd>
                      {fact(f.value, f.unit)}
                      {parted(f) && <small>{parted(f)}</small>}
                    </dd>
                  </div>
                ))}
            </dl>
          ) : (
            <p className="hint">
              The stored configuration is missing or cannot be read.
            </p>
          )}
        </Card>
        <Card
          title="What this result assumes"
          subtitle="It holds within this model and for these speeds."
        >
          <ul className="assumptions">
            {d.manifest.synthetic_hardware && (
              <li>
                The hardware is synthetic: its speeds and delays are assumed,
                not measured.
              </li>
            )}
            {!d.manifest.synthetic_hardware && place?.hardware_note && (
              <li>
                The devices stand for real products, but nothing was measured
                for this run. {place.hardware_note}
              </li>
            )}
            {assumed.map((a) => (
              <li key={a}>{plainAssumptions[a] ?? a}</li>
            ))}
          </ul>
          {assumed.some((a) => plainAssumptions[a]) && (
            <details>
              <summary>Exact wording stored with the run</summary>
              <ul className="assumptions">
                {assumed.map((a) => (
                  <li key={a}>{a}</li>
                ))}
              </ul>
            </details>
          )}
        </Card>
      </div>
      {d.llm_metrics && (
        <Card
          title="Decoder performance"
          subtitle={`${inBatches ? `One row per batch of ${size} requests, which get their tokens together` : "One row per request"}. A token counts once it is back at the first stage; runs made before that return trip was modeled leave it out.`}
        >
          <TableWrap>
            <table>
              <thead>
                <tr>
                  <th>{inBatches ? "Batch" : "Request"}</th>
                  <th>
                    <TermTip term="ttft" />
                  </th>
                  <th>
                    <TermTip term="tpot" />
                    <small>over the whole answer, stalls included</small>
                  </th>
                  <th>{inBatches ? "Tokens of the whole batch" : "Tokens"}</th>
                  <th>Gaps between tokens</th>
                </tr>
              </thead>
              <tbody>
                {d.llm_metrics.requests.map((r) => (
                  <tr key={r.request_id}>
                    <td>{requestName(r.request_id, size)}</td>
                    <td>{quantity(r.ttft_s, "s")}</td>
                    <td>{quantity(r.tpot_s, "s")}</td>
                    <td>
                      {number(r.delivered_tokens)}
                      {inBatches && (
                        <small>
                          {r.delivered_tokens % size
                            ? `all ${size} requests together`
                            : `${size} requests × ${number(r.delivered_tokens / size)}`}
                        </small>
                      )}
                    </td>
                    <td>{gaps(r.itl_s)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableWrap>
        </Card>
      )}
      <Card>
        <details className="first">
          <summary>More measurements</summary>
          <dl className="facts">
            {[
              ["Total run time", quantity(d.summary.makespan_s, "s")],
              [
                `${inBatches ? "Batches" : "Requests"} finished`,
                number(m.completed_requests),
              ],
              [
                `${inBatches ? "Batches" : "Requests"} unfinished`,
                number(m.unfinished_requests),
              ],
              [
                `${inBatches ? "Batches" : "Requests"} per second`,
                number(m.throughput_requests_per_s),
              ],
              [
                `${inBatches ? "Batch" : "Request"} latency, median`,
                quantity(median(waits), "s"),
              ],
              ...(samples >= enough
                ? [
                    [
                      `${inBatches ? "Batch" : "Request"} latency, p95`,
                      quantity(m.p95_latency_s, "s"),
                    ],
                  ]
                : [
                    [
                      `${inBatches ? "Batch" : "Request"} latency, p95`,
                      `Not shown: ${samples} finished, at least ${enough} needed`,
                    ],
                  ]),
              ...(d.data_moved
                ? [
                    [
                      "Data sent between hosts, over the network",
                      bytes(d.data_moved.between_hosts),
                    ],
                    [
                      "Data copied inside a host, between memories or from disk",
                      bytes(d.data_moved.inside_hosts),
                    ],
                  ]
                : []),
              ["All data moved", bytes(m.bytes_transferred)],
              [
                "Computing and transferring at once",
                quantity(m.compute_transfer_overlap_s, "s"),
              ],
              ...Object.entries(m.peak_memory_bytes ?? {}).map(([k, v]) => [
                `Peak memory in ${k}`,
                memory(v),
              ]),
            ].map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </details>
        {d.critical_path && (
          <details>
            <summary>Critical path: one possible explanation</summary>
            <p className="hint">
              <TermTip term="criticalPath">The critical path</TermTip> is one
              possible explanation of this schedule. When several steps tie,
              another chain of another length would fit the same run, so use the
              time split above to see where the time went.{" "}
              {d.critical_path.limitations}
            </p>
            <details>
              <summary>
                Raw data, {d.critical_path.activity_ids.length} steps
              </summary>
              <JsonView value={d.critical_path} />
            </details>
          </details>
        )}
        {d.bounds != null && (
          <details>
            <summary>Lower bounds and gaps, raw data</summary>
            <JsonView value={d.bounds} />
          </details>
        )}
      </Card>
    </>
  );
}

/** What each stop reason of the engine means. */
const failures: Record<string, string> = {
  INITIAL_CAPACITY_BLOCKED:
    "The data that has to be in memory before the start does not fit, so nothing ran.",
  CAPACITY_BLOCKED:
    "The run got stuck: a step needed more free memory than would ever become available.",
  PERMANENT_ZERO_CAPACITY:
    "The run got stuck: work was left on a link or device whose capacity stayed at zero.",
  NO_PROGRESS:
    "The run got stuck: steps were left waiting and nothing could start any more.",
  MAX_SIM_TIME:
    "The run was cut off at its limit of simulated time. It might have finished later.",
  MAX_EVENTS:
    "The run was cut off at its limit of simulation events. It might have finished later.",
  MAX_SAME_TIME_TRANSITIONS:
    "The run was cut off because too many steps followed each other without time passing.",
};
type Shortage = { free_bytes?: number; required_bytes?: number };
/** Memory that was too small, from the snapshot; steps waiting for the same pool count once. */
function shortages(failure: unknown): [string, Shortage][] {
  const snapshot = (failure ?? {}) as {
    initial_allocations?: Record<string, Shortage>;
    waiting?: Record<string, { pools?: Record<string, Shortage> }>;
  };
  const found = new Map<string, Shortage>();
  for (const pools of [
    snapshot.initial_allocations,
    ...Object.values(snapshot.waiting ?? {}).map((w) => w.pools),
  ])
    for (const [pool, need] of Object.entries(pools ?? {}))
      if (!found.has(pool)) found.set(pool, need);
  return [...found];
}

function FailureCard({ d, onTrace }: { d: Detail; onTrace: () => void }) {
  const reason = d.summary.failure_reason;
  const raw = d.failure ?? d.invalid;
  return (
    <Card title="This run did not finish" className="failure-card">
      <p className="failure-reason">
        {(reason && failures[reason]) ??
          (d.invalid
            ? "The input was rejected before the simulation started."
            : "No reason was recorded.")}
      </p>
      {reason?.includes("CAPACITY_BLOCKED") &&
        shortages(d.failure)
          .slice(0, 3)
          .map(([pool, need]) => (
            <p className="hint" key={pool}>
              Memory <code>{pool}</code>: {memory(need.required_bytes)} needed,{" "}
              {memory(need.free_bytes)} free.
            </p>
          ))}
      <p className="hint">
        Any time below covers only what was completed before it stopped.
        {reason && (
          <>
            {" "}
            Code: <code>{reason}</code>.
          </>
        )}
      </p>
      {raw != null && (
        <details>
          <summary>State when it stopped, raw data</summary>
          <JsonView value={raw} />
        </details>
      )}
      <p className="hint">
        <button onClick={onTrace}>Inspect trace and waiting reasons →</button>
      </p>
    </Card>
  );
}

function gaps(values: number[]) {
  if (!values.length) return "N/A";
  const [low, high] = [Math.min(...values), Math.max(...values)].map((v) =>
    quantity(v, "s"),
  );
  return low === high ? low : `${low} to ${high}`;
}

function Figure({
  label,
  value,
  foot,
  second,
}: {
  label: ReactNode;
  value: string;
  foot?: string;
  second?: string;
}) {
  return (
    <div className="figure-number">
      <span>{label}</span>
      <strong>{value}</strong>
      {foot && <small>{foot}</small>}
      {second && <small>{second}</small>}
    </div>
  );
}

/**
 * The large number is the one the limits are checked on. A study may measure the slowest
 * batch, or a part of the answer only, so the run's own median then comes second.
 */
function TokenFigure({
  d,
  metric,
  judged,
}: {
  d: Detail;
  metric: "ttft_s" | "tpot_s";
  judged?: { value: number; info: StudyMetric };
}) {
  const { n, p50, max } = d.tokens![metric];
  const size = d.tokens!.batch_size ?? 1;
  const first = metric === "ttft_s";
  const unit = size > 1 ? "batches" : "requests";
  const speed = (seconds: number) =>
    `${quantity(1 / seconds, "token/s")}${size > 1 ? ` for each of the ${size} requests in a batch` : ""}`;
  const other =
    judged &&
    p50 != null &&
    Math.abs(judged.value - p50) > 1e-3 * Math.abs(judged.value);
  if (other) {
    const { value, info } = judged;
    const own = `${quantity(p50, "s")}${n > 1 ? `, median of ${n} ${unit}; slowest ${quantity(max, "s")}` : ""}`;
    return (
      <Figure
        label={<TermTip term={first ? "ttft" : "tpot"}>{info.label}</TermTip>}
        value={quantity(value, "s")}
        foot={[
          info.definition,
          !first && value > 0 && `${speed(value)}.`,
          "The limits below are checked on this.",
        ]
          .filter(Boolean)
          .join(" ")}
        second={
          first
            ? `All waits: ${own}.`
            : d.tokens!.requests > 1 && value < p50
              ? `Averaged over whole answers, as in the TPOT column below: ${own}. Those are longer because they include the stalls while the prompts of other ${unit} are processed. The large number leaves the stalls out.`
              : `Average over whole answers, as in the TPOT column below: ${own}.`
        }
      />
    );
  }
  const foot = [
    first
      ? `From the arrival of the ${size > 1 ? "batch" : "request"}`
      : p50
        ? `After the first token, ${speed(p50)}`
        : "Needs at least two tokens",
    n > 1 && `median of ${n} ${unit}, slowest ${quantity(max, "s")}`,
  ];
  return (
    <Figure
      label={
        <TermTip term={first ? "ttft" : "tpot"}>
          {first
            ? "Time to first token (TTFT)"
            : "Time per output token (TPOT)"}
        </TermTip>
      }
      value={quantity(p50, "s")}
      foot={foot.filter(Boolean).join("; ")}
    />
  );
}

function Limits({
  study,
  point,
  thresholds,
  runs,
  random,
}: {
  study: Study;
  point: Point;
  thresholds: Threshold[];
  runs: number;
  random: boolean;
}) {
  if (!thresholds.length) return null;
  const metric = (key: string): StudyMetric | undefined =>
    study.metrics.find((m) => m.key === key);
  const judged = (key: string) => point.metrics[key]?.p50;
  const second = metric(secondOf(study, "tpot_s") ?? "");
  const doubted =
    second?.definition &&
    judged(second.key) != null &&
    thresholds.some((t) => judge(point, t, study).state === "unknown");
  return (
    <div className="run-limits">
      {thresholds.map((t) => {
        const verdict = judge(point, t, study);
        return (
          <div key={t.id}>
            <VerdictMark verdict={verdict} />
            <span>
              <strong>{t.label}</strong>:{" "}
              {t.limits
                .map((l) => {
                  const info = metric(l.metric);
                  const value = judged(l.metric);
                  const limit = `${l.max != null ? "at most" : "at least"} ${quantity(l.max ?? l.min, info?.unit)}`;
                  return `${info?.label ?? l.metric} ${value == null ? limit : `${quantity(value, info?.unit)} (${limit})`}`;
                })
                .join(" and ")}
              {verdict.state !== "meets" && (
                <small>
                  {point.n_success ? verdict.reason : "this run did not finish"}
                </small>
              )}
            </span>
          </div>
        );
      })}
      {doubted && (
        <p className="limits-note">
          <span>
            <strong>{second.label}.</strong> {sentences(second.definition!)[0]}
          </span>
        </p>
      )}
      {random && (
        <p className="limits-note">
          <TriangleAlert size={15} />
          <span>
            This is one of {runs} random runs at this point. Whether the limits
            hold in general is judged over all of them, under{" "}
            <Link to={"/#study-" + study.id}>Results</Link>.
          </span>
        </p>
      )}
    </div>
  );
}

function SplitBar({ parts, total: name }: { parts: Part[]; total: string }) {
  const total = parts.reduce((sum, p) => sum + p.seconds, 0);
  if (!total) return <p className="hint">No time passed in this run.</p>;
  const share = (p: Part) => {
    const value = (100 * p.seconds) / total;
    return p.seconds === 0
      ? "0%"
      : value < 0.1
        ? "under 0.1%"
        : `${number(Number(value.toPrecision(3)))}%`;
  };
  return (
    <div className="split">
      <div
        className="split-bar"
        role="img"
        aria-label={parts.map((p) => `${p.label} ${share(p)}`).join(", ")}
      >
        {parts
          .filter((p) => p.seconds > 0)
          .map((p) => (
            <i
              key={p.key}
              title={`${p.label}: ${quantity(p.seconds, "s")}, ${share(p)}`}
              style={{ flexGrow: p.seconds / total, background: p.color }}
            />
          ))}
      </div>
      <dl>
        {parts.map((p) => (
          <div key={p.key}>
            <dt>
              <i className="swatch" style={{ background: p.color }} />
              {p.label}
              {p.definition && <small>{p.definition}</small>}
            </dt>
            <dd>
              {quantity(p.seconds, "s")}
              <small>{share(p)}</small>
            </dd>
          </div>
        ))}
        <div className="total">
          <dt>{name}</dt>
          <dd>{quantity(total, "s")}</dd>
        </div>
      </dl>
    </div>
  );
}
