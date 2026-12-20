import { useState } from "react";
import { useQueries } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { Minus, TriangleAlert, TrendingDown, TrendingUp } from "lucide-react";
import { api } from "./api";
import type { Detail, Series } from "./types";
import {
  Card,
  Empty,
  ErrorBox,
  Loading,
  PageTitle,
  Status,
  TermTip,
  TableWrap,
} from "./ui";
import { bytes, delta, fact, memory } from "./format";
import { quantity, ratioText, sameWithin, standing } from "./study";
import { latencies, latencyUnit, loadOf, median, runName } from "./runs";
import type { simulatorTerms } from "./terms";
import { OverlayChart } from "./Charts";

type Row = {
  label: string;
  term?: keyof typeof simulatorTerms;
  /** Which direction is better; a cost or size that is neither is left without. */
  better?: "lower" | "higher";
  /** What sets it apart from a row that looks the same. */
  about?: string;
  unit: string;
  value: (d: Detail) => number | null | undefined;
  format: (value: unknown) => string;
  note?: (d: Detail) => string | null;
};
const many =
  (key: "ttft_s" | "tpot_s") =>
  (d: Detail): string | null => {
    const n = d.tokens?.[key].n ?? 0;
    return n > 1 ? `median of ${n} ${latencyUnit(d.tokens)}` : null;
  };
const rows: Row[] = [
  {
    label: "Time to first token (TTFT)",
    term: "ttft",
    better: "lower",
    unit: "s",
    value: (d) => d.tokens?.ttft_s.p50,
    format: (v) => quantity(v, "s"),
    note: many("ttft_s"),
  },
  {
    label: "Time per output token (TPOT)",
    term: "tpot",
    better: "lower",
    unit: "s",
    value: (d) => d.tokens?.tpot_s.p50,
    format: (v) => quantity(v, "s"),
    note: many("tpot_s"),
  },
  {
    label: "Output tokens per second, all requests",
    better: "higher",
    unit: "",
    value: (d) => d.tokens?.output_tokens_per_s,
    format: (v) => quantity(v, "tokens/s"),
  },
  {
    label: "Request latency",
    about: "How long one request takes, from its arrival to its last token.",
    better: "lower",
    unit: "s",
    value: (d) => median(latencies(d)),
    format: (v) => quantity(v, "s"),
    note: (d) =>
      latencies(d).length > 1
        ? `median of ${latencies(d).length} ${latencyUnit(d.tokens)}`
        : null,
  },
  {
    label: "Total run time",
    about:
      "How long all requests take together. With a single request it equals the request latency.",
    term: "makespan",
    better: "lower",
    unit: "s",
    value: (d) => d.summary.makespan_s,
    format: (v) => quantity(v, "s"),
  },
  {
    label: "Data sent between hosts, over the network",
    unit: "",
    value: (d) => d.data_moved?.between_hosts,
    format: bytes,
  },
  {
    label: "Data copied inside a host, between memories or from disk",
    unit: "",
    value: (d) => d.data_moved?.inside_hosts,
    format: bytes,
  },
  {
    label: "All data moved",
    unit: "",
    value: (d) => d.summary.metrics?.bytes_transferred,
    format: bytes,
  },
];

function Change({
  row,
  d,
  base,
  comparable,
}: {
  row: Row;
  d: Detail;
  base?: Detail;
  /** Whether both runs had the same work to do. */
  comparable: boolean;
}) {
  if (d.id === base?.id) return <small>Baseline</small>;
  const [value, from] = [row.value(d), base && row.value(base)];
  if (value == null || from == null) return <small>Cannot compare</small>;
  if (!row.better || !value || !from)
    return <small className="change">{delta(value, from)}</small>;
  const ratio = row.better === "lower" ? from / value : value / from;
  const text = ratioText(ratio, row.unit);
  if (!comparable)
    return <small className="change">{text}, with a different load</small>;
  const state = (["worse", "same", "better"] as const)[standing(ratio) + 1];
  const Icon =
    state === "same"
      ? Minus
      : (state === "better") === (row.better === "higher")
        ? TrendingUp
        : TrendingDown;
  return (
    <small className={"change " + state}>
      <Icon size={14} aria-hidden />
      {state === "same"
        ? ratio === 1
          ? "No change"
          : "About the same"
        : `${text} (${state})`}
    </small>
  );
}

export function Compare() {
  const [params] = useSearchParams();
  const ids = [
    ...new Set((params.get("runs") ?? "").split(",").filter(Boolean)),
  ].slice(0, 4);
  const [baseline, setBaseline] = useState(ids[0]);
  const results = useQueries({
    queries: ids.map((id) => ({
      queryKey: ["run", id],
      queryFn: () => api<Detail>("/runs/" + id),
    })),
  });
  const data = results.map((r) => r.data).filter((d): d is Detail => !!d);
  // The chosen baseline may be a run that is no longer stored.
  const base = data.find((d) => d.id === baseline) ?? data[0];
  const shown = rows.filter((r) => data.some((d) => r.value(d) != null));
  const loads = data.map((d) => loadOf(d).text);
  const unlike = new Set(loads).size > 1;
  const partly = data.filter((d) => loadOf(d).partly);
  const baseLoad = base && loadOf(base).text;
  const assumed = data.filter((d) => d.manifest.synthetic_hardware).length;
  const real = data.filter(
    (d) => !d.manifest.synthetic_hardware && d.study?.hardware_note,
  ).length;
  const random = data.filter((d) => d.manifest.model_level === "D").length;
  const unfinished = data.filter((d) => d.summary.status !== "SUCCESS").length;
  return (
    <>
      <PageTitle
        eyebrow="Compare runs"
        title="Which run is better, and by how much?"
        description="Every change is measured against one baseline run. What was set up differently is listed below the results."
        actions={
          <Link className="button" to="/runs">
            Choose other runs
          </Link>
        }
      />
      {ids.length < 2 ? (
        <Empty title="Select at least two runs">
          Use the checkboxes on the runs page to compare up to four runs.
        </Empty>
      ) : results.some((r) => r.isPending) ? (
        <Loading what="the selected runs" />
      ) : data.length < 2 ? (
        <>
          <ErrorBox error={results.find((r) => r.error)?.error} />
          <Empty title="Nothing to compare">
            {ids.length - data.length} of the {ids.length} selected runs could
            not be read. They may have been deleted or are being written again.
          </Empty>
        </>
      ) : (
        <>
          <ErrorBox error={results.find((r) => r.error)?.error} />
          <div className="remarks">
            {real > 0 && (
              <p>
                <TriangleAlert size={15} />
                <span>
                  <strong>
                    Simulated with{" "}
                    <TermTip term="publicHardware">
                      public figures of real products
                    </TermTip>
                    {real < data.length && ` (${real} of ${data.length} runs)`}.
                  </strong>{" "}
                  These are results of a model, not measurements.
                </span>
              </p>
            )}
            {assumed > 0 && (
              <p>
                <TriangleAlert size={15} />
                <span>
                  <strong>
                    Simulated on{" "}
                    <TermTip term="synthetic">synthetic hardware</TermTip>
                    {assumed < data.length &&
                      ` (${assumed} of ${data.length} runs)`}
                    .
                  </strong>{" "}
                  These are results of a model, not measurements.
                </span>
              </p>
            )}
            {unlike && (
              <p role="alert">
                <TriangleAlert size={15} />
                <span>
                  <strong>The runs carry different loads:</strong>{" "}
                  {[...new Set(loads)].join(" against ")}. A shorter time may
                  only mean less work, so nothing is called better or worse
                  between them.
                </span>
              </p>
            )}
            {!unlike && partly.length > 0 && (
              <p>
                <TriangleAlert size={15} />
                <span>
                  <strong>The loads may differ.</strong> The stored files of{" "}
                  {partly.map(runName).join(", ")} do not say everything about
                  the load, such as the prompt length.
                </span>
              </p>
            )}
            {random > 0 && (
              <p>
                <TriangleAlert size={15} />
                <span>
                  <strong>
                    {random === data.length
                      ? "The network is random in these runs"
                      : `The network is random in ${random} of these runs`}
                    .
                  </strong>{" "}
                  Each run is one sample, so a difference here can be chance.
                </span>
              </p>
            )}
            {unfinished > 0 && (
              <p>
                <TriangleAlert size={15} />
                <span>
                  <strong>
                    {unfinished} of {data.length} runs did not finish.
                  </strong>{" "}
                  Their times cover only what was completed.
                </span>
              </p>
            )}
          </div>
          <Card
            title="Outcome comparison"
            subtitle={`Lower is better for times. The change is relative to the baseline; within ${sameWithin * 100}% it counts as about the same.`}
            actions={
              <label className="inline-field">
                Baseline
                <select
                  aria-label="Comparison baseline"
                  value={base.id}
                  onChange={(e) => setBaseline(e.target.value)}
                >
                  {data.map((d) => (
                    <option value={d.id} key={d.id}>
                      {runName(d)}
                    </option>
                  ))}
                </select>
              </label>
            }
          >
            <TableWrap>
              <table className="compare-table">
                <RunHeads data={data} first="Result" />
                <tbody>
                  <tr>
                    <th scope="row">Load</th>
                    {data.map((d, i) => (
                      <td key={d.id}>{loads[i]}</td>
                    ))}
                  </tr>
                  {shown.map((r) => (
                    <tr key={r.label}>
                      <th scope="row">
                        {r.term ? (
                          <TermTip term={r.term}>{r.label}</TermTip>
                        ) : (
                          r.label
                        )}
                        {r.about && <small>{r.about}</small>}
                        {r.better && <small>{r.better} is better</small>}
                      </th>
                      {data.map((d) => (
                        <td key={d.id}>
                          <strong>{r.format(r.value(d))}</strong>
                          {r.note?.(d) && <small>{r.note(d)}</small>}
                          <Change
                            row={r}
                            d={d}
                            base={base}
                            comparable={loads[data.indexOf(d)] === baseLoad}
                          />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableWrap>
          </Card>
          <Differences data={data} />
          <MemoryOverlay data={data} />
        </>
      )}
    </>
  );
}

function RunHeads({ data, first }: { data: Detail[]; first: string }) {
  return (
    <thead>
      <tr>
        <th scope="col">{first}</th>
        {data.map((d) => (
          <th scope="col" key={d.id}>
            <Link to={"/runs/" + d.id}>{runName(d)}</Link>
            {d.summary.status !== "SUCCESS" && (
              <div className="comparison-meta">
                <Status value={d.summary.status ?? "INCOMPLETE"} />
              </div>
            )}
          </th>
        ))}
      </tr>
    </thead>
  );
}

function Differences({ data }: { data: Detail[] }) {
  const labels = [
    ...new Set(data.flatMap((d) => (d.setup ?? []).map((f) => f.label))),
  ];
  const text = (d: Detail, label: string) => {
    const found = d.setup?.find((f) => f.label === label);
    return found ? fact(found.value, found.unit) : "Not applicable";
  };
  const differs = (label: string) =>
    new Set(data.map((d) => text(d, label))).size > 1;
  const unknown = data.filter((d) => !d.setup);
  const different = labels.filter(differs);
  const same = labels.filter((l) => !differs(l));
  const placements = new Set(data.map((d) => d.manifest.hashes?.placement));
  return (
    <Card
      title="What was set up differently"
      subtitle="A difference in results can only be credited to one of these if it is the only one."
    >
      {unknown.length > 0 && (
        <p className="hint">
          The configuration of {unknown.map(runName).join(", ")} could not be
          read.
        </p>
      )}
      <TableWrap>
        <table className="compare-table">
          <RunHeads data={data} first="Setting" />
          <tbody>
            {different.map((label) => (
              <tr key={label}>
                <th scope="row">{label}</th>
                {data.map((d) => (
                  <td key={d.id}>{text(d, label)}</td>
                ))}
              </tr>
            ))}
            {!different.length && (
              <tr>
                <td colSpan={data.length + 1}>
                  {placements.size > 1
                    ? "None of the listed settings differ, but the work is placed on the devices differently."
                    : "Nothing. All listed settings are the same."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </TableWrap>
      <details>
        <summary>The same in all runs ({same.length})</summary>
        <dl className="facts">
          {same.map((label) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{text(data[0], label)}</dd>
            </div>
          ))}
        </dl>
      </details>
      <details>
        <summary>Fingerprints of the exact inputs</summary>
        <p className="hint">
          Equal fingerprints mean identical inputs. The execution plan follows
          from the other inputs.
        </p>
        <TableWrap>
          <table className="compare-table">
            <RunHeads data={data} first="Input" />
            <tbody>
              {["hardware", "workload", "placement", "config", "execution"].map(
                (key) => (
                  <tr key={key}>
                    <th scope="row">{key}</th>
                    {data.map((d) => (
                      <td className="mono" key={d.id}>
                        {d.manifest.hashes?.[key]?.slice(0, 12) ?? "N/A"}
                      </td>
                    ))}
                  </tr>
                ),
              )}
            </tbody>
          </table>
        </TableWrap>
      </details>
    </Card>
  );
}

function MemoryOverlay({ data }: { data: Detail[] }) {
  const [open, setOpen] = useState(false),
    [pool, setPool] = useState("");
  const series = useQueries({
    queries: data.map((d) => ({
      queryKey: ["compare-series", d.id],
      queryFn: () => api<Series>("/runs/" + d.id + "/series"),
      enabled: open,
    })),
  });
  const peaks = (d: Detail) => d.summary.metrics?.peak_memory_bytes ?? {};
  const pools = [...new Set(data.flatMap((d) => Object.keys(peaks(d))))];
  if (!pools.length) return null;
  const chosen = pool || pools[0];
  return (
    <Card>
      <details
        className="first"
        onToggle={(e) => setOpen(e.currentTarget.open)}
      >
        <summary>Memory use</summary>
        <TableWrap>
          <table className="compare-table">
            <RunHeads data={data} first="Peak in each memory" />
            <tbody>
              {pools.map((p) => (
                <tr key={p}>
                  <th scope="row">{p}</th>
                  {data.map((d) => (
                    <td key={d.id}>{memory(peaks(d)[p])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
        <label className="inline-field">
          Memory over time in
          <select
            aria-label="Comparison memory pool"
            value={chosen}
            onChange={(e) => setPool(e.target.value)}
          >
            {pools.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
        </label>
        <p className="hint">
          Memories are matched by name only. The same name in two runs can be
          different hardware.
        </p>
        <ErrorBox error={series.find((r) => r.error)?.error} />
        {open && series.some((r) => r.isPending) ? (
          <Loading />
        ) : (
          <OverlayChart
            pool={chosen}
            entries={series.flatMap((r, i) =>
              r.data ? [{ name: runName(data[i]), data: r.data }] : [],
            )}
          />
        )}
      </details>
    </Card>
  );
}
