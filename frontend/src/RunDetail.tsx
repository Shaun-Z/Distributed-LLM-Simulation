import { Fragment, useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import {
  Copy,
  Download,
  Play,
  Pause,
  SkipBack,
  Search,
  ArrowLeft,
} from "lucide-react";
import { api } from "./api";
import type {
  Detail,
  Draft,
  Series,
  Specs,
  TimelineRow,
  TracePage,
} from "./types";
import {
  Badge,
  Card,
  Empty,
  ErrorBox,
  JsonView,
  Loading,
  PageTitle,
  Status,
  TermTip,
  TableWrap,
} from "./ui";
import { bytes, duration, number, percent } from "./format";
import { Graphs } from "./Graphs";
import { RunOverview } from "./RunOverview";
import { HardwareMark } from "./Devices";
import { oneToken, placeText, requestName, tooShortToSee } from "./runs";
import { simulatorTerms } from "./terms";
import { ResourceChart, ResourceStrips, TimelineChart } from "./Charts";

const none: string[] = [];
/** Tabs that a reader of the result does not need, and who does. */
const details: Record<string, string> = {
  graphs:
    "For checking how the run was set up: the devices and links, and which step waits for which.",
  trace:
    "For checking the simulator itself: every event it recorded, in order, and the state at a failure.",
  configuration:
    "For repeating or changing this run: the exact inputs, versions and stored files.",
};
export function RunDetail() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const { state } = useLocation();
  const [tab, setTab] = useState("overview"),
    [selected, setSelected] = useState(""),
    [search, setSearch] = useState(""),
    [request, setRequest] = useState(""),
    [start, setStart] = useState(""),
    [end, setEnd] = useState(""),
    [cursor, setCursor] = useState(0),
    [playing, setPlaying] = useState(false),
    [pool, setPool] = useState(""),
    [resource, setResource] = useState(""),
    [path, setPath] = useState(false),
    [allResources, setAllResources] = useState(false),
    [whole, setWhole] = useState(false),
    [error, setError] = useState<unknown>(null);
  const detail = useQuery({
    queryKey: ["run", id],
    queryFn: () => api<Detail>("/runs/" + id),
  });
  const specs = useQuery({
    queryKey: ["specs", id, "brief"],
    queryFn: () => api<Specs>("/runs/" + id + "/specs?brief=true"),
    // Only these tabs need it, and none of them needs every operator.
    enabled: ["graphs", "timeline", "resources", "configuration"].includes(tab),
  });
  // With every operator and step: hundreds of megabytes for a long run of a real model.
  const full = useQuery({
    queryKey: ["specs", id],
    queryFn: () => api<Specs>("/runs/" + id + "/specs"),
    enabled: whole,
    retry: false,
  });
  const query = new URLSearchParams();
  if (search) query.set("search", search);
  if (request) query.set("request", request);
  if (start !== "") query.set("start", start);
  if (end !== "") query.set("end", end);
  const timeline = useQuery({
    queryKey: ["timeline", id, query.toString()],
    queryFn: () => api<TimelineRow[]>("/runs/" + id + "/timeline?" + query),
    enabled: tab === "timeline",
  });
  const range = new URLSearchParams();
  if (start !== "") range.set("start", start);
  if (end !== "") range.set("end", end);
  const series = useQuery({
    queryKey: ["series", id, range.toString()],
    queryFn: () => api<Series>("/runs/" + id + "/series?" + range),
    enabled: tab === "resources",
  });
  const finish = detail.data?.summary.finish_time_s ?? 0;
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(
      () =>
        setCursor((t) => {
          const next = Math.min(finish, t + finish / 120);
          if (next >= finish) setPlaying(false);
          return next;
        }),
      80,
    );
    return () => clearInterval(timer);
  }, [playing, finish]);
  useEffect(() => {
    setTab("overview");
    setWhole(false);
    setSelected("");
    setSearch("");
    setStart("");
    setEnd("");
    setCursor(0);
    setPlaying(false);
  }, [id]);
  async function copy() {
    try {
      const d = await api<Draft>("/runs/" + id + "/draft");
      sessionStorage.setItem("copy-draft", JSON.stringify(d));
      navigate("/new?copy=1");
    } catch (e) {
      setError(e);
    }
  }
  function selectActivity(identifier: string) {
    // The brief form does not list every replica of a step.
    const execution = (full.data ?? specs.data)?.execution;
    const replicas = new Set(
      (execution?.replicas ?? [])
        .filter((r) => r.tensor_id === identifier)
        .map((r) => r.id),
    );
    const a =
      execution?.activities.find(
        (a) =>
          a.id === identifier ||
          a.op_id === identifier ||
          a.tensor_id === identifier,
      ) ??
      execution?.activities.find((a) =>
        [...a.input_replica_ids, ...a.output_replica_ids].some((id) =>
          replicas.has(id),
        ),
      );
    setSelected(a?.id ?? identifier);
    setSearch(a?.id ?? identifier);
    setTab("timeline");
  }
  if (detail.isPending) return <Loading what="this run" />;
  if (detail.error) return <ErrorBox error={detail.error} />;
  const d = detail.data!;
  // A run opened in a new tab does not know its chart, but it knows its study.
  const from = (state as { from?: string } | null)?.from;
  const back = from ?? (d.study && "study-" + d.study.id);
  const batch = d.tokens?.batch_size ?? 1;
  const token = oneToken(d, specs.data?.workload.requests);
  const busy = d.resources.filter((r) =>
    [r.service_integral, r.slot_utilization, r.exclusive_gate_fraction].some(
      (v) => Number(v) > 0,
    ),
  );
  const level = String(d.manifest.model_level ?? "");
  const model = simulatorTerms[level];
  const policy = d.setup?.find((f) => f.label === "Scheduler")?.value;
  return (
    <>
      <nav className="back" aria-label="Back">
        {back && (
          <Link className="back-button" to={"/#" + back}>
            <ArrowLeft size={14} /> Back to the{" "}
            {from === "checks" ? "published measurements" : "chart"} on Results
          </Link>
        )}
        <Link className="back-button" to="/runs">
          <ArrowLeft size={14} /> All runs
        </Link>
      </nav>
      <PageTitle
        eyebrow={d.study ? "Run in the study " + d.study.title : "Run"}
        title={d.study && d.label === d.directory ? d.study.series : d.label}
        description={
          d.study
            ? `${placeText(d.study)} · ${d.directory}`
            : d.directory !== d.label
              ? d.directory
              : `Run ${id.slice(0, 10)}`
        }
        actions={
          <>
            <Status value={d.summary.status ?? "INCOMPLETE"} />
            <button onClick={() => void copy()}>
              <Copy size={15} /> Duplicate configuration
            </button>
          </>
        }
      />
      <div className="run-meta">
        {d.manifest.synthetic_hardware && (
          <Badge tone="warning">
            <TermTip term="synthetic">Synthetic hardware</TermTip>
          </Badge>
        )}
        {!d.manifest.synthetic_hardware && d.study?.hardware_note && (
          <HardwareMark kind="public" />
        )}
        {model && (
          <Badge>
            <TermTip term={level as "A"}>
              {model.term}: {model.name}
            </TermTip>
          </Badge>
        )}
        {policy != null && (
          <Badge>
            <TermTip term={String(policy) as "fifo"}>
              {String(policy)} scheduling
            </TermTip>
          </Badge>
        )}
        <span>
          Seed <code>{String(d.manifest.seed ?? "N/A")}</code>
        </span>
      </div>
      <ErrorBox error={error} />
      <div className="tabs">
        {[
          "overview",
          "timeline",
          "resources",
          "graphs",
          "trace",
          "configuration",
        ].map((t) => (
          <Fragment key={t}>
            {t === "graphs" && <span>For checking details:</span>}
            <button
              className={tab === t ? "active" : ""}
              onClick={() => setTab(t)}
            >
              {t === "trace"
                ? "Trace & diagnostics"
                : t[0].toUpperCase() + t.slice(1)}
            </button>
          </Fragment>
        ))}
      </div>
      {details[tab] && (
        <p className="tab-intro">
          {details[tab]} What the run showed is under{" "}
          <button className="text-link" onClick={() => setTab("overview")}>
            Overview
          </button>
          .
        </p>
      )}
      {tab === "overview" && (
        <RunOverview detail={d} onTrace={() => setTab("trace")} />
      )}
      {tab === "graphs" &&
        (specs.isPending ? (
          <Loading />
        ) : specs.data ? (
          <Card
            title="Resource and dependency graphs"
            subtitle="Select a node to inspect its identity, costs, and relationships."
          >
            <Graphs
              specs={specs.data}
              onActivity={selectActivity}
              full={{
                data: full.data,
                error: full.error,
                ask: () => setWhole(true),
              }}
            />
          </Card>
        ) : (
          <ErrorBox error={specs.error} />
        ))}
      {tab === "timeline" && (
        <Card
          title="Execution timeline"
          subtitle={
            "A replay of recorded simulation time, not live execution progress." +
            (d.setup?.some((f) =>
              String(f.value).startsWith("one transfer at a time on "),
            )
              ? " Some links of this run send one transfer at a time: the bar of a transfer includes the wait for its turn, during which none of its bytes move."
              : "")
          }
          actions={
            <div className="legend-inline">
              <span className="dot teal" /> Compute{" "}
              <span className="dot purple" /> Transfer{" "}
              <span className="dot pale" /> Paler: fixed delay before it
              {d.critical_path && (
                <label>
                  <input
                    type="checkbox"
                    checked={path}
                    onChange={(e) => setPath(e.target.checked)}
                  />
                  Underline one possible{" "}
                  <TermTip term="criticalPath">critical path</TermTip>
                </label>
              )}
            </div>
          }
        >
          <div className="toolbar">
            <div className="search">
              <Search size={15} />
              <input
                aria-label="Filter activities"
                placeholder="Find an activity, operator, tensor…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <select
              aria-label={batch > 1 ? "Batch filter" : "Request filter"}
              value={request}
              onChange={(e) => setRequest(e.target.value)}
            >
              <option value="">All {batch > 1 ? "batches" : "requests"}</option>
              {specs.data?.workload.requests.map((r) => (
                <option key={r.id} value={r.id}>
                  {requestName(r.id, batch)}
                </option>
              ))}
            </select>
            <TimeRange
              start={start}
              end={end}
              setStart={setStart}
              setEnd={setEnd}
            />
            <button
              onClick={() => {
                setSearch("");
                setSelected("");
                setRequest("");
                setStart("");
                setEnd("");
              }}
            >
              Reset
            </button>
          </div>
          <div className="replay-controls">
            <button
              className="icon-button"
              aria-label="Reset replay"
              onClick={() => {
                setCursor(0);
                setPlaying(false);
              }}
            >
              <SkipBack size={15} />
            </button>
            <button
              className="icon-button"
              aria-label={playing ? "Pause replay" : "Play replay"}
              onClick={() => {
                if (cursor >= finish) setCursor(0);
                setPlaying((p) => !p);
              }}
            >
              {playing ? <Pause size={15} /> : <Play size={15} />}
            </button>
            <input
              aria-label="Replay simulation time"
              type="range"
              min={0}
              max={finish || 1}
              step={(finish || 1) / 1000}
              value={cursor}
              onChange={(e) => setCursor(Number(e.target.value))}
            />
            <code>{duration(cursor)}</code>
            <span className="muted">/ {duration(finish)}</span>
          </div>
          <ErrorBox error={timeline.error ?? specs.error} />
          {timeline.isPending || specs.isPending ? (
            <Loading />
          ) : (
            specs.data &&
            timeline.data && (
              <>
                {(tooShortToSee(timeline.data) || token) && (
                  <p className="strip-note timeline-note">
                    {tooShortToSee(timeline.data) &&
                      "Very short steps are drawn wider than they are, so a row can look busy all the time when it is not. Choose a shorter time to see the gaps. "}
                    {token && (
                      <button
                        aria-pressed={start === token[0] && end === token[1]}
                        onClick={() => {
                          setStart(token[0]);
                          setEnd(token[1]);
                        }}
                      >
                        Show only the second token
                      </button>
                    )}
                  </p>
                )}
                <TimelineChart
                  rows={timeline.data}
                  specs={specs.data}
                  selected={selected}
                  onSelect={setSelected}
                  critical={path ? d.critical_path!.activity_ids : none}
                  cursor={cursor}
                  from={start === "" ? undefined : Number(start)}
                  to={end === "" ? undefined : Number(end)}
                />
              </>
            )
          )}
          {selected && (
            <div className="selection-details">
              <div className="toolbar">
                <strong className="mono">{selected}</strong>
                <button onClick={() => setTab("trace")}>
                  Related trace events →
                </button>
                <button onClick={() => setSelected("")}>Clear selection</button>
              </div>
              <JsonView
                value={{
                  activity: (
                    full.data ?? specs.data
                  )?.execution?.activities.find((a) => a.id === selected),
                  timing: timeline.data?.find(
                    (a) => a.activity_id === selected,
                  ),
                }}
              />
            </div>
          )}
        </Card>
      )}
      {tab === "resources" && (
        <>
          <Card
            title="How full was each memory?"
            subtitle="Filled: allocated bytes. Dashed: capacity. Each strip has its own scale."
          >
            <div className="toolbar">
              <select
                aria-label="Memory pool"
                value={pool}
                onChange={(e) => setPool(e.target.value)}
              >
                <option value="">All memories in use</option>
                {series.data?.series
                  .filter((s) => s.kind === "memory")
                  .map((s) => (
                    <option key={s.id}>{s.id}</option>
                  ))}
              </select>
              <TimeRange
                start={start}
                end={end}
                setStart={setStart}
                setEnd={setEnd}
              />
            </div>
            <ErrorBox error={series.error} />
            {series.isPending || specs.isPending ? (
              <Loading />
            ) : (
              series.data && (
                <ResourceView
                  series={series.data}
                  kind="memory"
                  resource={pool}
                  hardware={specs.data?.hardware}
                />
              )
            )}
          </Card>
          <Card
            title="When was each link and memory busy?"
            subtitle="Filled: speed in use, as declared by the model. Dashed: speed available at that time. Each strip has its own scale. Links between hosts come first."
          >
            <div className="toolbar">
              <select
                aria-label="Service resource"
                value={resource}
                onChange={(e) => setResource(e.target.value)}
              >
                <option value="">All links and memories in use</option>
                {series.data?.series
                  .filter((s) => s.kind === "service")
                  .map((s) => (
                    <option key={s.id}>{s.id}</option>
                  ))}
              </select>
              {series.data?.downsampled && (
                <Badge tone="warning">Peak-preserving downsampling</Badge>
              )}
            </div>
            {series.isPending || specs.isPending ? (
              <Loading />
            ) : (
              series.data && (
                <ResourceView
                  series={series.data}
                  kind="service"
                  resource={resource}
                  hardware={specs.data?.hardware}
                />
              )
            )}
          </Card>
          <Card
            title="Integrated utilization"
            subtitle="Over the whole run. N/A means the measure does not apply to that resource."
            actions={
              busy.length < d.resources.length && (
                <label className="checkbox">
                  <input
                    type="checkbox"
                    checked={allResources}
                    onChange={(e) => setAllResources(e.target.checked)}
                  />
                  Show the {d.resources.length - busy.length} never used
                </label>
              )
            }
          >
            <TableWrap>
              <table>
                <thead>
                  <tr>
                    <th>Resource</th>
                    <th>Work served</th>
                    <th>
                      <TermTip term="serviceUtilization" />
                    </th>
                    <th>
                      <TermTip term="slotReservation" />
                    </th>
                    <th>
                      <TermTip term="exclusiveGate" />
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {(allResources ? d.resources : busy).map((r) => (
                    <tr key={r.resource_id}>
                      <td className="mono">{r.resource_id}</td>
                      <td>
                        {r.unit === "byte/s"
                          ? bytes(r.service_integral)
                          : number(r.service_integral)}
                      </td>
                      <td>{percent(r.service_utilization)}</td>
                      <td>{percent(r.slot_utilization)}</td>
                      <td>{percent(r.exclusive_gate_fraction)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableWrap>
          </Card>
        </>
      )}
      {tab === "trace" && (
        <TracePanel
          id={id}
          selected={selected}
          onSelect={setSelected}
          detail={d}
        />
      )}
      {tab === "configuration" && (
        <>
          <Card
            title="Run provenance"
            subtitle="Resolved inputs, versions, hashes, and assumptions."
          >
            <JsonView value={d.manifest} />
          </Card>
          <Card
            title="Resolved specifications"
            actions={
              <button onClick={() => void copy()}>
                <Copy size={14} /> Edit a copy
              </button>
            }
          >
            {specs.data ? (
              <>
                <details open>
                  <summary>Simulation configuration</summary>
                  <JsonView value={specs.data.config} />
                </details>
                <details>
                  <summary>Placement</summary>
                  <JsonView value={specs.data.placement} />
                </details>
                <details>
                  <summary>Hardware</summary>
                  <JsonView value={specs.data.hardware} />
                </details>
                <details
                  onToggle={(e) => e.currentTarget.open && setWhole(true)}
                >
                  <summary>Workload</summary>
                  {full.data ? (
                    <JsonView value={full.data.workload} />
                  ) : full.error ? (
                    <ErrorBox error={full.error} />
                  ) : (
                    <Loading />
                  )}
                </details>
              </>
            ) : (
              <ErrorBox error={specs.error} />
            )}
          </Card>
          <Artifacts id={id} names={d.artifacts} />
        </>
      )}
    </>
  );
}
function TimeRange({
  start,
  end,
  setStart,
  setEnd,
}: {
  start: string;
  end: string;
  setStart: (value: string) => void;
  setEnd: (value: string) => void;
}) {
  return (
    <div className="time-range">
      <input
        type="number"
        min="0"
        step="any"
        aria-label="Start time seconds"
        placeholder="Start (s)"
        value={start}
        onChange={(e) => setStart(e.target.value)}
      />
      <span>—</span>
      <input
        type="number"
        min="0"
        step="any"
        aria-label="End time seconds"
        placeholder="End (s)"
        value={end}
        onChange={(e) => setEnd(e.target.value)}
      />
    </div>
  );
}
function Artifacts({ id, names }: { id: string; names: string[] }) {
  return (
    <Card
      title="Experiment artifacts"
      subtitle="Download original files without modifying the run."
    >
      <div className="artifact-grid">
        {names.map((name) => (
          <a
            key={name}
            href={"/api/runs/" + id + "/artifacts/" + name}
            download
          >
            <Download size={14} />
            {name}
          </a>
        ))}
      </div>
    </Card>
  );
}
function TracePanel({
  id,
  selected,
  onSelect,
  detail,
}: {
  id: string;
  selected: string;
  onSelect: (id: string) => void;
  detail: Detail;
}) {
  const [offset, setOffset] = useState(0),
    [event, setEvent] = useState(""),
    [focus, setFocus] = useState<unknown>(null);
  const query = new URLSearchParams({ offset: String(offset), limit: "100" });
  if (event) query.set("event_type", event);
  if (selected) query.set("activity", selected);
  const trace = useQuery({
    queryKey: ["trace", id, query.toString()],
    queryFn: () => api<TracePage>("/runs/" + id + "/trace?" + query),
    enabled: detail.artifacts.includes("trace.jsonl"),
  });
  useEffect(() => setOffset(0), [event, selected]);
  return (
    <>
      <Card
        title="Event trace"
        subtitle="Events in the order they were simulated. The first ones usually only reserve memory, all at time 0. To see more, choose an event type such as ACTIVITY_STARTED or enter an activity ID; a single request can be picked under Timeline. Select an event for its full record."
      >
        <div className="toolbar">
          <select
            aria-label="Event type"
            value={event}
            onChange={(e) => {
              setEvent(e.target.value);
              setOffset(0);
            }}
          >
            <option value="">All event types</option>
            {[
              "ACTIVITY_STARTED",
              "ACTIVITY_FINISHED",
              "RATE_CHANGED",
              "CAPACITY_CHANGE",
              "WAITING",
              "ALLOCATED",
              "FREED",
              "REPLICA_VALID",
              "REQUEST_FINISHED",
            ].map((e) => (
              <option key={e}>{e}</option>
            ))}
          </select>
          <input
            aria-label="Trace activity ID"
            placeholder="Activity ID…"
            value={selected}
            onChange={(e) => onSelect(e.target.value)}
          />
          <button
            onClick={() => {
              setEvent("");
              onSelect("");
              setOffset(0);
            }}
          >
            Reset filters
          </button>
        </div>
        <ErrorBox error={trace.error} />
        {!detail.artifacts.includes("trace.jsonl") ? (
          <Empty title="Trace artifact unavailable" />
        ) : trace.isPending ? (
          <Loading />
        ) : (
          <>
            <TableWrap>
              <table>
                <thead>
                  <tr>
                    <th>SEQ</th>
                    <th>SIMULATION TIME</th>
                    <th>EVENT</th>
                    <th>ACTIVITY / REQUEST</th>
                    <th>REASON</th>
                  </tr>
                </thead>
                <tbody>
                  {trace.data?.rows.map((row) => (
                    <tr
                      key={row.seq}
                      className="clickable"
                      onClick={() => setFocus(row)}
                    >
                      <td className="mono muted">{row.seq}</td>
                      <td className="mono">{duration(row.sim_time)}</td>
                      <td>
                        <Badge
                          tone={
                            row.event_type === "WAITING"
                              ? "warning"
                              : row.event_type === "ACTIVITY_FINISHED"
                                ? "success"
                                : "neutral"
                          }
                        >
                          {row.event_type}
                        </Badge>
                      </td>
                      <td className="mono">
                        {row.activity_id ?? "—"}
                        <small>{row.request_id}</small>
                      </td>
                      <td className="truncate">
                        {row.reason ? JSON.stringify(row.reason) : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableWrap>
            <div className="pagination">
              <button
                disabled={offset === 0}
                onClick={() => setOffset((o) => Math.max(0, o - 100))}
              >
                Previous
              </button>
              <span>
                {offset + 1}–{Math.min(offset + 100, trace.data?.total ?? 0)} of{" "}
                {trace.data?.total ?? 0}
              </span>
              <button
                disabled={offset + 100 >= (trace.data?.total ?? 0)}
                onClick={() => setOffset((o) => o + 100)}
              >
                Next
              </button>
            </div>
          </>
        )}
        {focus !== null && <JsonView value={focus} />}
      </Card>
      {detail.failure && (
        <Card
          title="Failure snapshot"
          subtitle="Allocations, active readers, unavailable capacity, and blocked activities."
        >
          <JsonView value={detail.failure} />
        </Card>
      )}
      <Artifacts id={id} names={detail.artifacts} />
    </>
  );
}

/** Strips for everything in use; the detailed curve once one is chosen. */
function ResourceView({
  resource,
  hardware,
  ...rest
}: {
  series: Series;
  kind: "memory" | "service";
  resource: string;
  hardware?: Specs["hardware"];
}) {
  return resource ? (
    <ResourceChart {...rest} resource={resource} />
  ) : (
    <ResourceStrips {...rest} hardware={hardware} />
  );
}
