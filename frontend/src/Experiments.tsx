import { useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import {
  Plus,
  RefreshCw,
  Search,
  ArrowRight,
  ChevronRight,
  GitCompareArrows,
  Clock3,
  X,
  Activity,
  Network,
  Layers3,
} from "lucide-react";
import { api } from "./api";
import type { Catalog, Job, Run } from "./types";
import {
  Card,
  Empty,
  ErrorBox,
  Loading,
  OpenRun,
  PageTitle,
  Status,
  TermTip,
  TableWrap,
} from "./ui";
import { quantity } from "./study";
import { placeText, shortLoad } from "./runs";

type Group = { key: string; title: string; study?: string; runs: Run[] };
/** Runs of one study belong together; runs started here stay in view on their own. */
export function groupRuns(runs: Run[]): Group[] {
  const groups = new Map<string, Group>();
  for (const run of runs) {
    const parts = run.directory.split("/");
    const key = run.study
      ? "studies/" + run.study.id
      : parts.length === 1
        ? ""
        : parts.slice(0, parts[0] === "studies" ? 2 : 1).join("/");
    const group = groups.get(key) ?? {
      key,
      title: run.study?.title ?? (key || "Single experiments"),
      study: run.study?.id,
      runs: [],
    };
    if (run.study)
      Object.assign(group, { title: run.study.title, study: run.study.id });
    group.runs.push(run);
    groups.set(key, group);
  }
  for (const group of groups.values())
    if (group.study)
      group.runs.sort((a, b) =>
        a.directory.localeCompare(b.directory, "en", { numeric: true }),
      );
  return [...groups.values()].sort(
    (a, b) =>
      Number(!!a.key) - Number(!!b.key) ||
      a.key.localeCompare(b.key, "en", { numeric: true }),
  );
}
const plural = (n: number, word: string) =>
  `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

export function Experiments() {
  const client = useQueryClient(),
    navigate = useNavigate();
  const [search, setSearch] = useState(""),
    [status, setStatus] = useState("all"),
    [selected, setSelected] = useState<string[]>([]),
    [error, setError] = useState<unknown>(null);
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: () => api<Job[]>("/jobs"),
    refetchInterval: 1000,
  });
  // Runs can also be made outside this page, but reading them all is slow: look often only
  // while a job is running or has just finished without its run being listed.
  const awaited = (listed: Run[] = []) =>
    (jobs.data ?? []).some(
      (j) =>
        ["queued", "running"].includes(j.state) ||
        (j.state === "finished" &&
          Date.now() - Date.parse(j.finished_at ?? "") < 60_000 &&
          !listed.some((r) => r.directory === j.run_directory)),
    );
  const runs = useQuery({
    queryKey: ["runs"],
    queryFn: () => api<Run[]>("/runs"),
    refetchInterval: (query) => (awaited(query.state.data) ? 2000 : 15_000),
  });
  const catalog = useQuery({
    queryKey: ["catalog"],
    queryFn: () => api<Catalog>("/catalog"),
  });
  const active = (jobs.data ?? []).filter((j) =>
    ["queued", "running"].includes(j.state),
  );
  const filtered = search !== "" || status !== "all";
  const groups = useMemo(
    () =>
      groupRuns(
        (runs.data ?? []).filter(
          (r) =>
            (status === "all" || r.status === status) &&
            `${r.label} ${r.workload} ${r.id} ${r.study ? `${r.study.title} ${r.study.series} ${placeText(r.study)}` : ""}`
              .toLowerCase()
              .includes(search.toLowerCase()),
        ),
      ),
    [runs.data, status, search],
  );
  const assumed = (runs.data ?? []).filter((r) => r.synthetic_hardware).length;
  function select(id: string, on: boolean) {
    setSelected(on ? [...selected, id] : selected.filter((s) => s !== id));
  }
  async function cancel(id: string) {
    try {
      await api("/jobs/" + id + "/cancel", {});
      await client.invalidateQueries({ queryKey: ["jobs"] });
    } catch (e) {
      setError(e);
    }
  }
  return (
    <>
      <PageTitle
        eyebrow="Runs"
        title="Simulation runs"
        description="Every stored run with its outcome. Answers to the research questions, drawn from many runs, are under Results."
        actions={
          <Link className="button primary" to="/new">
            <Plus size={16} /> New experiment
          </Link>
        }
      />
      <ErrorBox error={error ?? runs.error ?? jobs.error} />
      {active.length > 0 && (
        <Card
          title="In flight"
          subtitle="Task status is live. Simulation charts become available after the run finishes."
        >
          <div className="jobs">
            {active.map((j) => (
              <div className="job" key={j.id}>
                <Clock3 size={18} />
                <div>
                  <strong>{j.label}</strong>
                  <small>
                    {j.id.slice(0, 10)} ·{" "}
                    {new Date(j.created_at).toLocaleTimeString()}
                  </small>
                </div>
                <Status value={j.state} />
                <button
                  className="icon-button"
                  title="Cancel job"
                  aria-label={"Cancel " + j.label}
                  onClick={() => cancel(j.id)}
                >
                  <X size={16} />
                </button>
              </div>
            ))}
          </div>
        </Card>
      )}
      <Card
        title="All runs"
        subtitle="Select two to four runs to compare them. Times are only comparable between runs with the same load; a run or a comparison also shows its prompt length and model size."
        actions={
          <button
            className="icon-button"
            aria-label="Refresh experiments"
            onClick={() => {
              client.invalidateQueries({ queryKey: ["runs"] });
              client.invalidateQueries({ queryKey: ["jobs"] });
            }}
          >
            <RefreshCw size={16} />
          </button>
        }
      >
        <div className="toolbar">
          <div className="search">
            <Search size={16} />
            <input
              aria-label="Search experiments"
              placeholder="Search by name, study or setting…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <select
            aria-label="Filter experiment status"
            value={status}
            onChange={(e) => setStatus(e.target.value)}
          >
            <option value="all">All outcomes</option>
            {[
              "SUCCESS",
              "NO_PROGRESS",
              "TRUNCATED",
              "INVALID",
              "INCOMPLETE",
            ].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
          <button
            disabled={selected.length < 2}
            onClick={() => navigate("/compare?runs=" + selected.join(","))}
          >
            <GitCompareArrows size={15} /> Compare{" "}
            {selected.length ? `(${selected.length}/4)` : ""}
          </button>
        </div>
        {assumed > 0 && (
          <p className="hint">
            {assumed === runs.data?.length
              ? "All runs use"
              : `${plural(assumed, "run")} of ${runs.data?.length} use`}{" "}
            <TermTip term="synthetic">synthetic hardware</TermTip>: assumed
            speeds, not measured devices.
          </p>
        )}
        {runs.isPending ? (
          <Loading what="the stored runs" />
        ) : groups.length ? (
          groups.map((g) => (
            <RunGroup
              key={g.key}
              group={g}
              mixed={assumed > 0 && assumed < runs.data!.length}
              expanded={filtered || groups.length === 1 || !g.key}
              selected={selected}
              onSelect={select}
            />
          ))
        ) : (
          <Empty title={filtered ? "No matching runs" : "No runs yet"}>
            {filtered
              ? "Change the search or the outcome filter."
              : "Choose a scenario below. The run appears here when it has finished."}
          </Empty>
        )}
      </Card>
      <div className="section-heading">
        <div>
          <h2>Start from a built-in scenario</h2>
        </div>
      </div>
      <div className="template-grid">
        {catalog.data?.templates.map((t, i) => (
          <Link
            to={"/new?template=" + t.id}
            className="template-card"
            key={t.id}
          >
            <div className={"template-icon tint" + i}>
              {i % 3 === 0 ? (
                <Network size={21} />
              ) : i % 3 === 1 ? (
                <Layers3 size={21} />
              ) : (
                <Activity size={21} />
              )}
            </div>
            <h3>{t.title}</h3>
            <p>{t.description}</p>
            <span>
              Configure scenario <ArrowRight size={14} />
            </span>
          </Link>
        ))}
      </div>
      {(jobs.data ?? []).some((j) =>
        ["failed", "cancelled", "interrupted"].includes(j.state),
      ) && (
        <Card
          title="Stopped jobs"
          subtitle="Cancelled, interrupted, and worker failures remain inspectable."
        >
          {(jobs.data ?? [])
            .filter((j) =>
              ["failed", "cancelled", "interrupted"].includes(j.state),
            )
            .slice(0, 10)
            .map((j) => (
              <details className="stopped-job" key={j.id}>
                <summary>
                  <span>{j.label}</span>
                  <Status value={j.state} />
                </summary>
                <pre>
                  {j.error ?? "This job has no completed simulation result."}
                </pre>
                <button
                  onClick={async () => {
                    try {
                      const draft = await api("/jobs/" + j.id + "/draft");
                      sessionStorage.setItem(
                        "copy-draft",
                        JSON.stringify(draft),
                      );
                      navigate("/new?copy=1");
                    } catch (e) {
                      setError(e);
                    }
                  }}
                >
                  Copy configuration
                </button>
              </details>
            ))}
        </Card>
      )}
    </>
  );
}

const pageSize = 100;
function RunGroup({
  group,
  mixed,
  expanded,
  selected,
  onSelect,
}: {
  group: Group;
  mixed: boolean;
  expanded: boolean;
  selected: string[];
  onSelect: (id: string, on: boolean) => void;
}) {
  const [toggled, setToggled] = useState<boolean | null>(null);
  const [limit, setLimit] = useState(pageSize);
  const open = toggled ?? expanded;
  const loads = new Set(group.runs.map((r) => shortLoad(r)));
  const unfinished = group.runs.filter((r) => r.status !== "SUCCESS").length;
  const tokens = group.runs.some((r) => r.tokens);
  return (
    <div className="run-group">
      <button
        className="run-group-head"
        aria-expanded={open}
        onClick={() => setToggled(!open)}
      >
        <ChevronRight size={16} className={open ? "open" : ""} />
        <strong>{group.title}</strong>
        <span>
          {plural(group.runs.length, "run")}
          {unfinished > 0 && `, ${unfinished} did not finish`}
        </span>
      </button>
      {open && (
        <>
          {(group.study || loads.size > 1) && (
            <p className="hint">
              {group.study && (
                <>
                  <Link to={"/#study-" + group.study}>
                    See what this study found
                  </Link>
                  .{" "}
                </>
              )}
              {loads.size > 1 &&
                "These runs carry different loads, so do not compare their times directly."}
            </p>
          )}
          <TableWrap>
            <table className="runs-table">
              <thead>
                <tr>
                  <th aria-label="Select" />
                  <th>Run</th>
                  <th>Outcome</th>
                  <th>Load</th>
                  {tokens && (
                    <>
                      <th>
                        <TermTip term="ttft" />
                      </th>
                      <th>
                        <TermTip term="tpot" />
                      </th>
                    </>
                  )}
                  <th>
                    <TermTip term="makespan" />
                  </th>
                  <th aria-label="Open" />
                </tr>
              </thead>
              <tbody>
                {group.runs.slice(0, limit).map((r) => (
                  <RunRow
                    key={r.id}
                    run={r}
                    mixed={mixed}
                    tokens={tokens}
                    checked={selected.includes(r.id)}
                    full={selected.length === 4}
                    onSelect={onSelect}
                  />
                ))}
              </tbody>
            </table>
          </TableWrap>
          {group.runs.length > limit && (
            <p className="hint">
              Showing {limit} of {group.runs.length}.{" "}
              <button onClick={() => setLimit(group.runs.length)}>
                Show all
              </button>
            </p>
          )}
        </>
      )}
    </div>
  );
}

function RunRow({
  run: r,
  mixed,
  tokens,
  checked,
  full,
  onSelect,
}: {
  run: Run;
  mixed: boolean;
  tokens: boolean;
  checked: boolean;
  full: boolean;
  onSelect: (id: string, on: boolean) => void;
}) {
  const named = r.study && r.label === r.directory;
  const time = (key: "ttft_s" | "tpot_s") => {
    const found = r.tokens?.[key];
    return (
      <td className="mono">
        {r.tokens ? quantity(found?.p50, "s") : "—"}
        {(found?.n ?? 0) > 1 && (
          <small>
            median of {found!.n}, slowest {quantity(found!.max, "s")}
          </small>
        )}
      </td>
    );
  };
  return (
    <tr>
      <td>
        <input
          type="checkbox"
          aria-label={"Compare " + r.label}
          checked={checked}
          disabled={!checked && full}
          onChange={(e) => onSelect(r.id, e.target.checked)}
        />
      </td>
      <td>
        <Link className="run-name" to={"/runs/" + r.id}>
          {named ? r.study!.series : r.label}
        </Link>
        <small>
          {named ? placeText(r.study!) : r.workload.replaceAll("_", " ")}
          {mixed && r.synthetic_hardware && " · synthetic hardware"}
        </small>
      </td>
      <td>
        <Status value={r.status} />
      </td>
      <td>{shortLoad(r)}</td>
      {tokens && (
        <>
          {time("ttft_s")}
          {time("tpot_s")}
        </>
      )}
      <td className="mono">{quantity(r.makespan_s, "s")}</td>
      <td>
        <OpenRun id={r.id} />
      </td>
    </tr>
  );
}
