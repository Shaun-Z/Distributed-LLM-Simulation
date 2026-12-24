import { Link } from "react-router-dom";
import { TriangleAlert } from "lucide-react";
import {
  checkGroups,
  close,
  figuresOf,
  optimism,
  optimismRange,
  optimismText,
  partFigures,
  type Basis,
  type CheckGroup,
  type Device,
  type DeviceFigure,
  type DeviceFile,
  type Hardware,
  type Source,
} from "./hardware";
import type { LinkBasis } from "./connections";
import { memory } from "./format";
import { lower, quantity } from "./study";
import { Badge, TableWrap, TermTip } from "./ui";

const bases: Record<Basis | LinkBasis, { label: string; definition: string }> =
  {
    benchmark: {
      label: "from a public benchmark",
      definition:
        "A measurement that others published, or a value worked out from one. The note says which.",
    },
    specification: {
      label: "from the specification",
      definition: "Stated by the maker of the device.",
    },
    measured: {
      label: "measured by others",
      definition: "A published measurement of this link.",
    },
    derived: {
      label: "worked out from measurements",
      definition: "Calculated from published measurements. The note says how.",
    },
    assumed: {
      label: "assumed",
      definition:
        "Chosen for this study, or scaled from another device; not published for this one.",
    },
  };
export function BasisMark({
  basis,
  note,
}: {
  basis: Basis | LinkBasis;
  note?: string | null;
}) {
  const { label, definition } = bases[basis];
  return (
    <small className={"basis " + basis}>
      {basis === "assumed" && <TriangleAlert size={12} aria-hidden />}
      <TermTip
        term={{
          term: label,
          definition: [definition, note].filter(Boolean).join(" "),
        }}
      />
    </small>
  );
}
export function HardwareMark({ kind }: { kind: Hardware }) {
  return (
    <Badge tone={kind === "synthetic" ? "warning" : "neutral"}>
      <TermTip term={kind === "synthetic" ? "synthetic" : "publicHardware"} />
    </Badge>
  );
}
const metrics: Record<string, string> = {
  "Decode speed":
    "Tokens per second once an answer has started. More is better.",
  "Prompt speed":
    "Tokens of the prompt read per second, before the answer starts. More is better.",
  "Time per step":
    "Time to write one more token of every answer that is worked on at once. Less is better.",
  "Extra time per step":
    "How much longer each token takes when the delay between the computers grows. Less is better.",
};
/** Any file that lists its sources by key. */
type Sources = { sources: Record<string, Source> };
const numberOf = (id: string, file: Sources) =>
  Object.keys(file.sources).indexOf(id) + 1;
/** "[1] [4]" beside a value: each leads to the page the value comes from. */
export function Refs({ ids, file }: { ids?: string[]; file: Sources }) {
  const sorted = [...new Set(ids)].sort(
    (a, b) => numberOf(a, file) - numberOf(b, file),
  );
  return sorted.map((id) => {
    const source = file.sources[id];
    return source ? (
      <a
        key={id}
        className="ref"
        href={source.url}
        title={source.title}
        aria-label={`Source ${numberOf(id, file)}: ${source.title}`}
        target="_blank"
        rel="noopener noreferrer"
      >
        [{numberOf(id, file)}]
      </a>
    ) : (
      <span key={id}>Unknown source {id}</span>
    );
  });
}
/** What the numbers beside the values stand for, with how far to trust each. */
export function SourceList({ ids, file }: { ids: string[]; file: Sources }) {
  const used = Object.keys(file.sources).filter((id) => ids.includes(id));
  if (!used.length) return null;
  return (
    <details>
      <summary>
        Sources ({used.length}), and what kind of page each one is
      </summary>
      <ul className="sources">
        {used.map((id) => (
          <li key={id}>
            [{numberOf(id, file)}]{" "}
            <a
              href={file.sources[id].url}
              target="_blank"
              rel="noopener noreferrer"
            >
              {file.sources[id].title}
            </a>
            {file.sources[id].note && `: ${file.sources[id].note}`}
          </li>
        ))}
      </ul>
    </details>
  );
}
function Value({ of, file }: { of?: DeviceFigure | null; file: DeviceFile }) {
  if (!of) return <>N/A</>;
  const text = (value: number) =>
    of.unit === "GiB" ? memory(value * 1024 ** 3) : quantity(value, of.unit);
  return (
    <>
      <strong>{text(of.value)}</strong>
      {of.nominal != null && <small>maker states {text(of.nominal)}</small>}
      <small className="origin">
        <BasisMark basis={of.basis} note={of.note} />{" "}
        <Refs ids={of.sources} file={file} />
      </small>
    </>
  );
}

/** The figures of the devices of a run that are not speeds, such as power and price. */
export function DeviceFigures({
  keys,
  file,
}: {
  keys: string[];
  file: DeviceFile;
}) {
  const devices = file.devices.filter(
    (d) => keys.includes(d.key) && d.other.length > 0,
  );
  if (!devices.length) return null;
  return (
    <ul className="hint device-figures">
      {devices.map((d) => (
        <li key={d.key}>
          {d.name}, each one in this run, as the study counts it:{" "}
          {d.other.map((o, i) => (
            <span key={o.label}>
              {i > 0 && "; "}
              {lower(o.label)}{" "}
              <strong>
                {o.unit === "GiB"
                  ? memory(o.value * 1024 ** 3)
                  : quantity(o.value, o.unit)}
              </strong>{" "}
              <BasisMark basis={o.basis} note={o.note} />
              {(o.sources ?? []).length > 0 && " "}
              <Refs ids={o.sources} file={file} />
            </span>
          ))}
          .
        </li>
      ))}
    </ul>
  );
}

function DeviceTable({
  devices,
  file,
}: {
  devices: Device[];
  file: DeviceFile;
}) {
  return (
    <TableWrap>
      <table className="glance devices">
        <thead>
          <tr>
            <th scope="col">Device</th>
            {partFigures.map((f) => (
              <th scope="col" key={f.key}>
                {f.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {devices.flatMap((d) => [
            ...d.parts.map((p, i) => (
              <tr key={d.key + p.label} className={i ? "part" : ""}>
                <th scope="row">
                  {i === 0 && d.name}
                  {(i > 0 || d.parts.length > 1) && <small>{p.label}</small>}
                </th>
                {partFigures.map((f) => (
                  <td key={f.key} data-label={f.label}>
                    <Value of={p[f.key]} file={file} />
                  </td>
                ))}
              </tr>
            )),
            // Figures of the whole device, in a row of their own: they belong to no one part.
            ...(d.other.length
              ? [
                  <tr key={d.key + " other"} className="part other">
                    <th scope="row">
                      <small>Whole device</small>
                    </th>
                    <td colSpan={partFigures.length}>
                      <ul className="device-other">
                        {d.other.map((o) => (
                          <li key={o.label}>
                            {o.label}: <Value of={o} file={file} />
                          </li>
                        ))}
                      </ul>
                    </td>
                  </tr>,
                ]
              : []),
          ])}
        </tbody>
      </table>
    </TableWrap>
  );
}

/** The real products behind an answer. Those of the main chart come first. */
export function Devices({
  main,
  others,
  file,
  cited = [],
}: {
  main: Device[];
  others: Device[];
  file: DeviceFile;
  /** Sources that the charts cite for other values, such as prices. */
  cited?: string[];
}) {
  const [first, rest] = main.length ? [main, others] : [others, []];
  if (!first.length) return null;
  const figures = [...first, ...rest].flatMap(figuresOf);
  const assumed = figures.filter((f) => f.basis === "assumed").length;
  return (
    <details className="more">
      <summary>
        <h3>
          Which devices are these? ({first.length + rest.length} real{" "}
          {first.length + rest.length === 1 ? "product" : "products"})
        </h3>
      </summary>
      <p className="hint">
        The simulation used {figures.length} values for them:{" "}
        {figures.length - assumed} from public sources
        {file.accessed && ` (read on ${file.accessed})`}, {assumed} assumed.
        Nothing was measured for this study. Point at the origin of a value to
        see how it was worked out; the numbers lead to the sources.
      </p>
      <DeviceTable devices={first} file={file} />
      {rest.length > 0 && (
        <details>
          <summary>
            {rest.length} more {rest.length === 1 ? "device" : "devices"}, used
            in other evidence only
          </summary>
          <DeviceTable devices={rest} file={file} />
        </details>
      )}
      <SourceList
        ids={[...figures.flatMap((f) => f.sources ?? []), ...cited]}
        file={file}
      />
    </details>
  );
}

function CheckTable({
  groups,
  file,
}: {
  groups: CheckGroup[];
  file: DeviceFile;
}) {
  return (
    <TableWrap>
      <table className="glance">
        <thead>
          <tr>
            <th scope="col">What was measured</th>
            <th scope="col">Published</th>
            <th scope="col">Simulated</th>
            <th scope="col">The simulation is</th>
          </tr>
        </thead>
        {groups.map(({ title, group, checks }) => (
          <tbody key={(group ?? "") + title}>
            <tr className="check-group">
              <th scope="rowgroup" colSpan={4}>
                {group && `${group}: `}
                {title}
              </th>
            </tr>
            {checks.map((c, i) => (
              <tr key={i}>
                <th scope="row">
                  {c.setup}
                  <small>{c.model}</small>
                  {c.note && <small>{c.note}</small>}
                </th>
                <td data-label="Published">
                  {quantity(c.measured, c.unit)}{" "}
                  <Refs ids={c.sources} file={file} />
                </td>
                <td data-label="Simulated">
                  {c.run_id ? (
                    <Link to={"/runs/" + c.run_id} state={{ from: "checks" }}>
                      {quantity(c.simulated, c.unit)}
                    </Link>
                  ) : (
                    <>
                      {quantity(c.simulated, c.unit)}
                      <small>
                        {c.command
                          ? "run not stored here"
                          : "calculated, not simulated"}
                      </small>
                    </>
                  )}
                </td>
                <td data-label="The simulation is">
                  <strong>{optimismText(optimism(c))}</strong>
                </td>
              </tr>
            ))}
          </tbody>
        ))}
      </table>
    </TableWrap>
  );
}

/**
 * Only measurements that the device figures were not fitted to say how far to trust the
 * simulation, so they make the headline and the others stay apart. How far off the worst
 * ones are is always in sight: an average would hide them.
 */
export const checksId = (group: string) =>
  "checks-" + group.toLowerCase().replace(/[^a-z0-9]+/g, "-");
/** Whether a group of the published measurements carries this name. */
export const hasChecks = (file: DeviceFile, group: string) =>
  file.checks.some((c) => !c.used_for_calibration && c.group === group);

export function Checks({
  file,
  questions = [],
}: {
  file: DeviceFile;
  /** A group named like a question leads back to it. */
  questions?: { id: string; label: string }[];
}) {
  const held = file.checks.filter((c) => !c.used_for_calibration);
  const fitted = file.checks.filter((c) => c.used_for_calibration);
  if (!file.checks.length) return null;
  const groups = checkGroups(held);
  // Each named group has a count of its own: many good rows would hide the misses of another.
  const sections = [...new Set(groups.map((g) => g.group ?? null))].map(
    (name) => {
      const own = held.filter((c) => (c.group ?? null) === name);
      const count = (is: (ratio: number) => boolean) =>
        own.filter((c) => is(optimism(c))).length;
      const [fast, slow] = [
        count((r) => r > 1 + close),
        count((r) => 1 / r > 1 + close),
      ];
      return {
        name,
        size: own.length,
        verdict: `too fast on ${fast}, too slow on ${slow} and about right on ${own.length - fast - slow}`,
        groups: groups.filter((g) => (g.group ?? null) === name),
      };
    },
  );
  return (
    <section className="more checks" id="checks">
      <h3>How close is the simulation to published measurements?</h3>
      {held.length ? (
        <>
          <p>
            {sections.map(({ name, size, verdict }, i) => (
              <strong key={name}>
                {name && `${name}: of `}
                {!name && "Of "}
                {size}{" "}
                {i === 0
                  ? `published ${size === 1 ? "measurement" : "measurements"} that the device figures were not fitted to`
                  : "more"}
                , the simulation is {verdict}.{" "}
              </strong>
            ))}
            About right means within {100 * close}%. Too fast means that real
            machines were slower than simulated, so take such results as a best
            case.
          </p>
          <details>
            <summary>
              Results by kind of measurement, largest misses first:{" "}
              {optimismRange(held)}
            </summary>
            <TableWrap>
              <table className="glance">
                <thead>
                  <tr>
                    <th scope="col">What was compared</th>
                    <th scope="col">The simulation is</th>
                    <th scope="col">Furthest off</th>
                  </tr>
                </thead>
                {sections.map(({ name, groups: own }) => (
                  <tbody key={name}>
                    {name && (
                      <tr className="check-group kind" id={checksId(name)}>
                        <th scope="rowgroup" colSpan={3}>
                          {name}{" "}
                          {questions
                            .filter((q) => q.label === name)
                            .map((q) => (
                              <Link to={"#" + q.id} key={q.id}>
                                To question {q.id}
                              </Link>
                            ))}
                        </th>
                      </tr>
                    )}
                    {own.map(({ title, checks }) => (
                      <tr key={title}>
                        <th scope="row">
                          {metrics[checks[0].metric] ? (
                            <TermTip
                              term={{
                                term: checks[0].metric,
                                definition: metrics[checks[0].metric],
                              }}
                            />
                          ) : (
                            checks[0].metric
                          )}
                          {title.slice(checks[0].metric.length)}
                          <small>
                            {checks.length}{" "}
                            {checks.length === 1
                              ? "measurement"
                              : "measurements"}
                          </small>
                        </th>
                        <td data-label="The simulation is">
                          <strong>{optimismRange(checks)}</strong>
                        </td>
                        <td data-label="Furthest off">
                          {checks[0].setup}
                          <small>
                            published{" "}
                            {quantity(checks[0].measured, checks[0].unit)},
                            simulated{" "}
                            {quantity(checks[0].simulated, checks[0].unit)}
                          </small>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                ))}
              </table>
            </TableWrap>
          </details>
          <details>
            <summary>
              {held.length === 1
                ? "The measurement"
                : `All ${held.length} measurements`}{" "}
              not used for calibration
            </summary>
            <CheckTable groups={groups} file={file} />
          </details>
        </>
      ) : (
        <p>
          <TriangleAlert size={14} aria-hidden /> <strong>Not known.</strong>{" "}
          Every published measurement listed here was used to set the device
          figures, so none is left to check them.
        </p>
      )}
      {fitted.length > 0 && (
        <details>
          <summary>
            {fitted.length} more used for calibration: the figures of the
            simulation were worked out from them, so their agreement proves
            nothing ({optimismRange(fitted)})
          </summary>
          <CheckTable groups={checkGroups(fitted)} file={file} />
        </details>
      )}
      {file.checks_note && (
        <details>
          <summary>
            Other checks that the texts mention, and what is not in this table
          </summary>
          <p>{file.checks_note}</p>
        </details>
      )}
      <SourceList ids={file.checks.flatMap((c) => c.sources)} file={file} />
    </section>
  );
}
