import { Link } from "react-router-dom";
import { TriangleAlert } from "lucide-react";
import {
  deviation,
  deviationRange,
  figuresOf,
  partFigures,
  signedPercent,
  type Basis,
  type Check,
  type Device,
  type DeviceFigure,
  type DeviceFile,
  type Hardware,
  type Source,
} from "./hardware";
import { quantity } from "./study";
import { Badge, TableWrap, TermTip } from "./ui";

/** More rows than this would push the rest of the answer out of sight. */
const few = 5;

const bases: Record<Basis, { label: string; definition: string }> = {
  benchmark: {
    label: "from a public benchmark",
    definition: "Measured by others on this kind of device and published.",
  },
  specification: {
    label: "from the specification",
    definition: "Stated by the maker of the device.",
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
  basis: Basis;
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
export function SourceLink({ source }: { source: Source }) {
  return (
    <>
      <a href={source.url} target="_blank" rel="noopener noreferrer">
        {source.title}
      </a>
      {source.note && <small>{source.note}</small>}
    </>
  );
}
/** "Memory bandwidth, compute" */
const listed = (labels: string[]) =>
  labels.map((l, i) => (i ? l.toLowerCase() : l)).join(", ");
/** Each source once, with the figures of the row that rest on it. */
function Sources({
  figures,
  sources,
}: {
  figures: { label?: string; of: { sources?: string[] } }[];
  sources: DeviceFile["sources"];
}) {
  const used = [...new Set(figures.flatMap((f) => f.of.sources ?? []))];
  if (!used.length) return <>None</>;
  return (
    <ul className="sources">
      {used.map((id) => {
        const labels = figures
          .filter((f) => f.of.sources?.includes(id) && f.label)
          .map((f) => f.label!);
        return (
          <li key={id}>
            {labels.length > 0 && <small>{listed(labels)}:</small>}
            {sources[id] ? (
              <SourceLink source={sources[id]} />
            ) : (
              `Unknown source ${id}`
            )}
          </li>
        );
      })}
    </ul>
  );
}
function Value({ of }: { of?: DeviceFigure | null }) {
  if (!of) return <>N/A</>;
  return (
    <>
      <strong>{quantity(of.value, of.unit)}</strong>
      {of.nominal != null && (
        <small>maker states {quantity(of.nominal, of.unit)}</small>
      )}
      <BasisMark basis={of.basis} note={of.note} />
    </>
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
            <th scope="col">Sources</th>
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
                    <Value of={p[f.key]} />
                  </td>
                ))}
                <td data-label="Sources">
                  <Sources
                    figures={partFigures.flatMap((f) => {
                      const of = p[f.key];
                      return of ? [{ label: f.label, of }] : [];
                    })}
                    sources={file.sources}
                  />
                </td>
              </tr>
            )),
            ...d.other.map((o) => (
              <tr key={d.key + o.label} className="part">
                <th scope="row">
                  <small>{o.label}</small>
                </th>
                <td colSpan={partFigures.length} data-label={o.label}>
                  <Value of={o} />
                </td>
                <td data-label="Sources">
                  <Sources figures={[{ of: o }]} sources={file.sources} />
                </td>
              </tr>
            )),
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
}: {
  main: Device[];
  others: Device[];
  file: DeviceFile;
}) {
  const [first, rest] = main.length ? [main, others] : [others, []];
  if (!first.length) return null;
  const figures = [...first, ...rest].flatMap(figuresOf);
  const assumed = figures.filter((f) => f.basis === "assumed").length;
  return (
    <details className="more" open={first.length <= few}>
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
        see how it was worked out.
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
    </details>
  );
}

function CheckTable({ checks, file }: { checks: Check[]; file: DeviceFile }) {
  return (
    <TableWrap>
      <table className="glance">
        <thead>
          <tr>
            <th scope="col">What was measured</th>
            <th scope="col">Published</th>
            <th scope="col">Simulated</th>
            <th scope="col">
              Simulation is off by
              <small>+ is above the measurement</small>
            </th>
            <th scope="col">Source</th>
          </tr>
        </thead>
        <tbody>
          {checks.map((c, i) => (
            <tr key={i}>
              <th scope="row">
                {c.setup}
                <small>
                  {c.metric}, {c.model}
                </small>
                {c.note && <small>{c.note}</small>}
              </th>
              <td data-label="Published">{quantity(c.measured, c.unit)}</td>
              <td data-label="Simulated">
                {c.run_id ? (
                  <Link to={"/runs/" + c.run_id}>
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
              <td data-label="Simulation is off by">
                <strong>{signedPercent(deviation(c))}</strong>
              </td>
              <td data-label="Source">
                <Sources figures={[{ of: c }]} sources={file.sources} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableWrap>
  );
}

/**
 * Only measurements that the device figures were not fitted to say how far to trust the
 * simulation, so they make the headline and the others stay apart.
 */
export function Checks({ file }: { file: DeviceFile }) {
  const held = file.checks.filter((c) => !c.used_for_calibration);
  const fitted = file.checks.filter((c) => c.used_for_calibration);
  if (!file.checks.length) return null;
  return (
    <details className="more" open={held.length > 0 && held.length <= few}>
      <summary>
        <h3>How close is the simulation to published measurements?</h3>
      </summary>
      <p>
        {held.length ? (
          <>
            On{" "}
            <strong>
              {held.length} published{" "}
              {held.length === 1 ? "measurement" : "measurements"} not used for
              calibration, the simulation is {deviationRange(held)}
            </strong>
            .
          </>
        ) : (
          <>
            <TriangleAlert size={14} aria-hidden /> <strong>Not known.</strong>{" "}
            Every published measurement listed here was used to set the device
            figures, so none is left to check them.
          </>
        )}
      </p>
      {held.length > 0 && <CheckTable checks={held} file={file} />}
      {fitted.length > 0 && (
        <details>
          <summary>
            {fitted.length} more used for calibration: these agree because the
            device figures were worked out from them, so they prove nothing (
            {deviationRange(fitted)})
          </summary>
          <CheckTable checks={fitted} file={file} />
        </details>
      )}
    </details>
  );
}
