import { useState } from "react";
import { ChevronDown, ChevronRight, TriangleAlert } from "lucide-react";
import { BasisMark, Refs, SourceList } from "./Devices";
import {
  linkRange,
  linkValue,
  originsOf,
  type LinkFigure,
  type LinkFile,
  type LinkInfo,
  type LinkOrigin,
} from "./connections";
import { quantity } from "./study";
import { TableWrap, TermTip } from "./ui";

const words = {
  duplex: { full: "yes", shared: "no, they share the rate" },
  medium: {
    port: "own port for each computer",
    cable: "own cable for each pair",
    air: "all together, by air",
  },
  copies: {
    direct: "straight to where it is used",
    staged: "through main memory",
  },
};
const parameters = {
  wire: {
    label: "Delay, one way",
    definition:
      "Until a small message has arrived at the other computer, without what the program that runs the model adds.",
  },
  software: {
    label: "Added by the program, each transfer",
    definition:
      "Copying the data, waiting for the graphics unit and packing it. It depends on the program and on the link.",
  },
  rate: {
    label: "Data rate",
    definition:
      "What programs really reach, for one computer in each direction; one number if sending and receiving are equally fast. It is less than the number in the name of the link.",
  },
  duplex: {
    label: "Both directions at once?",
    definition:
      "Whether a computer can send at full rate while it receives, or the two share one rate.",
  },
};
/** Nearly the same for every link, so only where a link is opened. */
const others = {
  medium: {
    label: "Who shares it",
    definition: "Which transfers slow each other down.",
  },
  copies: {
    label: "Data goes",
    definition:
      "Through main memory means one copy more on each computer. Straight means direct memory access: one computer writes straight into the other's memory.",
  },
  computers: {
    label: "Most computers",
    definition:
      "As many as the ports allow if no computer passes on data for others.",
  },
};
const Head = ({ of }: { of: { label: string; definition: string } }) => (
  <th scope="col">
    <TermTip term={{ term: of.label, definition: of.definition }} />
  </th>
);
/** "A program like MLX (does not exist …)": the remark stands once, under the table. */
const program = (name: string) => {
  const [, short, remark] = name.match(/^(.*?) \((.*)\)$/) ?? [, name];
  return { short: short!.replace(/^A /, "a "), remark };
};
const machines = (name: string) =>
  name === "other" ? "other computers" : name;
/** Without a delay and a data rate there is nothing to compute with. */
const usable = ({ values: v }: LinkInfo) =>
  v.rate_send_Bps.value !== null &&
  (v.wire_delay_s.value !== null ||
    v.software_delay_s.some((s) => s.value !== null));
/** Assumed values stand out in the table itself; the other origins are in the details. */
function Marked({ of, children }: { of: LinkOrigin; children: string }) {
  // A number stays beside its unit.
  children = children.replace(/^([\d.,]+) /, "$1\u00a0");
  if (of.basis !== "assumed") return children;
  const [first, ...rest] = children.split(" ");
  return (
    <span className="assumed-value" title="assumed">
      {/* The mark stays on the line of the first word. */}
      <span className="together">
        <TriangleAlert size={12} aria-label="assumed" /> {first}
      </span>
      {rest.length > 0 && " " + rest.join(" ")}
    </span>
  );
}
/** A delay measured only together with the program is known, but not on its own. */
const wireDelay = ({ values: v }: LinkInfo) =>
  v.wire_delay_s.value === null &&
  v.software_delay_s.some((s) => s.includes_wire && s.value !== null)
    ? "only known with the program"
    : null;
const varies = ({ values: { delay_spread } }: LinkInfo) => {
  const law = delay_spread.value;
  if (!law) return null;
  const unit = String(law.unit ?? "s");
  const above = [
    ["half", law.median],
    ["1 in 20", law.p95],
    ["1 in 100", law.p99],
  ].flatMap(([share, limit]) =>
    typeof limit === "number" ? `${share} above ${quantity(limit, unit)}` : [],
  );
  return above.length
    ? `varies: ${above.join(", ")}`
    : "varies from message to message";
};

function Details({ link, file }: { link: LinkInfo; file: LinkFile }) {
  const v = link.values;
  const figure = (f: LinkFigure) =>
    linkValue(f.value, f.unit) +
    (linkRange(f) ? ` (sources give ${linkRange(f)})` : "");
  const rows: [string, string, LinkOrigin, string?][] = [
    [
      "Delay, one way",
      wireDelay(link) ?? figure(v.wire_delay_s),
      v.wire_delay_s,
    ],
    ...v.software_delay_s.map((s): [string, string, LinkOrigin] => [
      `With ${program(s.program).short}${s.machines ? ` on ${machines(s.machines)}` : ""}`,
      figure(s) +
        (s.includes_wire
          ? ", measured with the link: its delay is already in it"
          : ", on top of the delay of the link"),
      s,
    ]),
    ["Send rate", figure(v.rate_send_Bps), v.rate_send_Bps],
    ["Receive rate", figure(v.rate_receive_Bps), v.rate_receive_Bps],
    [
      "Both directions at once",
      v.duplex.value ? words.duplex[v.duplex.value] : "not found",
      v.duplex,
    ],
    [
      "Who shares it",
      v.medium.value ? words.medium[v.medium.value] : "not found",
      v.medium,
      others.medium.definition,
    ],
    [
      "Data goes",
      v.copies.value ? words.copies[v.copies.value] : "not found",
      v.copies,
      others.copies.definition,
    ],
    [
      "Change of the delay",
      varies(link) ??
        (v.delay_spread.basis ? "none, always the same" : "not found"),
      v.delay_spread,
    ],
    [
      "Most computers",
      v.most_computers.value?.toString() ?? "no fixed number",
      v.most_computers,
      others.computers.definition,
    ],
  ];
  return (
    <ul className="link-details">
      {rows.map(([label, value, origin, definition]) => (
        <li key={label}>
          <strong>
            {definition ? (
              <TermTip term={{ term: label, definition }} />
            ) : (
              label
            )}
            :
          </strong>{" "}
          {value}. {origin.basis && <BasisMark basis={origin.basis} />}{" "}
          <Refs ids={origin.sources} file={file} />
          {origin.date && ` ${origin.date}.`}
          {origin.note && ` ${origin.note}`}
        </li>
      ))}
    </ul>
  );
}

function Row({ link, file }: { link: LinkInfo; file: LinkFile }) {
  const [open, setOpen] = useState(false);
  const v = link.values;
  const choice = (label: string, of: LinkOrigin, shown?: string) => (
    <td data-label={label}>
      <Marked of={of}>{shown ?? "not found"}</Marked>
    </td>
  );
  return (
    <>
      <tr>
        <th scope="row">
          <button
            className="link-name"
            aria-expanded={open}
            onClick={() => setOpen(!open)}
          >
            {open ? (
              <ChevronDown size={14} aria-hidden />
            ) : (
              <ChevronRight size={14} aria-hidden />
            )}
            {link.name}
          </button>
          {link.note && <small>{link.note}</small>}
        </th>
        <td data-label={parameters.wire.label}>
          <Marked of={v.wire_delay_s}>
            {wireDelay(link) ??
              linkValue(v.wire_delay_s.value, v.wire_delay_s.unit)}
          </Marked>
          {varies(link) && <small>{varies(link)}</small>}
        </td>
        <td data-label={parameters.software.label} className="programs">
          {v.software_delay_s.length === 0 && "not found"}
          {v.software_delay_s.map((s) => (
            <div key={s.program + s.machines}>
              <Marked of={s}>{linkValue(s.value, s.unit)}</Marked>
              <small>
                {" "}
                {program(s.program).short}
                {program(s.program).remark && "*"}
                {s.machines && `, ${machines(s.machines)}`}
                {s.includes_wire && ", link included"}
              </small>
            </div>
          ))}
        </td>
        <td data-label={parameters.rate.label}>
          <Marked of={v.rate_send_Bps}>
            {linkValue(v.rate_send_Bps.value, v.rate_send_Bps.unit)}
          </Marked>
          {v.rate_receive_Bps.value !== v.rate_send_Bps.value && (
            <>
              <small>to send</small>
              <Marked of={v.rate_receive_Bps}>
                {linkValue(v.rate_receive_Bps.value, v.rate_receive_Bps.unit)}
              </Marked>
              <small>to receive</small>
            </>
          )}
        </td>
        {choice(
          parameters.duplex.label,
          v.duplex,
          v.duplex.value ? words.duplex[v.duplex.value] : undefined,
        )}
      </tr>
      {open && (
        <tr className="link-origin">
          <td colSpan={5}>
            <Details link={link} file={file} />
          </td>
        </tr>
      )}
    </>
  );
}

/** The links between the computers, all described by the same parameters. */
export function Links({ links, file }: { links: LinkInfo[]; file: LinkFile }) {
  if (!links.length) return null;
  const given = links
    .flatMap(originsOf)
    .filter((o) => (o as { value?: unknown }).value != null);
  const assumed = given.filter((o) => o.basis === "assumed").length;
  const studied = links.filter(usable);
  const unused = links.filter((l) => !usable(l));
  const remarks = new Map(
    links
      .flatMap((l) => l.values.software_delay_s)
      .map((s) => program(s.program))
      .flatMap((p) => (p.remark ? [[p.short, p.remark] as const] : [])),
  );
  return (
    <details className="more">
      <summary>
        <h3>
          Which links are these? ({links.length}{" "}
          {links.length === 1 ? "link" : "links"} between the computers)
        </h3>
      </summary>
      <p className="hint">
        Every kind of link is described by the same values. Of {given.length}{" "}
        values, {given.length - assumed} come from public sources or are worked
        out from them
        {file.accessed && ` (read on ${file.accessed})`} and {assumed}{" "}
        {assumed === 1 ? "is" : "are"} assumed, marked with a triangle. Nothing
        was measured for this study. Open a link to see who shares it, how many
        computers it can join and where each value comes from.
      </p>
      <TableWrap>
        <table className="glance links">
          <thead>
            <tr>
              <th scope="col">Link</th>
              {Object.values(parameters).map((p) => (
                <Head of={p} key={p.label} />
              ))}
            </tr>
          </thead>
          <tbody>
            {studied.map((l) => (
              <Row link={l} file={file} key={l.key} />
            ))}
          </tbody>
          {unused.length > 0 && (
            <tbody>
              <tr className="link-group">
                <th scope="colgroup" colSpan={5}>
                  Looked at, not studied
                  <small>
                    No delay or no data rate was found that could be used.
                  </small>
                </th>
              </tr>
              {unused.map((l) => (
                <Row link={l} file={file} key={l.key} />
              ))}
            </tbody>
          )}
        </table>
      </TableWrap>
      {[...remarks].map(([name, remark]) => (
        <p className="hint" key={name}>
          * {name[0].toUpperCase() + name.slice(1)}: {remark}.
        </p>
      ))}
      <SourceList
        ids={links.flatMap(originsOf).flatMap((o) => o.sources ?? [])}
        file={file}
      />
    </details>
  );
}
