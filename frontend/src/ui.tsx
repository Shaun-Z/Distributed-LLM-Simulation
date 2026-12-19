import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type SyntheticEvent,
} from "react";
import {
  AlertCircle,
  LoaderCircle,
  ArrowUpRight,
  Check,
  CircleHelp,
  MoveHorizontal,
  X,
} from "lucide-react";
import { Link } from "react-router-dom";
import type { Term, Verdict } from "./study";
import { simulatorTerms } from "./terms";
export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: string;
}) {
  return (
    <span className={"badge " + tone}>
      <i />
      {children}
    </span>
  );
}
export function Status({ value }: { value?: string }) {
  const tone =
    value === "SUCCESS" || value === "finished"
      ? "success"
      : value === "running" || value === "queued"
        ? "active"
        : value === "NO_PROGRESS" ||
            value === "TRUNCATED" ||
            value === "interrupted"
          ? "warning"
          : value === "failed" || value === "INVALID"
            ? "danger"
            : "neutral";
  return <Badge tone={tone}>{value ?? "Unavailable"}</Badge>;
}
/** Opening stored runs for the first time can take seconds; say so before it looks broken. */
export function Loading({ what = "experiment data" }: { what?: string }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 1000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <div className="loading" role="status">
      <LoaderCircle className="spin" size={20} aria-hidden />
      <div>
        Reading {what}…
        {slow && (
          <small>
            Still working. The first visit after the server starts looks through
            all stored runs, and large runs take longer to read. This can take
            several seconds.
          </small>
        )}
      </div>
    </div>
  );
}
export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <div role="alert" className="error-box">
      <AlertCircle size={18} />
      <div>
        <strong>Something needs attention</strong>
        <pre>{error instanceof Error ? error.message : String(error)}</pre>
      </div>
    </div>
  );
}
export function Empty({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">◇</div>
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}
export function Card({
  title,
  subtitle,
  actions,
  children,
  className = "",
  id,
}: {
  id?: string;
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={"card " + className} id={id}>
      {title && (
        <div className="card-head">
          <div>
            <h3>{title}</h3>
            {subtitle && <p>{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}
export function PageTitle({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: string;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <header className="page-title">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      <div className="page-actions">{actions}</div>
    </header>
  );
}
export function Metric({
  label,
  value,
  foot,
  tone,
}: {
  label: string;
  value: ReactNode;
  foot?: ReactNode;
  tone?: string;
}) {
  return (
    <div className={"metric " + (tone ?? "")}>
      <span>{label}</span>
      <strong>{value}</strong>
      {foot && <small>{foot}</small>}
    </div>
  );
}
export function JsonView({ value }: { value: unknown }) {
  return <pre className="json-view">{JSON.stringify(value, null, 2)}</pre>;
}
export function OpenRun({ id }: { id: string }) {
  return (
    <Link className="text-link" to={"/runs/" + id}>
      Explore <ArrowUpRight size={14} />
    </Link>
  );
}
export function Validated() {
  return (
    <span className="validated">
      <Check size={14} /> Validated
    </span>
  );
}

/** Fixed, so that a scrolling table does not cut it off; kept inside the window. */
function place(event: SyntheticEvent<HTMLElement>) {
  const tip = event.currentTarget.querySelector<HTMLElement>("[role=tooltip]");
  if (!tip) return;
  const box = event.currentTarget.getBoundingClientRect();
  const { width, height } = tip.getBoundingClientRect();
  const below = box.bottom + 6;
  const fits = below + height < window.innerHeight || box.top < height + 6;
  tip.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - width - 8))}px`;
  tip.style.top = `${fits ? below : box.top - height - 6}px`;
}
/** Scrolls a wide table inside its box, and says so when part of it is out of view. */
export function TableWrap({ children }: { children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useEffect(() => {
    const element = box.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const check = () => setWide(element.scrollWidth > element.clientWidth + 1);
    const observer = new ResizeObserver(check);
    observer.observe(element);
    for (const child of element.children) observer.observe(child);
    check();
    return () => observer.disconnect();
  }, []);
  return (
    <>
      {wide && (
        <p className="scroll-hint">
          <MoveHorizontal size={14} aria-hidden /> This table is wider than the
          page. Scroll it sideways to see all columns.
        </p>
      )}
      <div
        className={"table-wrap" + (wide ? " wide" : "")}
        ref={box}
        tabIndex={wide ? 0 : undefined}
      >
        {children}
      </div>
    </>
  );
}

/** A word with its meaning, shown on hover, focus or tap. */
export function TermTip({
  term,
  children,
}: {
  term: Term | keyof typeof simulatorTerms;
  children?: ReactNode;
}) {
  const info = typeof term === "string" ? simulatorTerms[term] : term;
  if (!info) return children;
  return (
    <span
      className="term"
      tabIndex={0}
      onMouseEnter={place}
      onFocus={place}
      onClick={place}
    >
      {children ?? info.term}
      <span role="tooltip">
        {info.name && <strong>{info.name}. </strong>}
        {info.definition}
      </span>
    </span>
  );
}
/** Explains each given term where a text first uses it, also in the plural. */
export function Explained({ text, terms }: { text: string; terms: Term[] }) {
  if (!terms.length) return text;
  const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(
    `\\b((?:${[...terms]
      .sort((a, b) => b.term.length - a.term.length)
      .map((t) => escape(t.term))
      .join("|")})(?:e?s)?)\\b`,
    "gi",
  );
  const seen = new Set<Term>();
  return text.split(pattern).map((piece, i) => {
    const word = piece.toLowerCase();
    const term =
      i % 2
        ? (terms.find((t) => t.term.toLowerCase() === word) ??
          terms.find((t) =>
            ["s", "es"].some((end) => t.term.toLowerCase() + end === word),
          ))
        : undefined;
    const first = term && !seen.has(term);
    if (term) seen.add(term);
    return first ? (
      <TermTip term={term} key={i}>
        {piece}
      </TermTip>
    ) : (
      <Fragment key={i}>{piece}</Fragment>
    );
  });
}

export function VerdictMark({ verdict }: { verdict: Verdict }) {
  const words = { meets: "Meets", misses: "Misses", unknown: "Cannot tell" };
  const icon = {
    meets: <Check size={13} />,
    misses: <X size={13} />,
    unknown: <CircleHelp size={13} />,
  };
  return (
    <span className={"verdict " + verdict.state} title={verdict.reason}>
      {icon[verdict.state]}
      {words[verdict.state]}
      {verdict.share && (
        <small>
          {verdict.share.met} of {verdict.share.runs} runs
        </small>
      )}
    </span>
  );
}
