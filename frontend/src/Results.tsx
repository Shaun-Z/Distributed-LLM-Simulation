import {
  Fragment,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useQueries, useQuery } from "@tanstack/react-query";
import { Link, useLocation } from "react-router-dom";
import {
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronUp,
  CircleHelp,
  Copy,
  CornerDownRight,
  FlaskConical,
  Minus,
  RotateCcw,
  TriangleAlert,
  X,
} from "lucide-react";
import { api } from "./api";
import { Tradeoff, curveLooks, curveMarks } from "./Tradeoff";
import { curvesOf, loadSet, originOf } from "./frontier";
import { useTheme } from "./theme";
import {
  Card,
  Empty,
  ErrorBox,
  Loading,
  PageTitle,
  Explained,
  TableWrap,
  TermTip,
  VerdictMark,
} from "./ui";
import {
  againstBaselines,
  answeredOtherwise,
  answerParts,
  chartPoints,
  figureId,
  layout,
  limitSentence,
  limitWords,
  offAxis,
  allCalculated,
  calculated,
  chartGaps,
  chosen,
  variantsOf,
  otherSettings,
  rangeWords,
  assumedMark,
  sharedMain,
  sharedSetting,
  variantNames,
  variantWords,
  version,
  versions,
  causeIn,
  comparedName,
  hasEngineRuns,
  hasTail,
  requestsAtOnce,
  overtaking,
  ranked,
  reach,
  referenceText,
  sameRuns,
  studyTarget,
  readingWithoutLimits,
  seriesLooks,
  swapped,
  coordinate,
  drawnAsBars,
  withoutResult,
  drawnAsLine,
  hidden,
  fromAllRuns,
  gapText,
  judge,
  loadBehind,
  loadsOf,
  madeFrom,
  lower,
  phrase,
  mainBaseline,
  overrideKey,
  percentText,
  predictionGap,
  quantity,
  nothingFound,
  rangeText,
  searchText,
  searched,
  sameWithin,
  sentences,
  intervalName,
  meanOfRuns,
  rangeOfRuns,
  shareOfRuns,
  sideways,
  standing,
  standingText,
  required,
  typical,
  withOverrides,
  wordedAs,
  type ChartInfo,
  type Coordinate,
  type Compared,
  type Layout,
  type Placed,
  type Look,
  type Outcome,
  type Overrides,
  type Metric,
  type Point,
  type Question,
  type Study,
  type StudyCatalog,
  type StudyResponse,
  type Term,
  type Threshold,
  type Variable,
  type Verdict,
  secondOf,
  unsettled,
} from "./study";
import {
  BreakdownChart,
  LineStyles,
  PointMark,
  RankingChart,
  SeriesMark,
  VerdictMap,
} from "./StudyCharts";
import {
  BasisMark,
  Checks,
  Devices,
  HardwareMark,
  checksId,
  hasChecks,
} from "./Devices";
import { SettingsChart } from "./SideBars";
import { LinkMap } from "./LinkMap";
import { Links } from "./Links";
import { linksOf, type LinkFile } from "./connections";
import { devicesOf, hardwareOf, type DeviceFile } from "./hardware";
import "./results.css";

const outcomes: Record<Outcome, { label: string; icon: ReactNode }> = {
  favourable: { label: "Favourable", icon: <Check size={14} /> },
  unfavourable: { label: "Unfavourable", icon: <X size={14} /> },
  mixed: { label: "Depends on conditions", icon: <Minus size={14} /> },
  open: { label: "Not answered yet", icon: <CircleHelp size={14} /> },
};
/** What has to be true before an answer may claim this much. */
const standards = {
  high: "Simulation and independent estimates agree, and the speeds that matter were measured on real devices.",
  medium:
    "Simulation and independent estimates agree, or their difference is explained. The hardware speeds were not measured for this study.",
  low: "There are too few runs to decide, or simulation and estimates differ without an explanation, or there is only a calculation and no simulation.",
};
const confidences = {
  high: "High confidence",
  medium: "Medium confidence",
  low: "Low confidence",
  none: "Confidence not stated",
};
function OutcomeTag({
  of: { answer, outcome },
}: {
  of: { answer?: string | null; outcome: Outcome };
}) {
  const value = answer ? outcome : "open";
  return (
    <span className={"outcome " + value}>
      {outcomes[value].icon}
      {answer && value === "open" ? "Not settled yet" : outcomes[value].label}
    </span>
  );
}
/** The answers are written text, so they cannot follow limits that the reader enters. */
function Outdated() {
  return (
    <p className="outdated">
      <TriangleAlert size={14} /> Written for the original limits. Charts and
      tables use yours.
    </p>
  );
}
/** A number and its unit on one line: on a phone "13 s" would often break between them. */
const together = (text: string) =>
  text.replace(
    /(\d) (?=(s|ms|GB|USD|tokens\/s|Gbit\/s|percent)\b)/g,
    "$1\u00a0",
  );
/** The conclusion first and large; the sentences that qualify it follow in text size. */
function Answer({
  text,
  terms,
  heading,
}: {
  text: string;
  terms: Term[];
  heading?: boolean;
}) {
  const { first, groups } = answerParts(text);
  const Lead = heading ? "h2" : "p";
  const Heading = heading ? "h3" : "h2";
  return (
    <>
      <Lead className={answerClass(first)}>
        <Explained text={first} terms={terms} />
      </Lead>
      {groups.map((group, i) => (
        <div className="answer-group" key={i}>
          {group.heading && (
            <Heading>
              <Explained text={group.heading} terms={terms} />
            </Heading>
          )}
          <ul className="answer-rest">
            {group.sentences.map((sentence) => (
              <li key={sentence}>
                <Explained text={together(sentence)} terms={terms} />
              </li>
            ))}
          </ul>
        </div>
      ))}
    </>
  );
}
/** Headline size suits one short sentence, not a paragraph. */
const answerClass = (answer?: string | null) =>
  "answer" + (answer && answer.length > 140 ? " long" : "");

export function Results() {
  const location = useLocation();
  const catalog = useQuery({
    queryKey: ["studies"],
    queryFn: () => api<StudyCatalog>("/studies"),
  });
  const ids = catalog.data?.studies ?? [];
  const found = useQueries({
    queries: ids.map((id) => ({
      queryKey: ["study", id],
      queryFn: () => api<StudyResponse>("/studies/" + encodeURIComponent(id)),
    })),
  });
  const ready = catalog.isSuccess && found.every((r) => !r.isPending);
  const loaded = found.flatMap((r) => (r.data ? [r.data] : []));
  const signature = loaded.map((r) => r.study.id).join("\n");
  const slots = useMemo(
    () =>
      seriesLooks(
        loaded.map((r) => r.study),
        catalog.data?.index?.questions,
      ),
    [signature, catalog.data],
  );
  const [overrides, setOverrides] = useState<Overrides>({});
  const questions = catalog.data?.index?.questions;
  const places = useMemo(
    () =>
      layout(
        questions ?? [],
        loaded.map((r) => r.study),
      ),
    [signature, questions],
  );
  const hash = decodeURIComponent(location.hash.slice(1));
  // "#study-…" comes from a run, which knows its study but not where that is shown.
  const target = hash.startsWith("study-")
    ? studyTarget(
        hash.slice("study-".length),
        places,
        loaded.map((r) => r.study),
      )
    : hash;
  useEffect(() => {
    const found = ready && target ? document.getElementById(target) : null;
    // Nothing inside a closed element has a place to scroll to.
    for (
      let box = found?.closest("details");
      box;
      box = box.parentElement?.closest("details")
    )
      box.open = true;
    found?.scrollIntoView();
    // The same link can be followed twice.
  }, [ready, target, location.key]);

  if (catalog.error) return <ErrorBox error={catalog.error} />;
  if (!ready) return <Loading what="the study results" />;
  const { index, directory, problems, devices, links } = catalog.data!;
  const failures = [
    ...problems.map((p) => `${p.file}: ${p.message}`),
    ...found.flatMap((r, i) =>
      r.error ? [`${ids[i]}/study.json: ${r.error.message}`] : [],
    ),
  ];
  const studies = loaded.map((r) => r.study);
  const glossary = index?.glossary ?? [];
  const terms = glossary.filter((t) => !t.questions);
  /** Words that mean something else, or nothing, in the other answers. */
  const local = (q: Question) =>
    glossary.filter((t) => t.questions?.includes(q.id));
  const cited = new Set(
    index?.questions.flatMap((q) => q.evidence.map((e) => e.study)),
  );
  const uncited = loaded.filter((r) => !cited.has(r.study.id));
  const statuses = new Set([index?.status, ...studies.map((s) => s.status)]);
  const thresholds = studies
    .flatMap((s) => s.thresholds.map((t) => ({ t, study: s })))
    .filter(
      ({ t }, i, all) => all.findIndex((other) => other.t.id === t.id) === i,
    )
    .map((x) => ({
      ...x,
      // The questions whose evidence is checked against this set.
      questions: (index?.questions ?? [])
        .filter((q) =>
          q.evidence.some((e) =>
            studies
              .find((s) => s.id === e.study)
              ?.thresholds.some((t) => t.id === x.t.id),
          ),
        )
        .map((q) => q.id),
    }));
  // The answers speak of these levels long before the place where they can be changed.
  const levels = thresholds.map(({ t, study }) => ({
    term: t.label,
    definition: limitWords(t, overrides, study.metrics) + ".",
  }));
  const usedIn = (i: number) => listed(thresholds[i].questions);
  const shared = {
    slots,
    overrides,
    terms,
    levels,
    devices,
    links,
    // An address typed by hand has the same key as the one before it.
    target: { id: target, visit: location.key + location.hash },
  };
  const problemList = failures.length > 0 && (
    <div className="warning-box" role="alert">
      <TriangleAlert size={18} />
      <div>
        <strong>Some results could not be read and are missing here</strong>
        <ul>
          {failures.map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
      </div>
    </div>
  );
  if (!index && !loaded.length)
    return (
      <>
        <PageTitle
          eyebrow="Study results"
          title="No study results yet"
          description="This page will answer the research questions once results are saved."
        />
        {problemList}
        <Empty title="Nothing to show">
          Looking for index.json and study folders in {directory}. Single runs
          are under <Link to="/runs">Runs</Link>.
        </Empty>
      </>
    );
  const synthetic =
    index?.synthetic_note ??
    studies.find((s) => s.synthetic_hardware)?.synthetic_note ??
    (studies.some((s) => s.synthetic_hardware)
      ? "All hardware figures are assumed, not measured."
      : null);
  const real = (index?.questions ?? []).filter((q) =>
    hardwareOf(q, studies).has("public"),
  );
  const named = (questions: Question[]) => listed(questions.map((q) => q.id));
  const mixed = studies.some((s) => s.hardware_basis);
  /** The first question of each named group, where its heading stands. */
  const opens = (q: Question) => {
    const i = index!.questions.indexOf(q);
    return q.group && q.group !== index!.questions[i - 1]?.group;
  };
  return (
    <div className="results">
      {statuses.has("example") && (
        <div className="status-banner example" role="note">
          <FlaskConical size={18} />
          <span>
            <strong>Example data, not research results.</strong> It only shows
            how this page works. Do not draw any conclusion from it.
          </span>
        </div>
      )}
      {statuses.has("pilot") && (
        <div className="status-banner" role="note">
          <FlaskConical size={18} />
          <span>
            <strong>Pilot data.</strong> These runs test the method. They are
            not the final results.
          </span>
        </div>
      )}
      <header className="headline">
        <div className="eyebrow">
          {index ? "The question" : "Study results"}
        </div>
        <h1>{index?.question ?? "Results without a written answer"}</h1>
        {index && (
          <div className="headline-answer">
            <OutcomeTag of={index} />
            {index.answer ? (
              <Answer text={index.answer} terms={[...terms, ...levels]} />
            ) : (
              <p className="answer">
                No answer has been written yet. The data so far is below.
              </p>
            )}
            {index.answer && Object.keys(overrides).length > 0 && <Outdated />}
            {index.answer && levels.length > 0 && (
              <details className="levels">
                <summary>
                  The limits {listed(levels.map((l) => `“${l.term}”`))}: what
                  they mean and which questions use them
                </summary>
                <dl>
                  {levels.map((l, i) => (
                    <div key={l.term}>
                      <dt>
                        {l.term}
                        {usedIn(i) && ` (used in ${usedIn(i)})`}:
                      </dt>
                      <dd>{l.definition}</dd>
                    </div>
                  ))}
                </dl>
              </details>
            )}
          </div>
        )}
        {mixed && (
          <p className="synthetic">
            <TriangleAlert size={15} />
            <span>
              <strong>Simulated, not measured. </strong>
              {real.length > 0 && (
                <>
                  {named(real)} {real.length === 1 ? "uses" : "use"}{" "}
                  <TermTip term="publicHardware">
                    public figures of real products
                  </TermTip>
                  .{" "}
                </>
              )}
              {synthetic && (
                <>
                  Where a part is marked{" "}
                  <TermTip term="synthetic">synthetic hardware</TermTip>, all
                  device and network figures are assumed.
                </>
              )}
            </span>
          </p>
        )}
        {synthetic && !mixed && (
          <p className="synthetic">
            <TriangleAlert size={15} />
            <span>
              <strong>Simulated on synthetic hardware. </strong>
              {synthetic}
            </span>
          </p>
        )}
      </header>
      {problemList}
      {index && index.questions.length > 0 && (
        <nav className="scoreboard" aria-label="Questions and answers">
          {index.questions.map((q) => (
            <Fragment key={q.id}>
              {opens(q) && <h2 className="group-name">{q.group}</h2>}
              <Link to={"#" + q.id}>
                <span className="q-id">{q.id}</span>
                <span className="q-label">
                  <strong>
                    {q.label}. {q.question}
                  </strong>
                  {q.answer && (
                    // The rest stands with its charts, where the link leads.
                    <b>{sentences(q.answer)[0]}</b>
                  )}
                </span>
                <span className="q-tags">
                  <OutcomeTag of={q} />
                  {q.answer && <small>{confidences[q.confidence]}</small>}
                </span>
              </Link>
            </Fragment>
          ))}
        </nav>
      )}
      <Glossary terms={terms} label="Terms used on this page" />
      {index?.questions.some((q) => q.answer) && (
        <dl className="glossary" aria-label="How sure an answer is">
          {(["high", "medium", "low"] as const).map((level) => (
            <div key={level}>
              <dt>{confidences[level]}</dt>
              <dd>
                {standards[level]}
                {level === "high" &&
                  !index.questions.some(
                    (q) => q.answer && q.confidence === "high",
                  ) &&
                  " No answer here reaches this yet."}
              </dd>
            </div>
          ))}
        </dl>
      )}
      {thresholds.length > 0 && (
        <Limits
          thresholds={thresholds}
          overrides={overrides}
          onChange={setOverrides}
        />
      )}
      {index?.questions.map((q) => (
        <Fragment key={q.id}>
          {opens(q) && (
            <header className="group">
              <h2>{q.group}</h2>
              {mixed &&
                synthetic &&
                hardwareOf(q, studies).has("synthetic") && <p>{synthetic}</p>}
              <Glossary
                terms={glossary.filter((t) => t.questions?.includes(q.id))}
                label={`Terms used in ${q.group}`}
              />
            </header>
          )}
          <QuestionSection
            question={q}
            questions={index.questions}
            place={places[q.id]}
            loaded={loaded}
            mixed={mixed}
            checks={q === real[0]}
            folded={mixed && !hardwareOf(q, studies).has("public")}
            {...shared}
            terms={[...local(q), ...terms]}
          />
        </Fragment>
      ))}
      {uncited.length > 0 && (
        <section className="question">
          <div className="eyebrow">
            {index ? "Not part of an answer" : "Studies"}
          </div>
          <h2>{index ? "Other studies" : "Data without a written answer"}</h2>
          {uncited.map((r) => (
            <div key={r.study.id}>
              <h3>{r.study.question}</h3>
              {r.study.charts.map((chart) => (
                <Figure key={chart.id} response={r} chart={chart} {...shared} />
              ))}
              <Caveats
                assumptions={r.study.assumptions}
                limitations={r.study.limitations}
              />
            </div>
          ))}
        </section>
      )}
    </div>
  );
}

function Glossary({ terms, label }: { terms: Term[]; label: string }) {
  if (!terms.length) return null;
  return (
    <dl className="glossary" aria-label={label}>
      {terms.map((t) => (
        <div key={t.term}>
          <dt>
            {t.term}
            {t.name && <span> {t.name}</span>}
          </dt>
          <dd>{t.definition}</dd>
        </div>
      ))}
    </dl>
  );
}

function Limits({
  thresholds,
  overrides,
  onChange,
}: {
  thresholds: { t: Threshold; study: Study; questions: string[] }[];
  overrides: Overrides;
  onChange: (value: Overrides) => void;
}) {
  const everywhere = new Set(thresholds.flatMap((x) => x.questions)).size;
  // What is typed, including text that is no limit. It only takes effect once it is one.
  const [typed, setTyped] = useState<Record<string, string>>({});
  const changed = Object.keys(overrides).length > 0;
  const valid = (text: string) => Number(text) > 0 && Number.isFinite(+text);
  const broken = Object.values(typed).some((text) => !valid(text));
  const label = (metric: string) =>
    thresholds
      .flatMap(({ study }) => study.metrics)
      .find((m) => m.key === metric)?.label ?? metric;
  return (
    <section className="limits" aria-label="Limits">
      <div className="limits-head">
        <h2>What counts as usable</h2>
        <p>
          The charts and tables below are checked against these limits. Enter
          your own to see what changes. A few charts were worked out with the
          original limits; they will say so.
        </p>
      </div>
      <div className="limit-groups">
        {thresholds.map(({ t, study, questions }) => (
          <fieldset key={t.id}>
            <legend>
              {t.label}
              {questions.length > 0 && questions.length < everywhere && (
                <small> for {questions.join(", ")} only</small>
              )}
            </legend>
            {t.limits.map((l) => {
              const metric = study.metrics.find((m) => m.key === l.metric);
              const key = overrideKey(t.id, l.metric);
              const original = (l.max ?? l.min)!;
              const value = overrides[key] ?? original;
              const text = typed[key] ?? String(value);
              return (
                <label key={l.metric}>
                  <span title={metric?.definition ?? undefined}>
                    {metric?.label ?? l.metric}{" "}
                    {l.max != null ? "at most" : "at least"}
                  </span>
                  <input
                    type="number"
                    min="0"
                    step="any"
                    aria-label={`${t.label} ${metric?.label ?? l.metric} limit`}
                    aria-invalid={!valid(text)}
                    value={text}
                    onChange={(e) => {
                      setTyped({ ...typed, [key]: e.target.value });
                      if (!valid(e.target.value)) return;
                      const next = { ...overrides };
                      const number = Number(e.target.value);
                      if (number !== original) next[key] = number;
                      else delete next[key];
                      onChange(next);
                    }}
                  />
                  {valid(text) ? (
                    <span>
                      {metric?.unit}
                      {l.metric === "tpot_s" &&
                        ` (${quantity(1 / value, "token/s")})`}
                    </span>
                  ) : (
                    <strong className="limit-error" role="alert">
                      Enter a number above 0. Until then{" "}
                      {quantity(value, metric?.unit)} still applies.
                    </strong>
                  )}
                </label>
              );
            })}
          </fieldset>
        ))}
      </div>
      {swapped(
        thresholds.map(({ t }) => t),
        overrides,
      ).map((s) => (
        <p className="limits-changed" role="alert" key={s.strict + s.metric}>
          <TriangleAlert size={15} /> {s.lax} is now stricter than {s.strict}{" "}
          for {label(s.metric)}, so a point can be {s.strict.toLowerCase()}{" "}
          without being {s.lax.toLowerCase()}.
        </p>
      ))}
      {(changed || broken) && (
        <p className="limits-changed" role="status">
          {changed && (
            <>
              <TriangleAlert size={15} /> Charts and tables use your limits. The
              written answers still refer to the original ones.
            </>
          )}
          <button
            onClick={() => {
              setTyped({});
              onChange({});
            }}
          >
            <RotateCcw size={14} /> Restore original limits
          </button>
        </p>
      )}
    </section>
  );
}

type Shared = {
  slots: Record<string, Look>;
  overrides: Overrides;
  terms: Term[];
  /** The names of the sets of limits, explained. */
  levels: Term[];
  devices?: DeviceFile | null;
  links?: LinkFile | null;
  /** The element that the address points to, and which visit to it this is. */
  target: { id: string | null; visit: string };
  /** What an earlier chart of the same question already says. */
  said?: Said;
};
type Said = { limits: string[]; predictions: boolean; notes: string[] };
/** Lines and bars have the limits drawn with their names and values, so no sentence repeats them. */
const namesLimits = (chart: ChartInfo) => chart.kind === "line";
/** What a chart says about its limits, and whether it compares predictions with runs. */
const saidBy = (
  { response: { study }, chart }: { response: StudyResponse; chart: ChartInfo },
  overrides: Overrides,
): Said => {
  const drawn = study.metrics.filter(
    (m) =>
      m.key === chart.metric ||
      (chart.kind === "tradeoff" && m.key === chart.x),
  );
  return {
    limits: namesLimits(chart)
      ? []
      : drawn.flatMap(
          (m) => limitSentence(study.thresholds, overrides, m) ?? [],
        ),
    predictions: versions(chart)
      .map((c) => chartPoints(study, c))
      .some((points) =>
        drawn.some((m) => predictionGap(study, points, m.key) !== null),
      ),
    // Every chart of such a study needs the method, so these texts would stand below each.
    notes: study.simulation
      ? [study.simulation.note, ...drawn.flatMap((m) => m.definition ?? [])]
      : [],
  };
};

function QuestionSection({
  question: q,
  questions,
  place,
  loaded,
  mixed,
  checks,
  folded,
  ...shared
}: {
  question: Question;
  questions: Question[];
  place: Layout;
  loaded: StudyResponse[];
  /** The page has both kinds of hardware, so each answer says which one it rests on. */
  mixed: boolean;
  /** The comparison with measurements is shown once, under the first answer it concerns. */
  checks: boolean;
  /** Only the conclusion is shown until the reader asks for the rest. */
  folded: boolean;
} & Shared) {
  const { target, devices, links: linkFile } = shared;
  const aimed =
    target.id === q.id ||
    [...place.main, ...place.more].some(
      (f) => figureId(f.study, f.chart) === target.id,
    );
  const [open, setOpen] = useState(!folded || aimed);
  const [visit, setVisit] = useState(target.visit);
  // During rendering, so that the chart exists when the page scrolls to it.
  if (visit !== target.visit) {
    setVisit(target.visit);
    if (aimed) setOpen(true);
  }
  const all = loaded.map((r) => r.study);
  const used = devices && devicesOf(q, all, devices);
  const find = (f: Placed) => {
    const response = loaded.find((r) => r.study.id === f.study)!;
    return {
      response,
      chart: response.study.charts.find((c) => c.id === f.chart)!,
    };
  };
  const main = place.main.map(find);
  const more = place.more.map(find);
  const { overrides } = shared;
  const says = useMemo(
    () => place.main.map((f) => saidBy(find(f), overrides)),
    // The charts of a question are found in what was loaded.
    [place, loaded, overrides], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const saidBefore = (i: number): Said => ({
    limits: says.slice(0, i).flatMap((x) => x.limits),
    predictions: says.slice(0, i).some((x) => x.predictions),
    notes: says.slice(0, i).flatMap((x) => x.notes),
  });
  const links = (wanted: boolean) =>
    place.elsewhere
      .filter((f) => f.main === wanted)
      .map((f) => {
        const { chart } = find(f);
        const other = questions.find((o) => o.id === f.question);
        return (
          <p className="elsewhere" key={f.study + f.chart}>
            <CornerDownRight size={15} aria-hidden />
            <span>
              <Link to={"#" + figureId(f.study, f.chart)}>{chart.title}</Link>{" "}
              This chart answers both questions and is shown under {f.question}
              {other && `, ${other.label}`}.
            </span>
          </p>
        );
      });
  const studies = new Set(more.map((f) => f.response.study.id)).size;
  const charts = main.length + more.length;
  return (
    <section className="question" id={q.id}>
      <div className="eyebrow">
        {q.id} · {q.label}
      </div>
      <p className="question-text">
        <Explained text={q.question} terms={shared.terms} />
      </p>
      {q.answer ? (
        <Answer
          text={open ? q.answer : sentences(q.answer)[0]}
          terms={[...shared.terms, ...shared.levels]}
          heading
        />
      ) : (
        <h2 className="answer">No answer yet.</h2>
      )}
      {q.answer &&
        answeredOtherwise(
          q,
          loaded.map((r) => r.study),
          shared.overrides,
        ) && <Outdated />}
      <div className="certainty">
        <OutcomeTag of={q} />
        {mixed &&
          [...hardwareOf(q, all)].map((kind) => (
            <HardwareMark kind={kind} key={kind} />
          ))}
        {q.answer && (
          <p>
            <strong>
              {q.confidence === "none" ? (
                confidences.none
              ) : (
                <TermTip
                  term={{
                    term: confidences[q.confidence],
                    definition: standards[q.confidence],
                  }}
                />
              )}
              .
            </strong>{" "}
            {q.confidence_note ?? "No reason was recorded."}
            {devices && !checks && hasChecks(devices, q.label) && (
              <>
                {" "}
                <Link to={"#" + checksId(q.label)}>
                  Compare with the published measurements
                </Link>
              </>
            )}
          </p>
        )}
      </div>
      {folded && (
        <button
          className="unfold"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          {open
            ? `Fold ${q.id} again`
            : `Open ${q.id}: the full answer, ${charts} ${charts === 1 ? "chart" : "charts"} and the assumptions`}
        </button>
      )}
      {open && (
        <>
          {place.missing.map((name) => (
            <div className="warning-box" key={name}>
              <TriangleAlert size={18} />
              <span>The evidence {name} could not be found.</span>
            </div>
          ))}
          {links(true)}
          {main.map((f, i) => (
            <Figure
              key={f.response.study.id + f.chart.id}
              response={f.response}
              chart={f.chart}
              {...shared}
              said={saidBefore(i)}
            />
          ))}
          {used && (
            <Devices
              {...used}
              file={devices}
              cited={[...main, ...more].flatMap(({ chart }) =>
                (chart.reference_lines ?? []).flatMap((l) => l.sources ?? []),
              )}
            />
          )}
          {linkFile && (
            <Links links={linksOf(q, all, linkFile)} file={linkFile} />
          )}
          {devices && checks && <Checks file={devices} questions={questions} />}
          {q.explanations.length > 0 && (
            <details className="why">
              <summary>Why is that?</summary>
              {q.explanations.map(({ text, basis }) =>
                basis !== "simulation" ? (
                  <aside key={text}>
                    <strong>
                      {basis === "program"
                        ? "Measured with our own program, on one computer"
                        : "Calculated, not simulated"}
                    </strong>
                    <p>{text}</p>
                  </aside>
                ) : (
                  <p key={text}>{text}</p>
                ),
              )}
            </details>
          )}
          {(more.length > 0 || links(false).length > 0) && (
            <details className="more">
              <summary>
                <h3>
                  More evidence
                  {more.length > 0 &&
                    ` (${more.length} ${more.length === 1 ? "chart" : "charts"} from ${studies} ${studies === 1 ? "study" : "studies"})`}
                </h3>
              </summary>
              {links(false)}
              {more.map((f) => (
                <FoldedFigure
                  key={f.response.study.id + f.chart.id}
                  response={f.response}
                  chart={f.chart}
                  {...shared}
                  said={saidBefore(main.length)}
                />
              ))}
            </details>
          )}
          {!q.evidence.length && (
            <p className="hint">No data has been linked to this question.</p>
          )}
          <Caveats assumptions={q.assumptions} limitations={q.limitations} />
        </>
      )}
    </section>
  );
}

/** Only the title until it is opened; a chart cannot be drawn in a closed element. */
function FoldedFigure(
  props: { response: StudyResponse; chart: ChartInfo } & Shared,
) {
  const { target, response, chart } = props;
  const id = figureId(response.study.id, chart.id);
  const [open, setOpen] = useState(target.id === id);
  useEffect(() => {
    if (target.id === id) setOpen(true);
  }, [target.id, target.visit, id]);
  return (
    <details
      id={id}
      className={target.id === id ? "target" : ""}
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>{chart.title}</summary>
      {open && <Figure {...props} folded />}
    </details>
  );
}

function Caveats({
  assumptions,
  limitations,
}: {
  assumptions: string[];
  limitations: string[];
}) {
  if (!assumptions.length && !limitations.length) return null;
  return (
    <div className="caveats">
      {[
        { title: "This assumes", items: assumptions },
        { title: "This does not tell you", items: limitations },
      ].map(
        ({ title, items }) =>
          items.length > 0 && (
            <div key={title}>
              <h4>{title}</h4>
              <ul>
                {items.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          ),
      )}
    </div>
  );
}

type FigureInput = {
  response: StudyResponse;
  chart: ChartInfo;
  /** Inside an element that already has the title and the address of this chart. */
  folded?: boolean;
} & Shared;
function Figure(props: FigureInput) {
  return props.chart.kind === "map" ? (
    <MapFigure {...props} />
  ) : props.chart.choose?.length ? (
    <SwitchedFigure {...props} />
  ) : (
    <PointFigure {...props} />
  );
}
/** The setting last chosen for a chart, for the way back from one of its runs. */
const lastChosen = new Map<string, Coordinate>();
/** One chart that can be switched between settings, instead of a chart for each of them. */
function SwitchedFigure(props: FigureInput) {
  const { response, chart } = props;
  const { variables } = response.study;
  const id = figureId(response.study.id, chart.id);
  const choices = chart.choose!;
  const [where, setWhere] = useState(() => {
    const last = lastChosen.get(id);
    // The study can have changed since then.
    const known = Object.entries(last ?? {}).every(([key, value]) =>
      choices.some((c) => c.where[key] === value),
    );
    return last && known ? last : choices[0].where;
  });
  const current = choices[chosen(choices, where)];
  const shown = useMemo(
    () => version(chart, current ?? { where }),
    [chart, current, where],
  );
  const offered = variables.flatMap((v) => {
    const values = [...new Set(choices.flatMap((c) => c.where[v.key] ?? []))];
    return values.length > 1 ? [{ v, values }] : [];
  });
  const go = (key: string, value: string | number) => {
    const next = { ...where, [key]: value };
    lastChosen.set(id, next);
    setWhere(next);
  };
  return (
    <PointFigure
      {...props}
      chart={shown}
      titled={!!current?.title}
      missing={current ? current.missing : "This combination was not studied."}
      choices={
        offered.length > 0 && (
          <>
            <div className="chart-choices">
              {offered.map(({ v, values }) => {
                const names = values.map((x) => coordinate(x, v.unit));
                return values.length > 3 || names.join("").length > 60 ? (
                  <label key={v.key}>
                    <span>{v.label}</span>
                    <select
                      value={values.indexOf(where[v.key])}
                      onChange={(e) =>
                        go(v.key, values[Number(e.target.value)])
                      }
                    >
                      {names.map((name, i) => (
                        <option key={name} value={i}>
                          {name}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <div role="group" aria-label={v.label} key={v.key}>
                    <span>{v.label}</span>
                    <div className="segmented">
                      {values.map((x, i) => (
                        <button
                          key={x}
                          aria-pressed={x === where[v.key]}
                          className={x === where[v.key] ? "selected" : ""}
                          onClick={() => go(v.key, x)}
                        >
                          {names[i]}
                        </button>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
            {current && !current.missing && (
              <Load study={response.study} chart={shown} where={where} />
            )}
          </>
        )
      }
    />
  );
}
/** How many requests a load has that its name does not say. */
function Load({
  study,
  chart,
  where,
}: {
  study: Study;
  chart: ChartInfo;
  where: Coordinate;
}) {
  const loads = loadsOf(study, chart);
  const numbers = [...new Set(loads.map((l) => l.text))];
  const named = (n: string) =>
    n === "1" ||
    Object.values(where).some((v) => new RegExp(`\\b${n}\\b`).test(`${v}`));
  if (!loads.length || numbers.every(named)) return null;
  return (
    <p className="chart-load">
      <strong>Requests at once here:</strong>{" "}
      {numbers.length === 1
        ? numbers[0]
        : loads.map((l) => `${l.text} (${l.label})`).join(", ")}
      .
    </p>
  );
}
/** Areas that were calculated: there are no runs, so nothing of a chart of points applies. */
function MapFigure({
  response: { study, warnings },
  chart,
  slots,
  terms,
  levels,
  target,
  links,
  folded = false,
}: FigureInput) {
  const id = figureId(study.id, chart.id);
  const maps = chart.maps ?? [];
  return (
    <Card
      id={folded ? undefined : id}
      className={`figure ${study.status}${!folded && target.id === id ? " target" : ""}`}
    >
      <div className="figure-head">
        {!folded && (
          <h3>
            <Explained text={chart.title} terms={[...terms, ...levels]} />
          </h3>
        )}
        {chart.reading && (
          <p>
            <Explained text={chart.reading} terms={terms} />
          </p>
        )}
      </div>
      <Problems of={warnings} />
      {maps.length && chart.series?.length === 2 ? (
        <LinkMap study={study} chart={chart} file={links} slots={slots} />
      ) : (
        <Empty title="No map recorded for this chart" />
      )}
      {maps.length > 0 && (
        <details>
          <summary>How this was produced</summary>
          <Command value={maps[0].command} />
          <p className="hint">Study {study.id}</p>
        </details>
      )}
    </Card>
  );
}
function Problems({ of: warnings }: { of: string[] }) {
  if (!warnings.length) return null;
  return (
    <details className="warning-box">
      <summary>
        {warnings.length}{" "}
        {warnings.length === 1 ? "problem was" : "problems were"} found in the
        data of this study
      </summary>
      <ul>
        {warnings.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ul>
    </details>
  );
}
function PointFigure({
  response: { study, warnings },
  chart,
  slots,
  overrides,
  terms,
  levels,
  target,
  devices,
  folded = false,
  titled = false,
  choices,
  missing,
  said,
}: FigureInput & {
  /** Has a title of its own that the summary around it does not show. */
  titled?: boolean;
  choices?: ReactNode;
  /** Why the setting that was chosen has nothing to show. */
  missing?: string | null;
}) {
  const id = figureId(study.id, chart.id);
  const [picked, setPicked] = useState<{ point?: Point; points: Point[] }>();
  const [slow, setSlow] = useState(false);
  const points = useMemo(() => chartPoints(study, chart), [study, chart]);
  // A point of another setting is not in this chart any more.
  const selected = picked?.points === points ? picked.point : undefined;
  const setSelected = (point?: Point) => setPicked({ point, points });
  const thresholds = useMemo(
    () => withOverrides(study.thresholds, overrides),
    [study, overrides],
  );
  const metric = study.metrics.find((m) => m.key === chart.metric);
  const tradeoff = chart.kind === "tradeoff";
  const across = tradeoff && study.metrics.find((m) => m.key === chart.x);
  const drawable =
    (tradeoff ? across : study.variables.some((v) => v.key === chart.x)) &&
    (chart.kind === "breakdown" || metric) &&
    (chart.kind !== "heatmap" ||
      study.variables.some((v) => v.key === chart.y));
  const gaps = metric || chart.kind === "breakdown" ? chartGaps(study, chart, points) : []; // prettier-ignore
  const series = study.series.filter((s) =>
    [...points, ...gaps].some((p) => p.series === s.key),
  );
  // Only bars show by their stripes that a value is not plainly from one run.
  const formula = allCalculated(points);
  // From how many runs the points that need several were put together.
  const parts = [
    ...new Set(points.filter((p) => p.composed).map((p) => p.n_runs)),
  ];
  // Measured and calculated points have no run of ours.
  const opens = points.some((p) => p.basis) ? "details" : "runs";
  const striped = chart.kind === "line" &&
    sideways(study, chart, points, thresholds, false) && [
      ...new Set([
        ...(formula ? [] : points.map(madeFrom).filter(Boolean)),
        ...series
          .filter((s) => s.assumed && points.some((p) => p.series === s.key))
          .map(() => "assumed"),
      ]),
    ];
  const beside = series.filter((s) =>
    points.some((p) => p.series === s.key && offAxis(study, chart, p)),
  );
  // Between named cases there is no line, only the points.
  const dots =
    !drawnAsBars(chart, points) &&
    points.some((p) => typeof p.x[chart.x] === "string");
  const flat = (key: string) =>
    points.some((p) => p.series === key && p.x[chart.x] === undefined);
  const allLimits = [across, metric].flatMap(
    (m) => (m && limitSentence(study.thresholds, overrides, m)) || [],
  );
  // Once for each question is enough, unless the reader set the limit.
  const limits = allLimits
    .filter(
      (text) =>
        text.includes("(your limit)") ||
        (!namesLimits(chart) && !said?.limits.includes(text)),
    )
    .join(" ");
  const method = points.some((p) => !p.basis) ? study.simulation : undefined;
  // What an earlier chart of the question explained is folded, for those who come by a link.
  const known = (text: string) => !!said?.notes.includes(text);
  const repeated = [
    ...[across, metric].flatMap((m) =>
      m && m.definition ? [{ name: m.label, text: m.definition }] : [],
    ),
    ...(method ? [{ name: method.name, text: method.note }] : []),
  ].filter((n) => known(n.text));
  const reading = [
    allLimits.length
      ? readingWithoutLimits(chart.reading ?? "", study.thresholds)
      : chart.reading,
    limits,
  ]
    .filter(Boolean)
    .join(" ");
  // Shares and best loads were counted when the study was made, not on this page.
  const outdated = study.thresholds.filter(
    (t) =>
      t.limits.some((l) => overrides[overrideKey(t.id, l.metric)] != null) &&
      (metric?.key === "within_" + t.id ||
        points.some((p) => Object.values(p.x).includes(t.label))),
  );
  const stochastic = points.some((p) => p.stochastic);
  const samples = points.filter((p) => p.stochastic).map((p) => p.n_runs);
  const each = Math.min(...samples),
    most = Math.max(...samples);
  const perPoint = each === most ? `${each}` : `${each} to ${most}`;
  // What the chart holds fixed, unless its title already says so.
  const held = Object.entries(chart.where).flatMap(([key, value]) => {
    const v = study.variables.find((v) => v.key === key);
    return v &&
      typeof value === "number" &&
      !new RegExp(`\\b${value}\\b`).test(`${chart.title} ${reading}`)
      ? [`${v.label}: ${coordinate(value, v.unit)}.`]
      : [];
  });
  const shares =
    !!metric && points.some((p) => shareOfRuns(p, metric.key) !== null);
  const means =
    !!metric && points.some((p) => meanOfRuns(p, metric.key) !== null);
  const together =
    means && points.every((p) => !p.stochastic || fromAllRuns(p, metric.key));
  const ranges =
    metric &&
    points
      .flatMap((p) => rangeOfRuns(p, metric.key) ?? [])
      .map((r) => `${Math.round(r.level * 100)}%`)[0];
  const measured = study.series.filter(
    (s) => s.measured && points.some((p) => p.series === s.key),
  );
  const few =
    !shares &&
    !means &&
    points.some(
      (p) => p.stochastic && metric && p.metrics[metric.key]?.p95 == null,
    );
  const interval = points.some(
    (p) =>
      metric &&
      !shares &&
      p.metrics[metric.key]?.ci?.some((c) => c.statistic === "p95"),
  );
  const predicted =
    chart.kind === "line" &&
    study.predictions.filter(
      (p) => p.metric === metric?.key && series.some((s) => s.key === p.series),
    );
  const match =
    predicted && metric ? predictionGap(study, points, metric.key) : null;
  const matches =
    chart.kind === "tradeoff"
      ? [chart.x, chart.metric].flatMap((key) => {
          const info = study.metrics.find((m) => m.key === key);
          const found = info && predictionGap(study, points, info.key);
          return found ? [{ ...found, label: lower(info.label) }] : [];
        })
      : [];
  const empty = points.filter(
    (p) => !p.n_success && (!metric || typical(p, metric.key) === null),
  );
  const comparison =
    match || (matches.length > 0 && !slow) ? (
      <p className="figure-note">
        <strong>Prediction against simulation:</strong>{" "}
        {match ? (
          <>
            {stochastic ? "predictions and medians" : "they"} differ by{" "}
            {apart(match.gap)} over {match.compared}{" "}
            {match.compared === 1 ? "point" : "points"}.
          </>
        ) : (
          <>
            they differ by{" "}
            {matches
              .map(
                (m) =>
                  `${apart(m.gap)} in ${m.label} (${m.compared} ${m.compared === 1 ? "setting" : "settings"})`,
              )
              .join(" and ")}
            .
          </>
        )}
      </p>
    ) : null;
  // After the first chart of a question a good match is no news; a poor one always is.
  const comparedBelow =
    !!said?.predictions &&
    [match, ...matches].every((m) => !m || m.gap <= sameWithin);
  const props = {
    study,
    chart,
    points,
    thresholds,
    slots,
    selected,
    // A chart hands back a copy of the point, which would not be marked as selected.
    onSelect: (p: Point) =>
      setSelected(
        points.includes(p)
          ? p
          : (points.find(
              (q) =>
                q.series === p.series &&
                JSON.stringify(q.x) === JSON.stringify(p.x),
            ) ?? p),
      ),
  };
  /** The conditions of a point; in short, only those that differ within this chart. */
  const where = (p: Point, short = false) =>
    study.variables
      .filter((v) => p.x[v.key] !== undefined)
      .filter(
        (v) =>
          !short ||
          points.some(
            (o) => o.x[v.key] !== undefined && o.x[v.key] !== p.x[v.key],
          ),
      )
      .map((v) =>
        // A name says by itself what it is; a number does not.
        short && typeof p.x[v.key] === "string"
          ? p.x[v.key]
          : `${v.label} ${coordinate(p.x[v.key], v.unit)}`,
      )
      .join(", ");
  if (missing)
    return (
      <Card
        id={folded ? undefined : id}
        className={`figure ${study.status}${!folded && target.id === id ? " target" : ""}`}
      >
        <div className="figure-head">
          {(!folded || titled) && <h3>{chart.title}</h3>}
          {choices}
        </div>
        <Empty title="No result for this combination">{missing}</Empty>
      </Card>
    );
  // Which other values the bars of this chart show besides the main one.
  const others =
    chart.kind === "line" && metric && drawnAsBars(chart, points)
      ? points.flatMap((p) =>
          variantsOf(p, metric.key)
            // An equal value, such as the price of a cable, leaves no line to explain.
            .filter((v) => v.value !== typical(p, metric.key))
            .map((v) => ({ key: v.key, name: v.name, main: p.main_name })),
        )
      : [];
  return (
    <Card
      id={folded ? undefined : id}
      className={`figure ${study.status}${!folded && target.id === id ? " target" : ""}`}
    >
      <div className="figure-head">
        {(!folded || titled) && (
          <h3>
            <Explained text={chart.title} terms={[...terms, ...levels]} />
          </h3>
        )}
        {reading && (
          <p>
            <Explained text={reading} terms={terms} />
          </p>
        )}
        {held.length > 0 && <p>{held.join(" ")}</p>}
        {choices}
        {outdated.length > 0 && (
          <p className="outdated">
            <TriangleAlert size={14} /> This chart does not follow your limits:
            its values were worked out with the original{" "}
            {outdated.map((t) => t.label).join(" and ")} limits.
          </p>
        )}
      </div>
      <Problems of={warnings} />
      <div className="figure-plot">
        {study.status === "example" && (
          <span className="watermark" aria-hidden>
            EXAMPLE DATA
          </span>
        )}
        {!points.length ? (
          <Empty title="No points recorded for this chart" />
        ) : !drawable ? (
          <p className="hint">
            This chart refers to data the study does not declare. The recorded
            values are in the table.
          </p>
        ) : chart.kind === "line" ? (
          <>
            <div className="chart-key">
              {series.map((s) => (
                <span key={s.key} title={s.definition ?? undefined}>
                  {beside.includes(s) || (dots && !flat(s.key)) ? (
                    <PointMark series={s.key} slots={slots} />
                  ) : (
                    <SeriesMark
                      series={s.key}
                      slots={slots}
                      line={drawnAsLine(study, chart, points, s.key)}
                    />
                  )}
                  {[s.label, sharedSetting(points, s.key)]
                    .filter(Boolean)
                    .join(", ")}
                  {s.role === "baseline" && <em>baseline</em>}
                  {s.role === "control" && <em>control</em>}
                  {s.assumed && (
                    <em>
                      <TermTip
                        term={{ term: assumedMark(s), definition: s.assumed }}
                      />
                    </em>
                  )}
                </span>
              ))}
              {chart.range && (
                <span>
                  <i className="works" />
                  {chart.range.label}
                </span>
              )}
              {striped && striped.length > 0 && (
                <span>
                  <i className="striped" />
                  Striped: {listed(striped, "or")}
                </span>
              )}
              {others.length > 0 && (
                <span>
                  <i className="range" />
                  Thin line: {rangeWords(others)}
                </span>
              )}
              {predicted && predicted.length > 0 && (
                <span>
                  <i className="line dotted" />
                  Predicted{predicted[0].label ? `: ${predicted[0].label}` : ""}
                </span>
              )}
              {(shares ||
                thresholds.some((t) =>
                  t.limits.some((l) => l.metric === metric?.key),
                )) && (
                <span>
                  <i className="line dashed" />{" "}
                  {shares
                    ? `Needed: ${percentText(required)} of runs`
                    : "Limit"}
                </span>
              )}
              {chart.reference_lines?.map((line) => (
                <span key={line.label}>
                  <i className="line reference" />
                  {referenceText(line, metric?.unit)}
                </span>
              ))}
            </div>
            <LineStyles
              splits={hasEngineRuns(study)}
              series={series.filter(
                (s) =>
                  !beside.includes(s) &&
                  drawnAsLine(study, chart, points, s.key) &&
                  (!dots || flat(s.key)),
              )}
              slots={slots}
            />
            <SettingsChart {...props} />
          </>
        ) : tradeoff ? (
          <Tradeoff {...props} slow={slow} onSlow={setSlow} devices={devices} />
        ) : chart.kind === "breakdown" ? (
          <BreakdownChart {...props} />
        ) : chart.kind === "ranking" ? (
          <RankingChart {...props} />
        ) : (
          <VerdictMap {...props} />
        )}
      </div>
      {chart.kind !== "breakdown" && !tradeoff && metric && (
        <AtAGlance {...props} />
      )}
      <p className="figure-note">
        {[across, metric].map(
          (m) =>
            m &&
            m.definition &&
            !known(m.definition) && (
              <Fragment key={m.key}>
                <strong>{m.label}:</strong> {m.definition}{" "}
              </Fragment>
            ),
        )}
        {formula ? (
          <>
            <strong>Calculated, not simulated:</strong> all values come from a
            formula, so there are no runs.{" "}
          </>
        ) : stochastic ? (
          <>
            {shares
              ? `Each dot is the share of ${perPoint} random runs; the shaded box is its 95% confidence interval. `
              : ranges
                ? `${measured.length ? "The dots of the simulation" : "Dots"} are means of ${perPoint} random runs; the bars hold ${ranges} of the runs. `
                : together
                  ? `Each dot is one value found from ${perPoint} random runs together; ${chart.range ? "point at a row to see the 95% confidence intervals. " : "the shaded box is its 95% confidence interval. Where none can be seen, it is smaller than the dot. "}`
                  : means
                    ? repeated.length
                      ? `Dots are means of ${perPoint} random runs, with the lowest and highest run and the 95% interval of the mean. `
                      : `Dots are means of ${perPoint} random runs; the bars reach from the lowest to the highest run. The shaded box is the 95% confidence interval of the mean; where none can be seen, it is smaller than the dot. `
                    : `Dots are medians of ${perPoint} random runs. `}
            {chart.kind === "line" &&
              !shares &&
              !means &&
              "Bars reach the 95th percentile (p95), to show how far runs vary. "}
            {interval &&
              "The shaded box is the confidence interval of the p95; where it reaches the edge of the chart, there are too few finished runs to bound it. "}
            {few &&
              "Hollow dots have too few runs for a p95; their dashed bars show the fastest and slowest run. "}
            {thresholds.length > 0 &&
              `A point meets a set of limits if at least ${percentText(required)} of runs meet all of them at once, with 95% confidence. A run that did not finish counts as a miss. `}
          </>
        ) : (
          `Nothing random is simulated here, so each ${points.some((p) => p.basis) ? "simulated " : ""}point is a single run${parts.length ? `, or put together from ${parts.length > 1 ? `${Math.min(...parts)} to ${Math.max(...parts)}` : parts[0] === 2 ? "two" : parts[0]} runs,` : ""} and has no spread. `
        )}
        {points.some((p) => loadBehind(p))
          ? `Point at a value to see which load it was reached with, or select it to see its ${opens}.`
          : `Select a point to see its ${opens}.`}
      </p>
      {measured.map((s) => (
        <p className="figure-note" key={s.key}>
          <strong>{s.label}, not simulated:</strong> {s.measured}
        </p>
      ))}
      {method && !known(method.note) && (
        <p className="figure-note">
          <strong>{method.name}:</strong> {method.note}
        </p>
      )}
      {repeated.length > 0 && (
        <details className="figure-note">
          <summary>
            Explained above: {listed(repeated.map((n) => `“${n.name}”`))}
          </summary>
          {repeated.map((n) => (
            <p key={n.name}>
              <strong>{n.name}:</strong> {n.text}
            </p>
          ))}
        </details>
      )}
      {chart.kind === "line" &&
        metric &&
        hidden(study, chart, points, metric.key).map((group) => {
          const names = group.map(
            (key) => study.series.find((s) => s.key === key)?.label,
          );
          return (
            <p className="figure-note" key={group.join()}>
              <strong>One line covers another:</strong>{" "}
              {names.slice(0, -1).join(", ")} and {names.at(-1)} have nearly the
              same values here, so their lines lie on top of each other.
            </p>
          );
        })}
      {chart.kind === "line" && beside.length > 0 && (
        <p className="figure-note">
          <strong>Fixed:</strong> {listed(beside.map((s) => s.label))}{" "}
          {beside.length === 1 ? "is a control" : "are controls"} with a setup
          of {beside.length === 1 ? "its" : "their"} own that does not change
          along the horizontal axis, so{" "}
          {beside.length === 1
            ? "it stands beside it as a single point"
            : "they stand beside it as single points"}
          .
        </p>
      )}
      {!comparedBelow && comparison}
      {[
        {
          points: empty.filter((p) => p.basis),
          why: metric
            ? "Not drawn because the study gives no value"
            : "Not drawn because the time was not split up",
        },
        {
          // A point without any run stands for a search that found nothing.
          points: empty.filter((p) => !p.n_runs && !p.basis),
          why: chosenByLimit(points, thresholds)
            ? "No bar, because no tested load is within the limits"
            : "Not drawn because there is no run",
        },
        {
          points: empty.filter((p) => p.n_runs && memoryFull(p)),
          why: "Not drawn because the data does not fit in memory",
        },
        {
          points: empty.filter((p) => p.n_runs && !memoryFull(p)),
          why: "Not drawn because no run finished",
        },
      ].map(
        (group) =>
          group.points.length > 0 && (
            <p className="figure-note" key={group.why}>
              <TriangleAlert size={14} /> {group.why}:{" "}
              {study.series
                .flatMap((s) => {
                  const own = group.points.filter((p) => p.series === s.key);
                  return own.length
                    ? `${s.label} (${listed(own.map((p) => where(p, true)))})`
                    : [];
                })
                .join("; ")}
              .
            </p>
          ),
      )}
      {(["impossible", "not_run"] as const).map((why) => {
        const own = gaps.filter((g) => g.why === why);
        const said = (g: (typeof own)[number]) => `${gapText(g)}: ${g.reason}`;
        return [...new Map(own.map((g) => [said(g), g])).values()].map(
          (one) => (
            <details className="figure-note" key={why + said(one)}>
              <summary>
                <strong>{capital(gapText(one))}:</strong>{" "}
                {study.series
                  .flatMap((s) => {
                    const at = own.filter(
                      (g) => g.series === s.key && said(g) === said(one),
                    );
                    if (!at.length) return [];
                    const places = listed(at.map((g) => coordinate(g.x[chart.x], study.variables.find((v) => v.key === chart.x)?.unit))); // prettier-ignore
                    // No brackets inside brackets.
                    return places.includes("(")
                      ? `${s.label}: ${places}`
                      : `${s.label} (${places})`;
                  })
                  .join("; ")}
              </summary>
              {one.reason}
            </details>
          ),
        );
      })}
      {selected && (
        <PointPanel
          study={study}
          chart={chart}
          // Its results on slower devices come from a run of their own.
          point={
            slow ? { ...selected, runs: selected.slow_runs ?? [] } : selected
          }
          points={points}
          where={where(selected)}
          figure={id}
          thresholds={thresholds}
          onClose={() => setSelected(undefined)}
        />
      )}
      {series.map(
        ({ key, label, sources = [] }) =>
          sources.length > 0 && (
            <details key={key}>
              <summary>
                {sources.length === 1
                  ? "Source"
                  : `Sources (${sources.length})`}{" "}
                for “{label}”
              </summary>
              <ul className="sources">
                {sources.map((of) => (
                  <li key={of.url}>
                    <a href={of.url} target="_blank" rel="noopener noreferrer">
                      {of.title}
                    </a>
                    {of.note && `: ${of.note}`}
                  </li>
                ))}
              </ul>
            </details>
          ),
      )}
      <details>
        <summary>All values in this chart ({points.length} points)</summary>
        {comparedBelow && comparison}
        <ValueTable {...props} metric={chart.metric} />
        <HowCalculated study={study} points={points} />
      </details>
      <details>
        <summary>How this was produced</summary>
        <dl className="setup">
          {study.hardware_basis && (
            <div>
              <dt>Device figures</dt>
              <dd>{study.hardware_basis.note}</dd>
            </div>
          )}
          {study.fixed.map((f) => (
            <div key={f.label}>
              <dt>{f.label}</dt>
              <dd>
                {f.value} {f.unit}
                {f.basis && <BasisMark basis={f.basis} note={f.note} />}
              </dd>
            </div>
          ))}
          {Object.entries(chart.where).map(([key, value]) => {
            const v = study.variables.find((v) => v.key === key);
            return (
              <div key={key}>
                <dt>{v?.label ?? key}</dt>
                <dd>{coordinate(value, v?.unit)}</dd>
              </div>
            );
          })}
          <div>
            <dt>Sample</dt>
            <dd>{study.sample_unit ?? "Not stated"}</dd>
          </div>
        </dl>
        {series.some((s) => s.definition) && (
          <dl className="setup">
            {series.map((s) => (
              <div key={s.key}>
                <dt>{s.label}</dt>
                <dd>{s.definition ?? "Not described"}</dd>
              </div>
            ))}
          </dl>
        )}
        {typeof study.provenance.command === "string" && (
          <Command value={study.provenance.command} />
        )}
        <p className="hint">
          Study {study.id} · source revision{" "}
          {String(study.provenance.source_revision ?? "not recorded")}
          {study.provenance.source_dirty === true &&
            " with uncommitted changes"}
        </p>
      </details>
    </Card>
  );
}

type FigureProps = {
  study: Study;
  chart: ChartInfo;
  points: Point[];
  thresholds: Threshold[];
  slots: Record<string, Look>;
  onSelect: (point: Point) => void;
  selected?: Point;
};

/** The chart in numbers: at how many points is each option usable, or ahead? */
function AtAGlance({ study, chart, points, thresholds, slots }: FigureProps) {
  const metric = study.metrics.find((m) => m.key === chart.metric)!;
  // Every set-up of a ranking has its own load, which can explain its place.
  const loads =
    chart.kind === "ranking" && points.some((p) => requestsAtOnce(p) !== null);
  // A chart by link that draws a cost is not about the speed limits, which have their own.
  const links = chart.x === "link";
  const aside =
    links &&
    !thresholds.some((t) => t.limits.some((l) => l.metric === metric.key));
  const checked = chosenByLimit(points, thresholds) ? [] : thresholds;
  const columns = aside ? [] : checked;
  const rows = (
    chart.kind === "ranking"
      ? ranked(points, metric).flatMap(
          (p) => study.series.find((s) => s.key === p.series) ?? [],
        )
      : study.series
  ).filter(
    (s) =>
      points.some((p) => p.series === s.key) &&
      // Nothing but "Baseline" could be said of it, unless it has a load.
      (columns.length > 0 || loads || s.role !== "baseline"),
  );
  // A share of runs is judged by what is needed; a multiple of another share says little.
  const baselines = study.series.filter(
    (s) =>
      metric.unit !== "share" &&
      s.role === "baseline" &&
      points.some(
        (p) =>
          p.series === s.key ||
          againstBaselines(study, p, metric.key, points).some(
            (c) => c.baseline.key === s.key,
          ),
      ),
  );
  if (!rows.length || (!checked.length && !baselines.length)) return null;
  // A gain in the charted metric may be paid for in another one that has a limit.
  const others = study.metrics.filter(
    (m) =>
      m.key !== metric.key &&
      thresholds.some((t) => t.limits.some((l) => l.metric === m.key)),
  );
  const weakest = (ratios: number[]) => Math.min(...ratios, Number.MAX_VALUE);
  const ratiosOf = (
    key: string,
    baseline: string,
    of: string,
    by: Compared = "p50",
  ) => {
    const all = points
      .filter((p) => p.series === key)
      .flatMap((p) => againstBaselines(study, p, of, points, by))
      .filter((c) => c.baseline.key === baseline);
    const ratios = all.flatMap((c) => c.ratios);
    const second = all.flatMap((c) => c.second);
    return { ratios, second: second.length === ratios.length ? second : [] };
  };
  const comparisons = (key: string) =>
    baselines
      .map((baseline) => ({
        baseline,
        ...ratiosOf(key, baseline.key, metric.key),
      }))
      .filter((c) => c.ratios.length > 0)
      .sort(
        (a, b) =>
          Number(b.baseline.key === mainBaseline(study, key)) -
            Number(a.baseline.key === mainBaseline(study, key)) ||
          weakest(a.ratios) - weakest(b.ratios),
      );
  // Baselines next to devices that are there for reference leave nothing to compare.
  const versusColumn =
    baselines.length > 0 &&
    rows.some((s) => s.role === "candidate" || comparisons(s.key).length > 0);
  const variable = study.variables.find((v) => v.key === chart.x);
  // Only a line runs through the tested points, so only there is something between them.
  const line = chart.kind === "line" && variable;
  const reaches = (key: string, threshold: Threshold) =>
    line
      ? reach(
          study,
          points.filter((p) => p.series === key),
          line,
          threshold,
          metric,
        )
      : null;
  // "3 of 3 links" says more than "3 of 3 tested points".
  const counted = (text: string) =>
    links
      ? text
          .replace(/\bat ((both|all|\d)[^,]*?) tested point/g, "on $1 link")
          .replace(/tested point/g, "link")
      : text;
  /** Where settings have names, the names of these points. */
  const at = (own: Point[], some: Point[]) =>
    line && some.length <= 3 && some.length < own.length ? named(some) : "";
  const ranged = rows.some((s) => columns.some((t) => reaches(s.key, t)));
  const versus = (
    key: string,
    {
      baseline,
      ...median
    }: {
      baseline: Study["series"][number];
      ratios: number[];
      second: number[];
    },
  ) => {
    const own = points.filter((p) => p.series === key);
    const valued = own.filter((p) => typical(p, metric.key) !== null);
    // Where only some links have a baseline, the reader has to know which.
    const beside = links
      ? valued.filter((p) =>
          againstBaselines(study, p, metric.key, points).some(
            (c) => c.baseline.key === baseline.key,
          ),
        )
      : valued;
    const partly = beside.length < valued.length;
    const lone = valued.length - beside.length;
    const worth = (p: Point) =>
      typical(p, metric.key)! * (metric.better === "lower" ? -1 : 1);
    const best = valued.length
      ? valued.reduce((a, b) => (worth(b) > worth(a) ? b : a))
      : null;
    const turn =
      line && overtaking(study, own, metric, line, baseline.key, points);
    /** Random runs have a median and a tail, and one can be ahead where the other is not. */
    const said = (by: Compared, text: string) =>
      own.some((p) => p.stochastic)
        ? `${comparedName(by, own, metric.key)}: ${text}`
        : capital(text);
    return (
      <div className="versus" key={baseline.key}>
        {ways(own, metric).map((by) => {
          const { ratios, second } =
            by === "p50" ? median : ratiosOf(key, baseline.key, metric.key, by);
          if (!ratios.length) return null;
          const { headline, range } = (
            checked.length || !searched(metric) ? standingText : searchText
          )(
            ratios,
            wordedAs(metric),
            // The only baseline is marked as such, and its name would be half of the sentence.
            links && baselines.length === 1 ? "the baseline" : baseline.label,
            second,
          );
          const crossed = by === "p50" && turn;
          return (
            <Fragment key={by}>
              <strong>
                {partly && beside.length === 1 && `On ${named(beside)}: `}
                {said(by, counted(crossed ? crossed.headline : headline))}
              </strong>
              {crossed && crossed.detail && <small>{crossed.detail}</small>}
              {range && <small>{range}</small>}
              {partly && (
                <small>
                  {beside.length > 1 &&
                    `compared on ${beside.length > 3 ? `${beside.length} of its ${valued.length} links` : named(beside)}; `}
                  the baseline has no value on the{" "}
                  {lone === 1 ? "other link" : `other ${lone} links`}
                </small>
              )}
              {partly && best && !beside.includes(best) && (
                <small>
                  not compared: its best value,{" "}
                  {quantity(typical(best, metric.key), metric.unit)}
                  {best.basis && ` (${best.basis})`} on {named([best])}
                </small>
              )}
            </Fragment>
          );
        })}
        {others.flatMap((m) =>
          ways(own, m).map((by) => {
            const { ratios, second } = ratiosOf(key, baseline.key, m.key, by);
            if (
              !ratios.length ||
              [...ratios, ...second].every((r) => standing(r) === 0)
            )
              return null;
            const text = standingText(ratios, wordedAs(m), undefined, second);
            const worse = [...ratios, ...second].some((r) => standing(r) < 0);
            return (
              <small key={m.key + by} className={worse ? "tradeoff" : ""}>
                {worse && <TriangleAlert size={12} aria-hidden />}
                {m.label}
                {own.some((p) => p.stochastic) &&
                  `, ${comparedName(by, own, m.key).toLowerCase()}`}
                : {counted(text.headline)}
                {text.range && ` (${text.range})`}
              </small>
            );
          }),
        )}
      </div>
    );
  };
  /** Settings with names, such as links, are more useful by name than as a count. */
  const named = (own: Point[]) => {
    const names = own.map((p) => p.x[chart.x]);
    return names.every((n) => typeof n === "string")
      ? listed(names as string[])
      : "";
  };
  /** "TPOT", or "TPOT (7) and TTFT (3)" when not every point has all of them. */
  const causes = (verdicts: Verdict[]) => {
    const names = verdicts
      .flatMap((v) => v.because)
      .map((name) => causeIn(study, name, metric));
    const counts = [...new Set(names)]
      .map((name) => ({ name, n: names.filter((v) => v === name).length }))
      .sort((a, b) => b.n - a.n);
    const all = counts.every((c) => c.n === verdicts.length);
    return counts
      .map((c) => (all ? c.name : `${c.name} (${c.n})`))
      .join(" and ");
  };
  return (
    <>
      <TableWrap>
        <table className="glance">
          <thead>
            <tr>
              <th scope="col">
                {ranged && line
                  ? `For which ${lower(line.label)}…`
                  : columns.length
                    ? links
                      ? "On the links with a value"
                      : "At the tested points"
                    : "Option"}
              </th>
              {columns.map((t) => (
                <th scope="col" key={t.id}>
                  {t.label}: all limits hold
                  <small>
                    {limitText(t, study)}
                    {points.some((p) => p.stochastic) &&
                      `, in at least ${percentText(required)} of runs`}
                  </small>
                </th>
              ))}
              {loads && (
                <>
                  <th scope="col">{metric.label}</th>
                  <th scope="col">
                    Requests at once
                    <small>the load it reached that with</small>
                  </th>
                </>
              )}
              {versusColumn && (
                <th scope="col">
                  {metric.label} against{" "}
                  {baselines.length === 1
                    ? "the baseline"
                    : baselines.some((b) =>
                          rows.some(
                            (s) => mainBaseline(study, s.key) === b.key,
                          ),
                        )
                      ? "the main baseline"
                      : "the strongest baseline"}
                  <small>
                    Within {sameWithin * 100}% counts as about the same
                  </small>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const own = points.filter((p) => p.series === s.key);
              const compared = comparisons(s.key);
              const end = sharedMain(own);
              const notes = [
                assumedMark(s),
                // Some names say it already.
                end && !s.label.includes(end) && `with ${end}`,
              ].filter(Boolean);
              const same = line && own.length > 1 && sameRuns(own);
              return (
                <tr key={s.key}>
                  <th scope="row">
                    {chart.kind !== "ranking" && (
                      <SeriesMark
                        series={s.key}
                        slots={slots}
                        line={drawnAsLine(study, chart, points, s.key)}
                      />
                    )}
                    {s.label}
                    {notes.length > 0 && <small>{notes.join(", ")}</small>}
                  </th>
                  {columns.map((t) => {
                    const part = same ? null : reaches(s.key, t);
                    if (part)
                      return (
                        <td key={t.id} data-label={t.label}>
                          <strong>{part.headline}</strong>
                          <small>{part.detail}</small>
                        </td>
                      );
                    const found = own.map((p) => judge(p, t, study));
                    const single = own.length === 1 || same;
                    return (
                      <td key={t.id} data-label={t.label}>
                        <strong>
                          {single
                            ? verdictNames[found[0].state]
                            : tally(
                                found,
                                links ? "on" : "at",
                                links ? "link" : "point",
                              )}
                        </strong>
                        {(["meets", "unknown", "misses"] as const).map(
                          (state) => {
                            const those = found.filter(
                              (v) => v.state === state,
                            );
                            const why =
                              (state === "misses" ? "limited by " : "") +
                              causes(those);
                            const where = at(
                              own,
                              own.filter((_, i) => found[i].state === state),
                            );
                            if (!those.length || !(why || where)) return null;
                            // All alike, the line above says already which points it is.
                            if (single || those.length === own.length)
                              return (
                                <small key={state}>
                                  {state === "unknown" &&
                                  single &&
                                  !own[0].stochastic
                                    ? those[0].reason
                                    : why}
                                </small>
                              );
                            return (
                              <small key={state}>
                                {verdictNames[state]}:{" "}
                                {where && why
                                  ? `${where} (${why})`
                                  : where || why}
                              </small>
                            );
                          },
                        )}
                        {same && (
                          <small>
                            does not depend on the {lower(line.label)}
                          </small>
                        )}
                      </td>
                    );
                  })}
                  {loads && (
                    <>
                      <td data-label={metric.label}>
                        <strong>{own[0] && found(own[0], metric)}</strong>
                      </td>
                      <td data-label="Requests at once">
                        <strong>
                          {own[0]?.n_runs
                            ? quantity(requestsAtOnce(own[0]))
                            : "None"}
                        </strong>
                        {own[0] && <small>{loadBehind(own[0])}</small>}
                      </td>
                    </>
                  )}
                  {versusColumn && (
                    <td data-label={`${metric.label} against a baseline`}>
                      {s.role === "baseline" ? (
                        "Baseline"
                      ) : compared.length ? (
                        <>
                          {versus(s.key, compared[0])}
                          {compared.length > 1 && (
                            <details>
                              <summary>
                                {compared.length - 1} other{" "}
                                {compared.length === 2
                                  ? "baseline"
                                  : "baselines"}
                              </summary>
                              {compared.slice(1).map((c) => versus(s.key, c))}
                            </details>
                          )}
                        </>
                      ) : own.some((p) => p.n_runs > 0) ? (
                        "No baseline at the same conditions"
                      ) : !checked.length ? (
                        nothingFound
                      ) : (
                        "No run to compare"
                      )}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableWrap>
      {points.some(
        (p) =>
          p.also?.length &&
          columns.some((t) => judge(p, t, study).state === "unknown"),
      ) && (
        <p className="hint">
          “Cannot tell” stands where the bar is on one side of a limit and a
          part of its thin line on the other.
        </p>
      )}
      {secondOf(study, "tpot_s") && (
        <p className="hint">
          “Cannot tell” stands where the simulated time per token and the slower
          calculated one lead to different results.
        </p>
      )}
    </>
  );
}

const verdictNames = { meets: "Yes", unknown: "Cannot tell", misses: "No" };
/** How many points have each verdict, for example "Cannot tell on 3 links, no on 1". */
function tally(found: Verdict[], at: string, what: string) {
  const counts = (["meets", "unknown", "misses"] as const)
    .map((state) => ({
      name: verdictNames[state],
      n: found.filter((v) => v.state === state).length,
    }))
    .filter((c) => c.n > 0);
  const { length } = found;
  if (counts.length === 1)
    return `${counts[0].name} ${at} ${length === 2 ? "both" : `all ${length}`} ${what}s`;
  return counts
    .map(({ name, n }, i) =>
      i
        ? `${lower(name)} ${at} ${n}`
        : `${name} ${at} ${n} ${what}${n === 1 ? "" : "s"}`,
    )
    .join(", ");
}
const apart = (gap: number) =>
  gap < 0.001 ? "less than 0.1%" : `at most ${quantity(gap * 100)}%`;
const capital = (text: string) => text[0].toUpperCase() + text.slice(1);
const listed = (names: string[], last = "and") =>
  names.length > 1
    ? `${names.slice(0, -1).join(", ")} ${last} ${names.at(-1)}`
    : names[0];

/** True where every point was chosen by a limit, so checking it again tells nothing new. */
const chosenByLimit = (points: Point[], thresholds: Threshold[]) =>
  points.length > 0 &&
  points.every((p) =>
    Object.values(p.x).some((v) => thresholds.some((t) => t.label === v)),
  );

/** A value without a run behind it is a zero that stands for "found nothing". */
const found = (p: Point, m: Study["metrics"][number]) => {
  const value = typical(p, m.key);
  return value === 0 && withoutResult(p)
    ? nothingFound
    : quantity(value, m.unit);
};
const against = (
  ratios: number[],
  metric: Study["metrics"][number],
  chosen: boolean,
  baseline: string,
  second: number[],
) => {
  const unit = wordedAs(metric);
  if (
    !(chosen && searched(metric)) &&
    !ratios.some((r, i) => unsettled(r, second[i]))
  )
    return capital(rangeText(ratios, unit, baseline));
  const { headline, range } = searchText(ratios, unit, baseline, second);
  return capital(headline + (range && ` (${range})`));
};

const limitText = (threshold: Threshold, study: Study) =>
  threshold.limits
    .map((l) => {
      const metric = study.metrics.find((m) => m.key === l.metric);
      return `${metric?.label ?? l.metric} ${l.max != null ? "≤" : "≥"} ${quantity(l.max ?? l.min, metric?.unit)}`;
    })
    .join(", ");

/** The statistics in which a chart of these points shows a metric. */
const ways = (points: Point[], metric: { key: string }): Compared[] =>
  hasTail(points, metric.key) ? ["p50", "p95"] : ["p50"];
/** "Median: " where a point has more than one value to compare by. */
const named = (p: Point, by: Compared, metric: string) =>
  p.stochastic ? `${comparedName(by, [p], metric)}: ` : "";

const upper = (text: string) => text[0].toUpperCase() + text.slice(1);
/** Whether every run of a point stopped because memory was too small. */
const memoryFull = (p: Point) =>
  p.runs.length > 0 &&
  p.runs.every((r) => r.failure_reason?.includes("CAPACITY_BLOCKED"));

/**
 * A chart of two metrics shows them, also on slower devices, and those with a limit. The
 * other figures of a study, which can be dozens, stand with the selected setting.
 */
function chartMetrics(
  study: Study,
  chart: ChartInfo,
  thresholds: Threshold[],
): Metric[] {
  const many = study.metrics.length > 10;
  if (chart.kind !== "tradeoff" && !many) return study.metrics;
  const keys = [
    // What the study draws at all is worth a column; its other figures are in the details.
    ...(chart.kind !== "tradeoff"
      ? study.charts.flatMap((c) => [c.metric, c.mark])
      : []),
    chart.x,
    chart.metric,
    chart.slow?.x,
    chart.slow?.metric,
    ...thresholds.flatMap((t) => t.limits.map((l) => l.metric)),
  ];
  return study.metrics.filter((m) => keys.includes(m.key));
}

function ValueTable({
  study,
  chart,
  points,
  thresholds,
  slots,
  metric,
  selected,
  onSelect,
}: FigureProps & { metric?: string | null }) {
  const { theme } = useTheme();
  const curves =
    chart.kind === "tradeoff" ? curvesOf(study, chart, points) : [];
  const curveMark = curveMarks(
    curves,
    curveLooks(curves, theme, slots, !!chart.curves),
  );
  const listed = chartMetrics(study, chart, thresholds);
  const left = study.metrics.length - listed.length;
  const loads = points.some((p) => loadBehind(p));
  const given = study.variables.filter((v) =>
    points.some((p) => p.x[v.key] !== undefined),
  );
  // The other choices for a point follow it. They have no bar, only a line here.
  const extra = useMemo(
    () => new Map(points.map((p) => [p, otherSettings(p)])),
    [points],
  );
  const all = points.flatMap((p) => [p, ...extra.get(p)!]);
  // With many variables the results would be out of sight, so what is the same everywhere
  // stands above, and the load tells the batches.
  const single = (v: Variable, among: Point[]) =>
    new Set(among.flatMap((p) => p.x[v.key] ?? [])).size === 1;
  const same = given.filter((v) =>
    chart.kind === "tradeoff"
      ? single(v, points)
      : // Elsewhere a row without the variable says so in its column.
        points.length > 1 &&
        v.key !== chart.x &&
        single(v, all) &&
        all.every((p) => p.x[v.key] !== undefined),
  );
  const variables = given.filter(
    (v) =>
      !same.includes(v) &&
      !(
        chart.kind === "tradeoff" &&
        loads &&
        ["batch_size", "groups"].includes(v.key)
      ),
  );
  const parts = metric ? [] : study.breakdown_components;
  const checked = chosenByLimit(points, thresholds) ? [] : thresholds;
  const sorted = [...points].sort((a, b) => {
    for (const v of variables) {
      const [x, y] = [a.x[v.key], b.x[v.key]];
      if (x === y) continue;
      if (x === undefined) return -1;
      if (y === undefined) return 1;
      if (typeof x === "number" && typeof y === "number") return x - y;
    }
    return 0;
  });
  const rows = sorted.flatMap((p) => [p, ...extra.get(p)!]);
  // A figure that no row of this chart has belongs to other charts of the study.
  const metrics = listed.filter(
    (m) => m.key === metric || rows.some((p) => m.key in p.metrics),
  );
  return (
    <>
      {left > 0 && (
        <p className="hint">
          {chart.kind === "tradeoff" &&
            same.length > 0 &&
            `Every simulated setting: ${same
              .map((v) => {
                const p = points.find((p) => p.x[v.key] !== undefined)!;
                return phrase(v, p.x[v.key]);
              })
              .join(", ")}. `}
          Select a setting to see its other {left} figures.
        </p>
      )}
      {chart.kind !== "tradeoff" && same.length > 0 && (
        <p className="hint">
          The same in every row:{" "}
          {same
            .map((v) => `${v.label}: ${coordinate(points[0].x[v.key], v.unit)}`)
            .join("; ")}
          .
        </p>
      )}
      <TableWrap>
        <table className="values">
          <thead>
            <tr>
              <th scope="col">Option</th>
              {variables.map((v) => (
                <th scope="col" key={v.key} title={v.definition ?? undefined}>
                  {v.label}
                </th>
              ))}
              {loads && <th scope="col">Load</th>}
              {metrics.map((m) => (
                <th
                  scope="col"
                  key={m.key}
                  title={m.definition ?? undefined}
                  style={
                    chart.kind === "tradeoff" ? { minWidth: 150 } : undefined
                  }
                >
                  {m.label}
                </th>
              ))}
              {parts.map((c) => (
                <th scope="col" key={c.key} title={c.definition ?? undefined}>
                  {c.label}
                </th>
              ))}
              {checked.map((t) => (
                <th scope="col" key={t.id}>
                  {t.label}
                </th>
              ))}
              <th scope="col">Runs finished</th>
              <th scope="col">
                <span className="visually-hidden">Details</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((p, i) => {
              const info = study.series.find((s) => s.key === p.series);
              return (
                <tr key={i} className={p === selected ? "selected" : ""}>
                  <td>
                    {curves.length ? (
                      curveMark(p)
                    ) : (
                      <SeriesMark
                        series={p.series}
                        slots={slots}
                        line={drawnAsLine(study, chart, points, p.series)}
                      />
                    )}
                    {info?.label ?? p.series}
                    {!points.includes(p) && <small>not in the chart</small>}
                  </td>
                  {variables.map((v) => (
                    <td key={v.key}>
                      {p.x[v.key] !== undefined
                        ? coordinate(p.x[v.key], v.unit)
                        : p.basis === "published"
                          ? "–"
                          : info?.role === "control"
                            ? "fixed"
                            : "any"}
                    </td>
                  ))}
                  {loads && (
                    <td>
                      {loadBehind(p) ??
                        (p.basis
                          ? (p.basis === "calculated" && loadSet(p)) ||
                            upper(originOf(p)!)
                          : p.n_runs
                            ? "N/A"
                            : nothingFound)}
                    </td>
                  )}
                  {metrics.map((m) => {
                    const s = p.metrics[m.key];
                    const share = shareOfRuns(p, m.key);
                    const mean = meanOfRuns(p, m.key);
                    return (
                      <td key={m.key}>
                        {found(p, m)}
                        {m.key === metric && p.main_name && (
                          <small className="line">with {p.main_name}</small>
                        )}
                        {p.stochastic && typical(p, m.key) !== null && (
                          <small>
                            {share
                              ? `${quantity(share.low, m.unit)} to ${quantity(share.high, m.unit)}`
                              : mean
                                ? `${intervalName(mean)} ${quantity(mean.low, m.unit)} to ${quantity(mean.high, m.unit)}`
                                : `p95 ${s?.p95 != null ? quantity(s.p95, m.unit) : "needs more runs"}`}
                          </small>
                        )}
                        {calculated(p, m.key) && (
                          <small>calculated, no run</small>
                        )}
                        {ways([p], m).map((by) => {
                          const [strongest] = againstBaselines(
                            study,
                            p,
                            m.key,
                            points,
                            by,
                          );
                          return (
                            strongest && (
                              <small key={by}>
                                {named(p, by, m.key)}
                                {against(
                                  strongest.ratios,
                                  m,
                                  !checked.length,
                                  strongest.baseline.label,
                                  strongest.second,
                                )}
                              </small>
                            )
                          );
                        })}
                        {/* Those of the other metrics are in the details of a point. */}
                        {(m.key === metric ? variantsOf(p, m.key) : []).map(
                          (v) => (
                            <small key={v.key} className="line">
                              {quantity(v.value, m.unit)} {variantNames(v)}
                              {madeFrom(v.point) && `, ${madeFrom(v.point)}`}
                            </small>
                          ),
                        )}
                      </td>
                    );
                  })}
                  {parts.map((c) => (
                    <td key={c.key}>{quantity(p.breakdown?.[c.key], "s")}</td>
                  ))}
                  {checked.map((t) => (
                    <td key={t.id}>
                      <VerdictMark verdict={judge(p, t, study)} />
                    </td>
                  ))}
                  <td>
                    {p.basis
                      ? upper(originOf(p)!)
                      : `${p.n_success} of ${p.n_runs}`}
                    {p.composed && <small>parts of one result</small>}
                    {p.n_failed > 0 && (
                      <small>{p.n_failed} did not finish</small>
                    )}
                  </td>
                  <td>
                    {p.basis !== "published" && (
                      <button onClick={() => onSelect(p)}>
                        {p.basis ? "Details" : "Runs"}
                      </button>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableWrap>
    </>
  );
}

function Command({ value }: { value: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="command">
      <code>{value}</code>
      <button
        className="icon-button"
        aria-label="Copy command"
        title={copied ? "Copied" : "Copy command"}
        onClick={() =>
          navigator.clipboard?.writeText(value).then(
            () => setCopied(true),
            () => setCopied(false),
          )
        }
      >
        {copied ? <Check size={14} /> : <Copy size={14} />}
      </button>
    </div>
  );
}

/** Values without a run rest on a formula and its assumptions, so these are written out. */
function HowCalculated({ study, points }: { study: Study; points: Point[] }) {
  const metrics = study.metrics.filter(
    (m) => m.definition && points.some((p) => calculated(p, m.key)),
  );
  if (!metrics.length) return null;
  return (
    <details className="how-calculated">
      <summary>How the calculated values were worked out</summary>
      {metrics.map((m) => (
        <p key={m.key}>
          <strong>{m.label}:</strong> {m.definition}
        </p>
      ))}
    </details>
  );
}

/** Everything behind one point: what was measured, by which runs, and how to repeat it. */
function PointPanel({
  study,
  chart,
  point,
  points,
  where,
  figure,
  thresholds,
  onClose,
}: {
  study: Study;
  chart: ChartInfo;
  point: Point;
  points: Point[];
  where: string;
  /** The address of the chart, for the way back from a run. */
  figure: string;
  thresholds: Threshold[];
  onClose: () => void;
}) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    panel.current?.scrollIntoView?.({ block: "nearest" });
  }, [point]);
  const info = study.series.find((s) => s.key === point.series);
  const load = loadBehind(point);
  // A figure that this series has nowhere in the study belongs to others.
  const listed = chartMetrics(study, chart, thresholds);
  const main = listed.filter(
    (m) =>
      m.key in point.metrics ||
      study.points.some((p) => p.series === point.series && m.key in p.metrics),
  );
  const given = (m: Metric) => typical(point, m.key) !== null;
  // A figure that another name already gives, with the same value and unit, is left out.
  const rest = study.metrics.filter(
    (m, i) =>
      !main.includes(m) &&
      given(m) &&
      ![...main, ...study.metrics.slice(0, i)].some(
        (o) =>
          o !== m &&
          given(o) &&
          o.unit === m.unit &&
          typical(point, o.key) === typical(point, m.key),
      ),
  );
  const missing = study.metrics.filter((m) => !listed.includes(m) && !given(m));
  const repeated =
    study.metrics.length - listed.length - rest.length - missing.length;
  // A run has its own figures only; those on slower devices come from another run.
  const ofRun = main.filter(
    (m) =>
      ![chart.slow?.x, chart.slow?.metric].includes(m.key) &&
      !fromAllRuns(point, m.key),
  );
  // The other values of the setting, each read like a point of its own.
  const others = (point.also ?? []).map((v) => ({
    v,
    own: {
      ...point,
      metrics: v.metrics,
      runs: v.runs ?? [],
      n_runs: v.runs?.length ?? 0,
      basis: v.basis,
      composed: v.composed,
    } as Point,
  }));
  const figures = (metrics: Metric[]) =>
    metrics.map((m) => {
      const s = point.metrics[m.key];
      return (
        <div key={m.key}>
          <dt>{m.label}</dt>
          <dd>
            <strong>{found(point, m)}</strong>
            {point.main_name && variantsOf(point, m.key).length > 0 && (
              <small>with {point.main_name}</small>
            )}
            {calculated(point, m.key) && (
              <small>calculated from the results, no run of its own</small>
            )}
            {point.stochastic && s && !shareOfRuns(point, m.key) && (
              <small>
                {fromAllRuns(point, m.key)
                  ? `found from ${s.n} runs together`
                  : meanOfRuns(point, m.key)
                    ? `mean of ${s.n} runs`
                    : `median · p95 ${quantity(s.p95, m.unit)}`}
                {(s.min != null ||
                  !(rangeOfRuns(point, m.key) || fromAllRuns(point, m.key))) &&
                  ` · range ${quantity(s.min, m.unit)} to ${quantity(s.max, m.unit)}`}
              </small>
            )}
            {shareOfRuns(point, m.key) && (
              <small>share of {point.n_runs} runs</small>
            )}
            {s?.ci?.map((c) => (
              <small key={c.statistic}>
                {c.statistic !== "runs" &&
                  !fromAllRuns(point, m.key) &&
                  `${c.statistic}: `}
                {intervalName(c)}{" "}
                {c.low === null ? "no lower bound" : quantity(c.low, m.unit)} to{" "}
                {c.high === null ? "no upper bound" : quantity(c.high, m.unit)}
                {c.method && ` (${c.method})`}
              </small>
            ))}
            {ways([point], m).flatMap((by) =>
              againstBaselines(study, point, m.key, points, by).map((c) => (
                <small key={by + c.baseline.key}>
                  {named(point, by, m.key)}
                  {against(
                    c.ratios,
                    m,
                    chosenByLimit(points, thresholds),
                    c.baseline.label,
                    c.second,
                  )}
                  {c.ratios.length > 1 &&
                    `, over its ${c.ratios.length} points`}
                </small>
              )),
            )}
            {variantsOf(point, m.key).map((v) => (
              <small key={v.key}>
                {quantity(v.value, m.unit)} {variantWords(v)}
              </small>
            ))}
          </dd>
        </div>
      );
    });
  return (
    <div
      className="point-panel"
      ref={panel}
      role="region"
      aria-label="Selected point"
    >
      <div className="point-head">
        <div>
          <h4>{info?.label ?? point.series}</h4>
          <p>{where || "Does not depend on the variables in this chart"}</p>
          {point.basis === "calculated" && (
            <p>
              <strong>Calculated, not simulated</strong>
            </p>
          )}
          {point.composed && (
            <p>
              <strong>Put together {madeFrom(point)}:</strong>{" "}
              {howComposed(point.composed)}
            </p>
          )}
          {point.note && <p>{point.note}</p>}
          {load && <p>Load: {load}</p>}
        </div>
        <button
          className="icon-button"
          aria-label="Close details"
          onClick={onClose}
        >
          <X size={15} />
        </button>
      </div>
      <dl className="point-metrics">
        {figures(
          // A publication gives no figures on slower devices.
          point.basis === "published" ? main.filter(given) : main,
        )}
        {thresholds.map((t) => {
          const verdict = judge(point, t, study);
          return (
            <div key={t.id}>
              <dt>{t.label}</dt>
              <dd>
                <VerdictMark verdict={verdict} />
                <small>{verdict.reason}</small>
              </dd>
            </div>
          );
        })}
      </dl>
      {rest.length + missing.length > 0 && (
        <details>
          <summary>Other figures of this setting ({rest.length})</summary>
          <dl className="point-metrics">{figures(rest)}</dl>
          {missing.length + repeated > 0 && (
            <p className="hint">
              {missing.length > 0 &&
                `${missing.length} other ${missing.length === 1 ? "figure of the study is" : "figures of the study are"} not given for this setting. `}
              {repeated > 0 &&
                `${repeated} with the same value as one above, under another name, ${repeated === 1 ? "is" : "are"} left out.`}
            </p>
          )}
        </details>
      )}
      <HowCalculated study={study} points={[point]} />
      {point.basis && (
        <p className="hint">
          {point.basis === "published"
            ? "Taken from a publication, so there is no run of ours to open."
            : "Worked out with a formula, so there is no run to open."}
        </p>
      )}
      {others.map(({ v, own }) => {
        const how = [
          v.basis === "calculated" &&
            "Calculated with a formula, not simulated.",
          // Mostly they were put together like the point itself.
          v.composed &&
            v.composed !== point.composed &&
            `Put together ${madeFrom(own)}: ${howComposed(v.composed)}`,
          v.note,
        ].filter(Boolean);
        return how.length > 0 ? (
          <p key={v.key}>
            <strong>The same {variantWords(v)}:</strong> {how.join(" ")}
          </p>
        ) : null;
      })}
      <RunTable
        rows={[
          ...point.runs.map((run) => ({
            run,
            point,
            of: ["main value", point.main_name].filter(Boolean).join(", "),
          })),
          ...others.flatMap(({ v, own }) =>
            own.runs.map((run) => ({
              run,
              point: own,
              of: variantWords(v),
            })),
          ),
        ]}
        metrics={ofRun}
        figure={figure}
        simulation={study.simulation}
        measured={!!info?.measured}
      />
    </div>
  );
}

/** A sentence that opens like its heading would say it twice. */
const howComposed = (text: string) =>
  capital(text.replace(/^put together from (\w+ )?runs:\s*/i, ""));

function RunTable({
  rows,
  metrics,
  figure,
  simulation,
  measured,
}: {
  /** The runs of a point and of its other values, and what each belongs to. */
  rows: { run: Point["runs"][number]; point: Point; of: string }[];
  metrics: Metric[];
  /** The address of the chart, for the way back from a run. */
  figure: string;
  simulation: Study["simulation"];
  /** Whether a real program ran, which no page of a run can show. */
  measured: boolean;
}) {
  const [shown, setShown] = useState(10);
  const first = rows[0]?.run;
  useEffect(() => setShown(10), [first]);
  const several = new Set(rows.map((r) => r.of)).size > 1;
  // A run that is one part of a value has no such value of its own.
  const parts = rows.some((r) => r.point.composed);
  const columns = metrics.filter(
    (m) => !parts || rows.some((r) => typeof r.run[m.key] === "number"),
  );
  const pages = rows.some((r) => r.run.run_id) || (!simulation && !measured);
  return (
    <>
      {rows.length > 0 && !pages && (
        <p className="hint">
          {measured
            ? "A real program ran here, so there is no page of a simulated run."
            : `${simulation!.name}: these runs have no page of their own.`}
        </p>
      )}
      {rows.length > 0 && (
        <TableWrap>
          <table className="values">
            <thead>
              <tr>
                {several && <th scope="col">Run for the</th>}
                <th scope="col">Seed</th>
                <th scope="col">Outcome</th>
                {columns.map((m) => (
                  <th scope="col" key={m.key}>
                    {m.label}
                  </th>
                ))}
                {pages && <th scope="col">Run details</th>}
                <th scope="col">Command to repeat it</th>
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, shown).map(({ run: r, point, of }, i) => (
                <tr key={i}>
                  {several && <td>{of}</td>}
                  <td>{r.seed ?? "N/A"}</td>
                  <td>
                    {r.status === "SUCCESS" ? "Finished" : r.status}
                    {r.failure_reason && <small>{r.failure_reason}</small>}
                  </td>
                  {columns.map((m) => (
                    <td key={m.key}>
                      {calculated(point, m.key) ? (
                        <span className="muted">Calculated, no run</span>
                      ) : (
                        quantity(r[m.key], m.unit)
                      )}
                    </td>
                  ))}
                  {pages && (
                    <td>
                      {r.run_id ? (
                        <Link
                          className="text-link"
                          to={"/runs/" + r.run_id}
                          state={{ from: figure }}
                        >
                          Open run <ArrowUpRight size={14} />
                        </Link>
                      ) : (
                        <span className="muted">Not stored here</span>
                      )}
                    </td>
                  )}
                  <td>
                    {r.command ? <Command value={r.command} /> : "Not recorded"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      )}
      {rows.length > shown && (
        <button onClick={() => setShown(rows.length)}>
          Show all {rows.length} runs
        </button>
      )}
    </>
  );
}
