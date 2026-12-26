"""Read-only access to study results: many runs summarized as answers, charts and points.

Nothing is computed for display here. Files are checked against the run values they carry,
and disagreements are reported next to the data instead of being repaired.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..analysis.metrics import nearest_rank

ENVIRONMENT_VARIABLE = "HETEROSIM_STUDIES_DIR"
Outcome = Literal["favourable", "unfavourable", "mixed", "open"]
Status = Literal["example", "pilot", "final"]
Scale = Literal["log", "linear", "category"]
Coordinate = dict[str, float | int | str]
PART_FIGURES = ("memory", "bandwidth", "compute")


class Entry(BaseModel):
    # Producers may add fields; the ones the pages rely on are declared and checked.
    model_config = ConfigDict(extra="allow")


class Variable(Entry):
    key: str
    label: str
    unit: str = ""
    definition: str | None = None
    # How a setting reads in a sentence, "{value} computers in the chain", and words for
    # text values that take the place of {value}.
    phrase: str | None = None
    values: dict[str, str] | None = None
    order: list[str] | None = None  # Of the rows of dots, if not that of the points.


class Metric(Variable):
    better: Literal["lower", "higher"]


class Source(Entry):
    title: str
    # Shown as a link, so nothing that a browser would run.
    url: str = Field(pattern=r"^https?://")
    # How far it can be trusted, for example "one user's measurement".
    note: str | None = None


class SeriesInfo(Entry):
    key: str
    label: str
    role: Literal["candidate", "baseline", "control", "reference"]
    baseline_id: str | None = None
    # Key of a series in any study that stands for the same devices and gets the same color;
    # inside one chart the two differ by the pattern of their lines.
    like: str | None = None
    # The baseline this series is compared with first, instead of the primary one of the study.
    compare_with: str | None = None
    definition: str | None = None
    # Draws the line dashed, to tell two settings of the same devices apart.
    dashed: bool = False
    # Keys in devices.json of the devices that the runs of this series use.
    devices: list[str] | None = None
    # Why its settings are a guess, for example because no program is known that works this way.
    assumed: str | None = None
    # The mark for it instead of "assumed", such as "not tried here"; `assumed` is the reason.
    assumed_short: str | None = Field(default=None, min_length=1)
    # What was run, if its points are runs of a real program instead of simulated ones.
    measured: str | None = Field(default=None, min_length=1)
    # Published pages about this way of working, such as a test of its program.
    sources: list[Source] = Field(default_factory=list)


class Limit(Entry):
    metric: str
    max: float | None = None
    min: float | None = None


class Threshold(Entry):
    id: str
    label: str
    limits: list[Limit]


# Worked out from a public benchmark of that device, its maker's specification, or neither.
Basis = Literal["benchmark", "specification", "assumed"]


class Fact(Entry):
    label: str
    value: str | float | int
    unit: str | None = None
    basis: Basis | None = None
    sources: list[str] = Field(default_factory=list)
    note: str | None = None


class Interval(Entry):
    statistic: str
    level: float
    # Null when the sample is too small to bound this side.
    low: float | None
    high: float | None
    method: str | None = None


class Summary(Entry):
    n: int = Field(ge=0)
    mean: float | None = None
    p05: float | None = None
    p50: float | None = None
    p95: float | None = None
    min: float | None = None
    max: float | None = None
    ci: list[Interval] | None = None


class RunReference(Entry):
    seed: int | None = None
    run_dir: str | None = None
    status: str
    command: str | None = None
    failure_reason: str | None = None
    run_id: str | None = None


class Variant(Entry):
    """The same setting with other figures for the devices or for the link."""

    key: Literal["slower_devices", "link_low", "link_high", "link_low_slower"]
    # What differs, if it is not what the key says: in a sentence, and in a table.
    words: str | None = Field(default=None, min_length=1)
    name: str | None = Field(default=None, min_length=1)
    metrics: dict[str, Summary | None]
    runs: list[RunReference] = Field(default_factory=list)
    basis: Literal["calculated"] | None = None
    composed: str | None = Field(default=None, min_length=1)
    note: str | None = None


class OtherSetting(Entry):
    """The same point with a choice that the point itself made otherwise."""

    label: str = Field(min_length=1)
    metrics: dict[str, Summary | None]
    runs: list[RunReference] = Field(default_factory=list)
    basis: Literal["calculated"] | None = None
    composed: str | None = Field(default=None, min_length=1)
    note: str | None = None


class Load(Entry):
    """How the requests were grouped: so many batches at once, each of this size."""

    batch_size: int = Field(ge=1)
    requests_in_flight: int = Field(ge=1)


class Point(Entry):
    series: str
    x: Coordinate
    n_runs: int = Field(ge=0)
    n_success: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    stochastic: bool
    metrics: dict[str, Summary | None]
    breakdown: dict[str, float | None] | None = None
    runs: list[RunReference]
    # The same setting on devices as slow as published runs; its metrics end in "_slow".
    slow_runs: list[RunReference] | None = None
    # What keeps the setting from being faster: keys of the study's limiters.
    limited_by: str | None = None
    limited_by_slow: str | None = None
    # Figures from a publication or worked out with a formula have no run.
    basis: Literal["published", "calculated"] | None = None
    # How the values were put together, if the runs of this point are parts of one result.
    composed: str | None = Field(default=None, min_length=1)
    note: str | None = None
    # Runs state their own load; a calculated point has none.
    load: Load | None = None
    also: list[Variant] = Field(default_factory=list)
    # Which end of an assumed range the main value stands for. The page then puts the range first.
    main_name: str | None = Field(default=None, min_length=1)
    # The name of a choice made for this point, such as how its requests were grouped, and
    # the same point with the other choices.
    setting_name: str | None = Field(default=None, min_length=1)
    other_settings: list[OtherSetting] = Field(default_factory=list)

    @property
    def all_runs(self):
        parts = (*self.also, *self.other_settings)
        return [*self.runs, *(self.slow_runs or ()), *(r for v in parts for r in v.runs)]


class Gap(Entry):
    """A setting without a point, and why: it cannot exist, or nobody simulated it."""

    series: str
    x: Coordinate
    why: Literal["impossible", "not_run"]
    words: str | None = None
    reason: str = Field(min_length=1)
    # The best share that was reached where a higher one is needed.
    reached: float | None = Field(default=None, ge=0, le=1)
    needed: float | None = Field(default=None, ge=0, le=1)
    # False if the setting has no meaning here, which is no failure.
    applies: bool | None = None


class Prediction(Entry):
    series: str
    metric: str
    x: Coordinate
    value: float | None
    source: str | None = None
    label: str | None = None
    formula_ref: str | None = None


class Component(Entry):
    key: str
    label: str
    definition: str | None = None


class ReferenceLine(Entry):
    """A value of a charted metric that has a meaning of its own, such as a ratio of 1."""

    y: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    x: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    label: str
    note: str | None = None
    sources: list[str] = Field(default_factory=list)  # Keys of the sources in devices.json.
    above: str | None = None  # What it means to lie on that side.
    below: str | None = None


class SlowMetrics(Entry):
    x: str
    metric: str


class MapGrid(Entry):
    """Tokens per second for each user, one row for each rate and one column for each delay."""

    x: list[float] = Field(min_length=2)  # Delay of a message in seconds, rising.
    y: list[float] = Field(min_length=2)  # Byte per second, rising.
    layers: list[list[float | None]]
    tensor: list[list[float | None]]


class MapBoundary(Entry):
    key: str
    threshold: float | None = None
    # Several lines, or none if it lies outside the map.
    points: list[list[tuple[float, float]]]


class MapPoint(Entry):
    link: str  # A key in links.json.
    x: float = Field(gt=0)
    # Where the delay comes from; without it the page does not say.
    x_basis: Literal["measured", "derived", "assumed"] | None = None
    y: float = Field(gt=0)
    layers: float | None
    tensor: float | None
    # The programs of today are slower there than the map assumes, so the other way is faster.
    wrong_colour: bool = False


class LinkMap(Entry):
    """What two ways to share a model reach over any link, calculated and not simulated."""

    devices: str
    users: int = Field(gt=0)
    basis: Literal["calculated"]
    command: str
    assumptions: str
    # What a reader must know about this group, for example that no such program exists.
    note: str | None = None
    grid: MapGrid
    boundaries: list[MapBoundary] = Field(default_factory=list)
    points: list[MapPoint] = Field(default_factory=list)


class Choice(Entry):
    """One of the settings a reader can switch a chart to, with a title of its own."""

    where: Coordinate = Field(min_length=1)
    title: str | None = None
    reading: str | None = None
    series: list[str] | None = None
    missing: str | None = Field(default=None, min_length=1)  # Why there is nothing to show.


class RangeInfo(Entry):
    """Two series that are the ends of one bar in each row of a chart."""

    start: str
    end: str
    label: str = Field(min_length=1)


class ChartInfo(Entry):
    id: str
    title: str
    reading: str | None = None
    kind: Literal["line", "breakdown", "heatmap", "ranking", "tradeoff", "map"]
    metric: str | None = None
    mark: str | None = None  # A second time, marked on the bars of a breakdown.
    sort: Literal["series", "value"] | None = None  # The order of the bars of a breakdown.
    x: str = ""  # A variable, but a metric in a tradeoff; a map has none.
    # A map has one for each group of computers and number of users. Its two series are those
    # for "layers" and for "tensor", in this order.
    maps: list[LinkMap] = Field(default_factory=list)
    y: str | None = None
    curves: str | None = None  # The variable whose values are the curves of a tradeoff.
    slow: SlowMetrics | None = None  # The two metrics of a tradeoff on slower devices.
    where: Coordinate = Field(default_factory=dict)
    choose: list[Choice] = Field(default_factory=list)  # The first one is shown at first.
    series: list[str] | None = None
    x_scale: Scale = "linear"
    y_scale: Literal["log", "linear"] = "linear"
    reference_lines: list[ReferenceLine] = Field(default_factory=list)
    range: RangeInfo | None = None


class HardwareBasis(Entry):
    """Where the device figures of a study come from, if they stand for real products."""

    kind: Literal["public_benchmarks"]
    note: str
    devices: list[str] = Field(default_factory=list)


class OwnSimulation(Entry):
    """Names the method if the runs of a study do not come from the engine of this project."""

    name: str = Field(min_length=1)
    note: str = Field(min_length=1)


class Study(Entry):
    schema_version: Literal[1]
    id: str
    title: str
    question: str
    question_ids: list[str] = Field(default_factory=list)
    status: Status
    status_note: str | None = None
    synthetic_hardware: bool
    synthetic_note: str | None = None
    hardware_basis: HardwareBasis | None = None
    # Keys in links.json of the links between the computers that the runs use.
    links: list[str] = Field(default_factory=list)
    sample_unit: str | None = None
    simulation: OwnSimulation | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    variables: list[Variable]
    metrics: list[Metric]
    series: list[SeriesInfo]
    # The baseline that every chart of this study compares with first.
    primary_baseline: str | None = None
    thresholds: list[Threshold] = Field(default_factory=list)
    threshold_statistic: str = "p95"
    fixed: list[Fact] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    charts: list[ChartInfo] = Field(default_factory=list)
    breakdown_components: list[Component] = Field(default_factory=list)
    breakdown_of: str | None = None
    limiters: list[Component] = Field(default_factory=list)
    limiters_basis: Literal["simulation", "calculation"] | None = None
    points: list[Point]
    gaps: list[Gap] = Field(default_factory=list)
    predictions: list[Prediction] = Field(default_factory=list)


class Evidence(Entry):
    study: str
    chart: str | None = None
    # Shown open under the answer; the rest is listed as more evidence.
    main: bool = False


class Explanation(Entry):
    """Why the answer is what it is, in plain words; no formulas."""

    text: str
    # A calculation has no runs behind it and a program of ours was not simulated, which the
    # page has to say.
    basis: Literal["simulation", "calculation", "program"]


class Question(Entry):
    id: str
    label: str
    # A heading over this question and the ones after it that name the same group.
    group: str | None = None
    question: str
    answer: str | None = None
    outcome: Outcome = "open"
    confidence: Literal["high", "medium", "low", "none"] = "none"
    confidence_note: str | None = None
    explanations: list[Explanation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class Term(Entry):
    term: str
    name: str | None = None
    definition: str
    # Where the word has this meaning, if not on the whole page.
    questions: list[str] | None = None


class StudyIndex(Entry):
    schema_version: Literal[1]
    status: Status
    question: str
    answer: str | None = None
    outcome: Outcome = "open"
    synthetic_note: str | None = None
    questions: list[Question] = Field(default_factory=list)
    glossary: list[Term] = Field(default_factory=list)


class Figure(Entry):
    value: float
    unit: str
    basis: Basis
    sources: list[str] = Field(default_factory=list)
    note: str | None = None
    # What the maker states, in the same unit, if the simulation uses another value.
    nominal: float | None = None


class NamedFigure(Figure):
    label: str


class DevicePart(Entry):
    label: str
    memory: Figure | None = None
    bandwidth: Figure | None = None
    compute: Figure | None = None


class Device(Entry):
    key: str
    name: str
    parts: list[DevicePart]
    other: list[NamedFigure] = Field(default_factory=list)


class Check(Entry):
    """A published measurement beside the simulation of the same setup."""

    devices: list[str]
    setup: str
    model: str
    metric: str
    unit: str
    measured: float = Field(gt=0)
    simulated: float
    # Such a pair agrees because the device figures were chosen to make it agree.
    used_for_calibration: bool
    sources: list[str] = Field(min_length=1)
    note: str | None = None
    run_dir: str | None = None
    command: str | None = None
    run_id: str | None = None


class DeviceFile(Entry):
    schema_version: Literal[1]
    accessed: str | None = None
    sources: dict[str, Source]
    devices: list[Device]
    checks: list[Check] = Field(default_factory=list)
    # How the checks relate to other tests of the simulation that the texts mention.
    checks_note: str | None = None


class LinkOrigin(Entry):
    # Published as such, worked out from published measurements, stated by the maker, or none.
    basis: Literal["measured", "derived", "specification", "assumed"] | None = None
    sources: list[str] = Field(default_factory=list)
    note: str | None = None
    date: str | None = None


class LinkFigure(LinkOrigin):
    # Without a value nothing was found, and the note says so.
    value: float | None
    low: float | None = None
    high: float | None = None
    unit: str


class ProgramDelay(LinkFigure):
    program: str
    machines: str | None = None
    # A measurement with the program holds the delay of the link too, so they are not added.
    includes_wire: bool


class Duplex(LinkOrigin):
    value: Literal["full", "shared"] | None


class Medium(LinkOrigin):
    value: Literal["port", "cable", "air"] | None


class Copies(LinkOrigin):
    value: Literal["direct", "staged"] | None


class DelaySpread(LinkOrigin):
    """How the delay varies from message to message; without a law it is constant."""

    value: dict[str, float | str | None] | None


class MostComputers(LinkOrigin):
    value: int | None


class LinkValues(Entry):
    """The same parameters for every kind of link."""

    wire_delay_s: LinkFigure
    software_delay_s: list[ProgramDelay]
    rate_send_Bps: LinkFigure
    rate_receive_Bps: LinkFigure
    duplex: Duplex
    medium: Medium
    copies: Copies
    delay_spread: DelaySpread
    most_computers: MostComputers


class LinkInfo(Entry):
    key: str
    name: str
    short_name: str
    group: str
    note: str | None = None
    values: LinkValues


class LinkFile(Entry):
    schema_version: Literal[1]
    accessed: str | None = None
    sources: dict[str, Source]
    # From slow to fast; the pages keep this order.
    links: list[LinkInfo]


class StudyProblem(BaseModel):
    file: str
    message: str


class StudyCatalogResponse(BaseModel):
    directory: str
    index: StudyIndex | None
    devices: DeviceFile | None
    links: LinkFile | None
    studies: list[str]
    problems: list[StudyProblem]


class StudyResponse(BaseModel):
    study: Study
    warnings: list[str]


def studies_directory(custom=None):
    chosen = custom or os.environ.get(ENVIRONMENT_VARIABLE)
    if chosen:
        return Path(chosen).resolve()
    repository = Path(__file__).resolve().parents[3]
    base = repository if (repository / "pyproject.toml").is_file() else Path.cwd()
    return base / "experiments" / "results"


def explain(error):
    if isinstance(error, ValidationError):
        shown = [
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
            for e in error.errors(include_context=False, include_input=False)
        ]
        extra = len(shown) - 5
        return "; ".join(shown[:5]) + (f"; and {extra} more" if extra > 0 else "")
    return str(error)


def describe(point):
    where = ", ".join(f"{key}={value}" for key, value in point.x.items())
    return f"{point.series} ({where})" if where else point.series


def close(a, b):
    # Published values may be rounded; anything beyond 0.1% is a real disagreement.
    return math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-12)


def versions(chart):
    """The chart itself, or one for each setting that a reader can switch it to."""
    return [
        chart.model_copy(
            update={
                **{k: v for k in ("title", "reading", "series") if (v := getattr(choice, k))},
                "where": {**chart.where, **choice.where},
                "choose": [],
            }
        )
        for choice in chart.choose
    ] or [chart]


def check_references(study):
    """Every key a page would look up has to be declared."""
    variables = {v.key for v in study.variables}
    metrics = {m.key for m in study.metrics}
    series = {s.key for s in study.series}
    components = {c.key for c in study.breakdown_components}
    limiters = {c.key for c in study.limiters}
    unknown = []

    def need(kind, key, known, where):
        if key not in known:
            unknown.append(f"{where} refers to undeclared {kind} '{key}'")

    for chart in study.charts:
        where = f"Chart '{chart.id}'"
        if chart.kind == "map":
            for key in chart.series or ():
                need("series", key, series, where)
            continue
        if chart.kind == "tradeoff":
            need("metric", chart.x, metrics, where)
            for key in (chart.slow.x, chart.slow.metric) if chart.slow else ():
                need("metric", key, metrics, where)
            if chart.curves:
                need("variable", chart.curves, variables, where)
        else:
            need("variable", chart.x, variables, where)
        if chart.kind == "heatmap":
            need("variable", chart.y, variables, where)
        if chart.kind != "breakdown":
            need("metric", chart.metric, metrics, where)
        if chart.mark:
            need("metric", chart.mark, metrics, where)
        for version in versions(chart):
            for key in version.where:
                need("variable", key, variables, where)
            for key in version.series or ():
                need("series", key, series, where)
    baselines = {s.key for s in study.series if s.role == "baseline"}
    if study.primary_baseline is not None:
        need("baseline", study.primary_baseline, baselines, "The primary baseline")
    for s in study.series:
        if s.assumed_short and not s.assumed:
            unknown.append(f"Series '{s.key}': 'assumed_short' without its reason in 'assumed'")
        if s.compare_with is not None:
            need("baseline", s.compare_with, baselines, f"Series '{s.key}'")
    for threshold in study.thresholds:
        for limit in threshold.limits:
            need("metric", limit.metric, metrics, f"Threshold '{threshold.id}'")
    for row in (*study.points, *study.gaps, *study.predictions):
        where = f"{'Gap' if isinstance(row, Gap) else 'Point'} {describe(row)}"
        need("series", row.series, series, where)
        for key in row.x:
            need("variable", key, variables, where)
    for point in study.points:
        parts = (point, *point.also, *point.other_settings)
        for key in dict.fromkeys(k for part in parts for k in part.metrics):
            need("metric", key, metrics, f"Point {describe(point)}")
        for key in filter(None, (point.limited_by, point.limited_by_slow)):
            need("limiter", key, limiters, f"Point {describe(point)}")
        for key in point.breakdown or ():
            need("breakdown component", key, components, f"Point {describe(point)}")
    return list(dict.fromkeys(unknown))


def check_maps(chart):
    """A map without its two series, or with rows and columns that do not fit its axes."""
    where = f"Chart '{chart.id}'"
    found = [] if chart.maps else [f"{where} has no map"]
    if len(chart.series or ()) != 2:
        found.append(f"{where} needs two series, for 'layers' and for 'tensor'")
    for area in chart.maps:
        grid, name = area.grid, f"{where}, {area.devices} with {area.users} users"
        for key in ("layers", "tensor"):
            rows = getattr(grid, key)
            if len(rows) != len(grid.y) or any(len(row) != len(grid.x) for row in rows):
                found.append(f"{name}: '{key}' does not fit the axes")
        if any(axis != sorted(set(axis)) or axis[0] <= 0 for axis in (grid.x, grid.y)):
            found.append(f"{name}: the axes have to rise from a value above zero")
    return found


def check_choices(study):
    """A reader has to be able to reach every setting, and to find something there."""
    found = []
    for chart in study.charts:
        if not chart.choose:
            continue
        name, settings = f"Chart '{chart.id}'", [c.where for c in chart.choose]
        if chart.kind not in ("line", "breakdown"):
            found.append(f"{name} is no line chart and no breakdown, so its choices are not used")
        if any(set(s) != set(settings[0]) for s in settings):
            found.append(f"{name}: every choice has to name the same variables")
        if any(s in settings[:i] for i, s in enumerate(settings)):
            found.append(f"{name} offers the same choice twice")
        for choice, version in zip(chart.choose, versions(chart), strict=True):
            shown = any(
                all(p.x.get(k, v) == v for k, v in version.where.items())
                and (not version.series or p.series in version.series)
                for p in study.points
            )
            where = ", ".join(f"{k}={v}" for k, v in version.where.items())
            if not shown and not choice.missing:
                found.append(f"{name}: no point and no reason for the choice {where}")
            elif shown and choice.missing:
                found.append(f"{name}: the choice {where} is called missing but has points")
    return found


def check_charts(study):
    """A chart position may hold only one point per series, or one would hide the other."""
    found = check_choices(study)
    for chart in (version for c in study.charts for version in versions(c)):
        if chart.kind == "map":
            found += check_maps(chart)
            continue
        if chart.reference_lines and chart.kind not in ("line", "tradeoff"):
            found.append(
                f"Chart '{chart.id}' is no line chart, so its reference lines are not shown"
            )
        for line in chart.reference_lines:
            given = [line.x, line.y] if chart.kind == "tradeoff" else [line.y]
            if sum(v is not None for v in given) != 1:
                found.append(
                    f"Chart '{chart.id}': the reference line '{line.label}' needs one position"
                )
        if chart.range:
            ends = (chart.range.start, chart.range.end)
            own = [s.key for s in study.series if not chart.series or s.key in chart.series]
            if chart.kind != "line" or ends[0] == ends[1] or not set(ends) <= set(own):
                found.append(f"Chart '{chart.id}': its range needs two series of a line chart")
        if (chart.curves or chart.slow) and chart.kind != "tradeoff":
            found.append(f"Chart '{chart.id}' is no tradeoff, so its curves are not used")
        if chart.mark and chart.kind != "breakdown":
            found.append(f"Chart '{chart.id}' is no breakdown, so its mark is not shown")
        if chart.sort and chart.kind != "breakdown":
            found.append(f"Chart '{chart.id}' is no breakdown, so its sort is not used")
        axes = [a for a in (chart.x, chart.y if chart.kind == "heatmap" else None) if a]
        if chart.kind == "ranking":
            axes = []  # One bar for each series.
        if chart.kind == "tradeoff":
            axes = [v.key for v in study.variables]  # Every setting is a point of its own.
        seen = set()
        for point in study.points:
            fixed = all(point.x.get(k, v) == v for k, v in chart.where.items())
            if not fixed or chart.series and point.series not in chart.series:
                continue
            if chart.kind == "tradeoff" and point.stochastic:
                found.append(f"Chart '{chart.id}' is a tradeoff, which hides how far runs vary")
                break
            if chart.kind == "ranking" and point.stochastic:
                found.append(f"Chart '{chart.id}' is a ranking, which hides how far runs vary")
                break
            position = (point.series, *(point.x.get(a) for a in axes))
            if position in seen:
                found.append(
                    f"Chart '{chart.id}' has several points at the same place, "
                    f"for example {describe(point)}; fix the other variables in 'where'"
                )
                break
            seen.add(position)
    return found


def check_gaps(study):
    """A setting that is said to have no value must not have one, and its words must fit."""
    return (
        [
            f"Gap {describe(gap)}: there is a point at the same place"
            for gap in study.gaps
            if any(p.series == gap.series and p.x == gap.x for p in study.points)
        ]
        + [
            f"Gap {describe(gap)}: its words have {len(gap.words)} letters, a phone has room for 24"
            for gap in study.gaps
            if gap.words and len(gap.words) > 24
        ]
        + [
            f"Gap {describe(gap)}: 'reached' and 'needed' belong together, and less is reached"
            for gap in study.gaps
            if (gap.reached is None) != (gap.needed is None)
            or (gap.reached is not None and gap.reached >= gap.needed)
        ]
    )


def check_breakdown(study, point):
    summary = point.metrics.get("tpot_s")
    parts = [v for v in (point.breakdown or {}).values() if v is not None]
    total = getattr(summary, study.breakdown_of or "", None)
    if not parts or not isinstance(total, (int, float)):
        return []
    if math.isclose(sum(parts), total, rel_tol=0.01):
        return []
    return [f"{describe(point)}: breakdown adds up to {sum(parts):g}, not to TPOT {total:g}"]


def check_variants(point, better):
    """The other values of a point follow the same rules as the point itself."""
    name, found = describe(point), []
    others = [
        *((v.key, v) for v in point.also),
        *((v.label, v) for v in point.other_settings),
    ]
    keys = [key for key, _ in others]
    if len(set(keys)) != len(keys) or point.setting_name in keys:
        found.append(f"{name}: the same other value is given twice")
    for variant in point.also:
        if (variant.words is None) != (variant.name is None):
            found.append(f"{name}, {variant.key}: 'words' and 'name' belong together")
    if point.main_name and not point.also:
        found.append(f"{name}: 'main_name' without other values")
    if point.other_settings and not point.setting_name:
        found.append(f"{name}: has other settings but does not name its own")
    for key, variant in others:
        done = sum(run.status == "SUCCESS" for run in variant.runs)
        if not variant.runs and not variant.basis:
            found.append(f"{name}, {key}: neither runs nor a calculation")
        alone = Point(
            series=point.series,
            x=point.x,
            n_runs=len(variant.runs),
            n_success=done,
            n_failed=len(variant.runs) - done,
            stochastic=point.stochastic,
            metrics=variant.metrics,
            runs=variant.runs,
            basis=variant.basis,
            composed=variant.composed,
        )
        found += [f"{message} ({key})" for message in check_point(alone, better)]
    return found


def check_point(point, better=None):
    """Compare the published summary with the individual runs listed beside it."""
    name, found = describe(point), []
    if point.basis and (point.runs or point.slow_runs):
        found.append(f"{name}: called {point.basis} but lists runs")
    succeeded = [r for r in point.runs if r.status == "SUCCESS"]
    if point.n_success + point.n_failed != point.n_runs:
        found.append(f"{name}: successful and failed runs do not add up to {point.n_runs}")
    if len(point.runs) != point.n_runs:
        found.append(f"{name}: {point.n_runs} runs declared but {len(point.runs)} listed")
    elif len(succeeded) != point.n_success:
        found.append(
            f"{name}: {point.n_success} successes declared but {len(succeeded)} runs succeeded"
        )
    if point.composed:
        if point.n_runs < 2 or point.stochastic:
            found.append(f"{name}: put together from runs, but not from several without chance")
        return found  # Each run holds only a part of the values.
    if not point.stochastic and point.n_runs > 1:
        found.append(f"{name}: marked deterministic but lists {point.n_runs} runs")
    for key, summary in point.metrics.items():
        runs, planned = succeeded, point.n_runs
        if key.endswith("_slow") and point.slow_runs is not None:
            runs = [r for r in point.slow_runs if r.status == "SUCCESS"]
            planned = len(point.slow_runs)
        values = [getattr(run, key, None) for run in runs]
        if summary is None or not all(isinstance(v, (int, float)) for v in values):
            continue
        if key.startswith("within_"):
            # A share of all planned runs; one that did not finish is a miss.
            met = sum(1 for v in values if v)
            share = {"n": point.n_runs, "mean": met / point.n_runs} if point.n_runs else {}
            for statistic, value in share.items():
                published = getattr(summary, statistic)
                if published is not None and not close(published, value):
                    found.append(
                        f"{name}: {key} {statistic} is {published:g} but its runs give {value:g}"
                    )
            continue
        if not values:
            continue
        expected = {
            "n": len(values),
            "mean": math.fsum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "p05": nearest_rank(values, 0.05),
            "p50": nearest_rank(values, 0.5),
            "p95": nearest_rank(values, 0.95),
        }
        for most in summary.ci or ():
            if most.statistic != "runs":
                continue
            low = -math.inf if most.low is None else most.low
            high = math.inf if most.high is None else most.high
            inside = sum(low <= v <= high or close(v, low) or close(v, high) for v in values)
            # Ways to find a percentile differ by a run at each end.
            if inside + 2 < most.level * len(values):
                found.append(
                    f"{name}: {key} should have {most.level:.0%} of its runs between "
                    f"{low:g} and {high:g} but has {inside} of {len(values)}"
                )
        # Percentiles may also rank the unfinished runs, as worse than every finished one.
        worst = -math.inf if (better or {}).get(key) == "higher" else math.inf
        ranked = values + [worst] * (planned - len(values))
        for statistic, value in expected.items():
            published = getattr(summary, statistic)
            allowed = [value]
            if statistic.startswith("p"):
                allowed.append(nearest_rank(ranked, int(statistic[1:]) / 100))
            if published is not None and not any(close(published, v) for v in allowed):
                found.append(
                    f"{name}: {key} {statistic} is {published:g} but its runs give {value:g}"
                )
    return found


def check_devices(file):
    """Figures without the origin they claim, and names that lead nowhere."""
    found, known = [], {d.key for d in file.devices}
    figures = [
        (f"{device.key}, {name}", figure)
        for device in file.devices
        for name, figure in [
            *((f"{p.label} {k}", getattr(p, k)) for p in device.parts for k in PART_FIGURES),
            *((o.label, o) for o in device.other),
        ]
        if figure is not None
    ]
    for name, figure in figures:
        if figure.basis == "assumed" and not figure.note:
            found.append(f"{name}: assumed without a reason")
        if figure.basis != "assumed" and not figure.sources:
            found.append(f"{name}: no source for a {figure.basis} figure")
    checks = [(f"check of {c.setup}", c) for c in file.checks]
    for name, entry in figures + checks:
        found += [f"{name}: unknown source '{s}'" for s in entry.sources if s not in file.sources]
    for name, check in checks:
        found += [f"{name}: unknown device '{d}'" for d in check.devices if d not in known]
    return found


def check_links(file):
    """Values without the origin they claim, and ranges that leave out the value."""
    found = []
    for link in file.links:
        for key in LinkValues.model_fields:
            entry = getattr(link.values, key)
            for value in entry if isinstance(entry, list) else [entry]:
                name = f"{link.key}, {key}"
                if isinstance(value, ProgramDelay):
                    name += f" of {value.program}"
                if value.value is None:
                    if not value.note:
                        found.append(f"{name}: no value and no reason")
                elif value.basis is None:
                    found.append(f"{name}: does not say where the value comes from")
                elif value.basis == "assumed" and not value.note:
                    found.append(f"{name}: assumed without a reason")
                elif value.basis != "assumed" and not value.sources:
                    found.append(f"{name}: no source for a {value.basis} value")
                found += [
                    f"{name}: unknown source '{s}'" for s in value.sources if s not in file.sources
                ]
                if isinstance(value, LinkFigure):
                    ends = [v for v in (value.low, value.value, value.high) if v is not None]
                    if ends != sorted(ends):
                        found.append(f"{name}: the value lies outside its range")
    keys = [link.key for link in file.links]
    found += [
        f"the link '{k}' is listed twice" for k in sorted({k for k in keys if keys.count(k) > 1})
    ]
    return found


class StudyStore:
    def __init__(self, directory, runs):
        self.root, self.runs = Path(directory).resolve(), runs
        self.parsed = {}

    def paths(self):
        if not self.root.is_dir():
            return {}
        return {
            p.parent.name: p
            for p in sorted(self.root.glob("*/study.json"))
            if p.resolve().is_relative_to(self.root)
        }

    def catalog(self):
        index, problems = None, []
        path = self.root / "index.json"
        if path.is_file():
            try:
                index = StudyIndex.model_validate_json(path.read_text())
            except (ValueError, OSError) as error:
                problems.append(StudyProblem(file=path.name, message=explain(error)))
        devices, path = None, self.root / "devices.json"
        if path.is_file():
            try:
                devices = DeviceFile.model_validate_json(path.read_text())
            except (ValueError, OSError) as error:
                problems.append(StudyProblem(file=path.name, message=explain(error)))
        if devices:
            problems += [
                StudyProblem(file=path.name, message=message) for message in check_devices(devices)
            ]
            for check in devices.checks:
                check.run_id = self.runs.locate(check.run_dir)
        links, path = None, self.root / "links.json"
        if path.is_file():
            try:
                links = LinkFile.model_validate_json(path.read_text())
            except (ValueError, OSError) as error:
                problems.append(StudyProblem(file=path.name, message=explain(error)))
        if links:
            problems += [
                StudyProblem(file=path.name, message=message) for message in check_links(links)
            ]
        return StudyCatalogResponse(
            directory=str(self.root),
            index=index,
            devices=devices,
            links=links,
            studies=list(self.paths()),
            problems=problems,
        )

    def device_file(self):
        path = self.root / "devices.json"
        try:
            return DeviceFile.model_validate_json(path.read_text())
        except (ValueError, OSError):
            return None  # The catalog reports what is wrong with the file.

    def link_keys(self):
        try:
            file = LinkFile.model_validate_json((self.root / "links.json").read_text())
        except (ValueError, OSError):
            return set()  # The catalog reports what is wrong with the file.
        return {link.key for link in file.links}

    def read(self, sid, path):
        stamp = path.stat().st_mtime_ns, path.stat().st_size
        if sid not in self.parsed or self.parsed[sid][0] != stamp:
            self.parsed[sid] = stamp, Study.model_validate(json.loads(path.read_text()))
        return self.parsed[sid][1]

    def places(self):
        """Where each run stands in a study, by its directory below the runs directory."""
        found = {}
        for sid, path in self.paths().items():
            try:
                study = self.read(sid, path)
            except (ValueError, OSError):
                continue  # The results page reports unreadable studies.
            series = {s.key: s.label for s in study.series}
            variables = {v.key: v for v in study.variables}
            for index, point in enumerate(study.points):
                where = [
                    {
                        "label": variables[key].label if key in variables else key,
                        "value": value,
                        "unit": variables[key].unit if key in variables else None,
                    }
                    for key, value in point.x.items()
                ]
                slower = point.slow_runs or ()
                for run in point.all_runs:
                    if run.run_dir in found and found[run.run_dir]["id"] == sid:
                        # A run that serves several points is not described by where they differ.
                        place = found[run.run_dir]
                        place["where"] = [w for w in place["where"] if w in where]
                    elif run.run_dir:
                        # Equal machines that work apart: one was simulated, the study counts all.
                        machines = getattr(run, "devices_apart", None)
                        variant = next(
                            (v for v in point.also if any(run is r for r in v.runs)), None
                        )
                        found.setdefault(
                            run.run_dir,
                            {
                                "id": sid,
                                "title": study.title,
                                "status": study.status,
                                "point": index,
                                "series": series.get(point.series, point.series),
                                "where": where,
                                "seed": run.seed,
                                "hardware_note": study.hardware_basis.note
                                if study.hardware_basis
                                else None,
                                "machines": machines if machines and machines > 1 else None,
                                "slow": any(run is r for r in slower),
                                "variant": variant.key if variant else None,
                                "variant_words": variant.words if variant else None,
                                "setting": next(
                                    (
                                        o.label
                                        for o in point.other_settings
                                        if any(run is r for r in o.runs)
                                    ),
                                    point.setting_name,
                                ),
                            },
                        )
        return found

    def study(self, sid):
        paths = self.paths()
        if sid not in paths:
            raise KeyError(f"Unknown study: {sid}")
        study = self.read(sid, paths[sid])
        warnings = check_references(study) + check_charts(study) + check_gaps(study)
        if study.id != sid:
            warnings.append(f"The file declares id '{study.id}' but is stored as '{sid}'")
        basis = study.hardware_basis
        if study.synthetic_hardware == bool(basis):
            warnings.append(
                "The study has real products as hardware but calls it synthetic"
                if basis
                else "The study does not say where its hardware figures come from"
            )
        file = self.device_file()
        sources = {s for c in study.charts for line in c.reference_lines for s in line.sources}
        lost = sorted(sources - set(file.sources if file else ()))
        if lost:
            warnings.append(f"devices.json has no source: {', '.join(lost)}")
        if basis:
            known = {d.key for d in file.devices} if file else set()
            lost = [f"'{d}'" for d in basis.devices if d not in known]
            if lost:
                warnings.append(f"devices.json does not describe: {', '.join(lost)}")
        named = {d for s in study.series for d in s.devices or ()}
        lost = sorted(named - set(basis.devices if basis else ()))
        if lost:
            warnings.append(f"Series name devices outside the hardware basis: {', '.join(lost)}")
        placed = [p.link for c in study.charts for area in c.maps for p in area.points]
        known = self.link_keys() if study.links or placed else set()
        lost = [f"'{k}'" for k in dict.fromkeys([*study.links, *placed]) if k not in known]
        if lost:
            warnings.append(f"links.json does not describe: {', '.join(lost)}")
        better = {m.key: m.better for m in study.metrics}
        for point in study.points:
            warnings += check_point(point, better) + check_breakdown(study, point)
            warnings += check_variants(point, better)
            for run in point.all_runs:
                # A producer cannot supply this link: it depends on what is stored here.
                run.run_id = self.runs.locate(run.run_dir)
        return StudyResponse(study=study, warnings=warnings)
