/// <reference types="vite/client" />
import { describe, expect, it } from "vitest";
import {
  againstBaselines,
  type ChartInfo,
  chartPoints,
  drawnAsBars,
  drawnAsLine,
  type Look,
  offAxis,
  type Question,
  seriesLooks,
  type Study,
  rangeText,
  standing,
  typical,
  versions,
  wordedAs,
} from "./study";
import { markers, outline } from "./StudyCharts";

// The committed studies, as the page gets them: their looks depend on all of them.
const files = import.meta.glob<Study>(
  "../../experiments/results/*/study.json",
  { eager: true, import: "default" },
);
const [index] = Object.values(
  import.meta.glob<{ questions: Question[] }>(
    "../../experiments/results/index.json",
    { eager: true, import: "default" },
  ),
);
const studies = Object.values(files);

/** Groups of series of one chart that a reader cannot tell apart without their color. */
function alike(study: Study, chart: ChartInfo, looks: Record<string, Look>) {
  const points = chartPoints(study, chart);
  const keys = [...new Set(points.map((p) => p.series))];
  const named = points.some((p) => typeof p.x[chart.x] === "string");
  const groups = new Map<string, string[]>();
  for (const key of keys) {
    const { slot, variant, marker, stroke } = looks[key];
    const own = points.filter((p) => p.series === key);
    const line = drawnAsLine(study, chart, points, key);
    const single =
      own.every((p) => offAxis(study, chart, p)) ||
      (named && own.every((p) => p.x[chart.x] !== undefined));
    const look = !line
      ? // A bar stands at its own place and is told apart by its fill and its edge.
        `bar ${slot} ${variant ? `hollow ${outline(variant)}` : "filled"}`
      : single
        ? `point ${marker}`
        : `line ${marker} ${stroke}`;
    groups.set(look, [...(groups.get(look) ?? []), key]);
  }
  return [...groups.values()].filter((g) => g.length > 1);
}

describe("looks in the committed studies", () => {
  const looks = seriesLooks(studies, index.questions);
  const charts = studies.flatMap((study) =>
    study.charts
      .filter((chart) => chart.kind === "line")
      .flatMap(versions)
      .map((chart) => ({ study, chart, name: `${study.id} ${chart.id}` })),
  );
  it("finds the studies", () => {
    expect(charts.length).toBeGreaterThan(50);
    expect(charts.some((c) => !drawnAsBars(c.chart, c.study.points))).toBe(
      true,
    );
  });
  it.each(charts)("tells all series of $name apart", ({ study, chart }) => {
    expect(alike(study, chart, looks)).toEqual([]);
  });
  it("has a shape for every marker", () => {
    expect(new Set(markers).size).toBe(markers.length);
    for (const look of Object.values(looks))
      expect(markers[look.marker]).toBeDefined();
  });
});

describe("comparisons in the committed studies", () => {
  // The page says "higher" or "slower" from the unit and from which side is the better one.
  it.each(studies.map((study) => [study.id, study] as const))(
    "%s: the word fits the two values",
    (_, study) => {
      const baselines = study.series
        .filter((s) => s.role === "baseline")
        .map((s) => s.key);
      const bases = study.points.filter((p) => baselines.includes(p.series));
      const wrong = new Set<string>();
      for (const point of study.points)
        for (const base of bases.filter((b) =>
          Object.entries(b.x).every(([k, v]) => (point.x[k] ?? v) === v),
        ))
          for (const m of study.metrics) {
            const [found] = againstBaselines(study, point, m.key, [base]);
            const [own, other] = [typical(point, m.key), typical(base, m.key)];
            if (!found || own === null || other === null) continue;
            const words = rangeText(found.ratios, wordedAs(m));
            const [more, less] =
              m.unit === "s" ? ["slower", "faster"] : ["higher", "lower"];
            const expected =
              standing(found.ratio) === 0
                ? "about the same"
                : own > other
                  ? more
                  : less;
            if (!words.includes(expected))
              wrong.add(`${m.key}: ${own} against ${other} is "${words}"`);
          }
      expect([...wrong]).toEqual([]);
    },
  );
});
