/// <reference types="vite/client" />
import { describe, expect, it } from "vitest";
import {
  type ChartInfo,
  chartPoints,
  drawnAsBars,
  drawnAsLine,
  type Look,
  offAxis,
  type Question,
  seriesLooks,
  type Study,
  versions,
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
