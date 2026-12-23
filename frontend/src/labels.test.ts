import { describe, expect, it } from "vitest";
import { placeLabel, type Rect } from "./labels";

const box = { x: 0, y: 0, width: 400, height: 300 };
const size = { width: 100, height: 14 };
const free = {
  box,
  taken: [] as Rect[],
  points: [],
  lines: [],
  mine: [],
  others: [] as [number, number][],
};
const apart = (a: Rect, b: Rect) =>
  a.x + a.width <= b.x ||
  b.x + b.width <= a.x ||
  a.y + a.height <= b.y ||
  b.y + b.height <= a.y;

describe("names in a chart", () => {
  it("stand above the last point if nothing is there", () => {
    expect(placeLabel(size, [[200, 100]], free)).toMatchObject({
      x: 150,
      y: 74,
    });
  });
  it("never cover each other, also for curves that end together", () => {
    const taken: Rect[] = [];
    for (let i = 0; i < 5; i++) {
      const found = placeLabel(size, [[200 + i, 100]], { ...free, taken });
      if (found) taken.push(found);
    }
    // Some find a place; the others are left to the key.
    expect(taken.length).toBeGreaterThanOrEqual(3);
    const wider = (r: Rect) => ({
      x: r.x - 6,
      y: r.y - 6,
      width: r.width + 12,
      height: r.height + 12,
    });
    taken.forEach((a, i) =>
      taken.slice(i + 1).forEach((b) => expect(apart(wider(a), b)).toBe(true)),
    );
  });
  it("stay inside the chart and off its points", () => {
    const rect = placeLabel(size, [[398, 5]], {
      ...free,
      points: [[370, 25]],
    })!;
    expect(rect.x + rect.width).toBeLessThanOrEqual(400);
    expect(rect.y).toBeGreaterThanOrEqual(0);
    expect(rect.y > 31 || rect.y + rect.height < 19 || rect.x > 376).toBe(true);
  });
  it("stand nearer to their own curve than to another one", () => {
    const rect = placeLabel(size, [[200, 100]], {
      ...free,
      points: [
        [200, 100],
        [200, 66],
      ],
      others: [[200, 66]],
    })!;
    expect(rect.y).toBeGreaterThan(80);
    // Between two curves that run close together there is no place for it.
    expect(
      placeLabel(size, [[200, 100]], {
        ...free,
        others: Array.from({ length: 60 }, (_, i): [number, number] => [
          i * 7,
          i % 2 ? 90 : 110,
        ]),
      }),
    ).toBe(null);
  });
  it("do not end at the point of another curve", () => {
    const long = { width: 160, height: 14 };
    const at = (curves: [number, number][]) =>
      placeLabel(long, [[200, 100]], { ...free, others: curves, curves });
    expect(at([])).toMatchObject({ x: 120 });
    // Beside its right end when it stands in the middle, so it moves to the left.
    const moved = at([[305, 100]])!;
    expect(moved.x + long.width).toBeLessThan(260);
  });
  it("are left out where every place is taken", () => {
    expect(placeLabel({ width: 420, height: 14 }, [[200, 100]], free)).toBe(
      null,
    );
    expect(placeLabel(size, [[200, 100]], { ...free, taken: [box] })).toBe(
      null,
    );
    const crowded = Array.from({ length: 400 }, (_, i): [number, number] => [
      20 * (i % 20),
      15 * Math.floor(i / 20),
    ]);
    expect(placeLabel(size, [[200, 100]], { ...free, points: crowded })).toBe(
      null,
    );
  });
});
