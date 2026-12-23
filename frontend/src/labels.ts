/** Where the names of curves stand in a chart, so that they do not cover each other. */
export type Rect = { x: number; y: number; width: number; height: number };
type Spot = [number, number];
const cut = (a: Rect, b: Rect) =>
  a.x < b.x + b.width &&
  b.x < a.x + a.width &&
  a.y < b.y + b.height &&
  b.y < a.y + a.height;
/** More than one covered point, or than a line along most of a name, is too much. */
const limit = 30;
/** How much farther than its own curve every other line has to be from a name, in pixels. */
const clear = 16;
/** The least room between a name and any other text, in pixels. */
const apart = 6;
const grow = (r: Rect, by: number) => ({
  x: r.x - by,
  y: r.y - by,
  width: r.width + 2 * by,
  height: r.height + 2 * by,
});
/** From a place to the nearest edge of a text. */
const away = ([x, y]: Spot, r: Rect) =>
  Math.hypot(
    Math.max(r.x - x, 0, x - r.x - r.width),
    Math.max(r.y - y, 0, y - r.y - r.height),
  );
const within = ([x, y]: Spot, r: Rect, margin: number) =>
  x > r.x - margin &&
  x < r.x + r.width + margin &&
  y > r.y - margin &&
  y < r.y + r.height + margin;

/**
 * The best free place for a name beside one of the points of its curve, preferably the last
 * one; null if every place covers another name or
 * much of the data, which happens on a narrow screen. The key then has to do.
 */
export function placeLabel(
  size: { width: number; height: number },
  /** The points of the curve, the preferred one first. */
  own: Spot[],
  {
    box,
    taken,
    points,
    lines,
    mine,
    others,
    curves = [],
  }: {
    /** The area of the chart. */
    box: Rect;
    /** Other text. */
    taken: Rect[];
    /** Every point of the chart. */
    points: Spot[];
    /** Places along the lines of the chart. */
    lines: Spot[];
    /** The points of this curve and places along its line. */
    mine: Spot[];
    /** The same of every other curve and line: each has to be clearly farther from the name. */
    others: Spot[];
    /** Those of the others that belong to a curve, which a name could be taken for. */
    curves?: Spot[];
  },
): Rect | null {
  const { width, height } = size;
  // On a phone a long name would be cut off.
  if (width > box.width - 4) return null;
  let best: { rect: Rect; cost: number } | null = null;
  own.forEach(([px, py], i) => {
    // A point under other text cannot be seen, so a name beside it would name nothing.
    if (taken.some((t) => within([px, py], t, 4))) return;
    const middle = { x: px - width / 2, y: py - height / 2 };
    const spots: Spot[] = [12, 24, 38].flatMap((gap): Spot[] => [
      [middle.x, py - gap - height],
      [middle.x, py + gap],
      [px + gap, middle.y],
      [px - gap - width, middle.y],
      [px + 4, py - gap - height],
      [px - 4 - width, py - gap - height],
      [px + 4, py + gap],
      [px - 4 - width, py + gap],
    ]);
    spots.forEach(([x, y], j) => {
      // Beside the edge of the chart it moves inward rather than being cut off.
      const rect = {
        x: Math.max(box.x + 2, Math.min(x, box.x + box.width - width - 2)),
        y,
        width,
        height,
      };
      if (
        rect.y < box.y ||
        rect.y + height > box.y + box.height ||
        // Text close to other text reads as one: a name beside a price would be its end.
        taken.some((t) => cut(t, grow(rect, apart)))
      )
        return;
      // A name about as near to another line would be taken for its name.
      const gap = Math.min(
        ...mine.map((p) => away(p, rect)),
        away([px, py], rect),
      );
      if (others.some((p) => away(p, rect) < gap + clear)) return;
      // Nor may an end of a long name lead the eye to another curve instead of its own.
      const astray = [rect.x, rect.x + width].some((x) => {
        const from = (p: Spot) => Math.hypot(p[0] - x, p[1] - y - height / 2);
        const home = Math.min(from([px, py]), ...mine.map(from));
        return curves.some((p) => from(p) < home / 2);
      });
      if (astray) return;
      const cost =
        20 * points.filter((p) => within(p, rect, 6)).length +
        2 * lines.filter((p) => within(p, rect, 1)).length +
        3 * i +
        4 * Math.floor(j / 8) +
        (j % 8) * 0.1;
      if (cost <= limit && (!best || cost < best.cost)) best = { rect, cost };
    });
  });
  return (best as { rect: Rect } | null)?.rect ?? null;
}
