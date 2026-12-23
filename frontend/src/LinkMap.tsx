import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as Pointed,
} from "react";
import { TriangleAlert } from "lucide-react";
import {
  fasterWay,
  linkValue,
  speedsAt,
  type LinkFile,
  type LinkMap as Map,
  type MapPoint,
  type Way,
} from "./connections";
import { BasisMark } from "./Devices";
import { SeriesMark, useNarrow, useSeriesColor, wrapped } from "./StudyCharts";
import {
  logTicks,
  lower,
  quantity,
  type ChartInfo,
  type Look,
  type Study,
} from "./study";
import { TableWrap } from "./ui";

const usersText = (n: number) =>
  n === 1 ? "One request" : `${n} requests at once`;
const speed = (v: number | null) => quantity(v, "token/s");
type Box = { x: number; y: number; width: number; height: number };
const meet = (a: Box, b: Box) =>
  a.x < b.x + b.width &&
  b.x < a.x + a.width &&
  a.y < b.y + b.height &&
  b.y < a.y + a.height;

/** The width that the map has, so that its text keeps its size. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setWidth(element.clientWidth));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width || 900] as const;
}
/** The areas as a picture: the color of the faster way, pale below the needed speed. */
function paint(map: Map, colors: Record<Way, string>, needed: number | null) {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [360, 200];
  const pen = canvas.getContext?.("2d");
  if (!pen) return null;
  const { x, y } = map.grid;
  const place = (axis: number[], share: number) =>
    axis[0] * (axis.at(-1)! / axis[0]) ** share;
  for (let i = 0; i < canvas.width; i++)
    for (let j = 0; j < canvas.height; j++) {
      const at = speedsAt(
        map,
        place(x, (i + 0.5) / canvas.width),
        place(y, 1 - (j + 0.5) / canvas.height),
      );
      const way = fasterWay(at);
      if (!way) continue;
      pen.globalAlpha = needed !== null && at[way]! < needed ? 0.13 : 0.45;
      pen.fillStyle = colors[way];
      pen.fillRect(i, j, 1, 1);
    }
  return canvas.toDataURL();
}

/**
 * Delay across, data rate upwards: what any link would do, with the real ones as points.
 * Everything here is calculated; the runs are in the charts of the study.
 */
export function LinkMap({
  study,
  chart,
  file,
  slots,
}: {
  study: Study;
  chart: ChartInfo;
  file?: LinkFile | null;
  slots: Record<string, Look>;
}) {
  const maps = chart.maps!;
  const [devices, setDevices] = useState(maps[0].devices);
  const [users, setUsers] = useState(maps[0].users);
  const [gain, setGain] = useState(false);
  const [spot, setSpot] = useState<{ x: number; y: number } | MapPoint>();
  const narrow = useNarrow();
  const [ref, width] = useWidth();
  const color = useSeriesColor(slots);
  const own = maps.filter((m) => m.devices === devices);
  const map = own.find((m) => m.users === users) ?? own[0];
  const keys: Record<Way, string> = {
    layers: chart.series![0],
    tensor: chart.series![1],
  };
  const colors = { layers: color(keys.layers), tensor: color(keys.tensor) };
  const label = (way: Way) =>
    // Without the program after the comma: it does not exist for every group of computers.
    study.series.find((s) => s.key === keys[way])?.label.split(",")[0] ?? way;
  const needed =
    map.boundaries.find((b) => b.key === "conversation")?.threshold ?? null;
  const picture = useMemo(
    () => paint(map, { layers: colors.layers, tensor: colors.tensor }, needed),
    [map, colors.layers, colors.tensor, needed],
  );
  const info = (key: string) => file?.links.find((l) => l.key === key);
  const nameOf = (key: string) => info(key)?.short_name ?? key;

  const box = {
    x: narrow ? 58 : 86,
    y: 8,
    width: width - (narrow ? 58 : 86) - 8,
    height: narrow ? 300 : 430,
  };
  const height = box.y + box.height + 48;
  const { grid } = map;
  const along = (axis: number[], v: number) =>
    Math.log(v / axis[0]) / Math.log(axis.at(-1)! / axis[0]);
  const X = (v: number) => box.x + along(grid.x, v) * box.width;
  const Y = (v: number) => box.y + (1 - along(grid.y, v)) * box.height;
  const path = (key: string) =>
    (map.boundaries.find((b) => b.key === key)?.points ?? [])
      .map(
        (line) =>
          "M" + line.map(([x, y]) => `${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join("L"), // prettier-ignore
      )
      .join("");
  const decades = (axis: number[], factor = 1) =>
    logTicks(axis[0] * factor * 0.999, axis.at(-1)! * factor * 1.001)
      .filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-6)
      .map((v) => v / factor);

  // Names of the areas first, then those of the links: beside their point, on a free side.
  const letter = 6.6;
  const corner = {
    tensor: speedsAt(map, grid.x[0], grid.y.at(-1)!),
    layers: speedsAt(map, grid.x.at(-1)!, grid.y[0]),
  };
  const dots = map.points.map((p) => ({ x: X(p.x), y: Y(p.y) }));
  const moved = new Set<number>();
  if (narrow)
    // Numbers that would cover each other stand side by side; the list has the exact values.
    dots.forEach((dot, i) => {
      for (const other of dots.slice(0, i))
        if (Math.hypot(dot.x - other.x, dot.y - other.y) < 15) {
          dot.x = other.x + 17;
          moved.add(i + 1);
        }
    });
  const around = dots.map(({ x, y }) => ({ x: x - 8, y: y - 8, width: 16, height: 16 })); // prettier-ignore
  const areas = (["tensor", "layers"] as const)
    .filter((way) => !narrow && fasterWay(corner[way]) === way)
    .map((way) => {
      const lines = wrapped(
        `Faster here: ${lower(label(way))}`,
        way === "tensor" ? 28 : 99,
      ).split("\n");
      const size = Math.max(...lines.map((l) => l.length)) * letter * 1.04;
      // At the top, or lower down where no link is under the words.
      const top = [22, 62, 82, 102].find(
        (y) =>
          !around.some(
            (dot) =>
            meet(dot, { x: box.x + 12, y: box.y + y - 14, width: size, height: 2 + 16 * lines.length }), // prettier-ignore
          ),
      );
      return {
        way,
        lines,
        width: size,
        // Clear of the lines that end at the right and at the top of the map.
        x: way === "tensor" ? box.x + 12 : box.x + box.width * 0.4,
        y: way === "tensor" ? box.y + (top ?? 22) : box.y + box.height - 14,
      };
    });
  const taken: Box[] = [
    ...areas.map((a) => ({ x: a.x, y: a.y - 14, width: a.width, height: 2 + 16 * a.lines.length })), // prettier-ignore
    ...around,
  ];
  const names = map.points.map((p, i) => {
    if (narrow) return null;
    const text = nameOf(p.link);
    const [px, py, w] = [dots[i].x, dots[i].y, text.length * letter];
    const spots = [
      [px + 11, py - 8],
      [px - 11 - w, py - 8],
      [px - w / 2, py - 27],
      [px - w / 2, py + 10],
      [px + 11, py - 20],
      [px + 11, py + 5],
      [px - 11 - w, py - 20],
      [px - 11 - w, py + 5],
    ].map(([x, y]) => ({ x, y, width: w, height: 16 }));
    const free = spots.find(
      (s) =>
        s.x > box.x &&
        s.x + w < box.x + box.width &&
        s.y > box.y &&
        s.y + 16 < box.y + box.height &&
        !taken.some((t, j) => j !== areas.length + i && meet(s, t)),
    );
    if (free) taken.push(free);
    return free ? { ...free, text } : null;
  });
  const point = spot && "link" in spot ? spot : undefined;
  const read = spot && (point ?? speedsAt(map, spot.x, spot.y));
  const follow = (e: Pointed<SVGRectElement>) => {
    const frame = e.currentTarget.getBoundingClientRect();
    const share = (at: number, from: number, size: number) =>
      Math.min(1, Math.max(0, (at - from) / (size || 1)));
    const place = (axis: number[], s: number) =>
      axis[0] * (axis.at(-1)! / axis[0]) ** s;
    setSpot({
      x: place(grid.x, share(e.clientX, frame.left, frame.width)),
      y: place(grid.y, 1 - share(e.clientY, frame.top, frame.height)),
    });
  };
  const wrong = map.points.filter((p) => p.wrong_colour);
  const words = (at: Record<Way, number | null>) =>
    `${label("layers")}: ${speed(at.layers)}; ${lower(label("tensor"))}: ${speed(at.tensor)}`;
  return (
    <>
      <div className="map-choices">
        {new Set(maps.map((m) => m.devices)).size > 1 && (
          <label>
            Computers
            <select
              value={devices}
              onChange={(e) => {
                setDevices(e.target.value);
                setSpot(undefined);
              }}
            >
              {[...new Set(maps.map((m) => m.devices))].map((d) => (
                <option key={d}>{d}</option>
              ))}
            </select>
          </label>
        )}
        {own.length > 1 && (
          <div className="segmented" role="group" aria-label="Requests">
            {own.map((m) => (
              <button
                key={m.users}
                aria-pressed={m === map}
                className={m === map ? "selected" : ""}
                onClick={() => {
                  setUsers(m.users);
                  setSpot(undefined);
                }}
              >
                {usersText(m.users)}
              </button>
            ))}
          </div>
        )}
      </div>
      {map.note && <p className="map-note">{map.note}</p>}
      <div className="chart-key">
        {(["layers", "tensor"] as const).map((way) => (
          <span key={way}>
            <SeriesMark series={keys[way]} slots={slots} />
            Faster: {lower(label(way))}
          </span>
        ))}
        {needed !== null && (
          <span>
            <i className="line dashed" />
            Paler: less than {speed(needed)} for each user with either way
          </span>
        )}
        <span>
          <i className="map-dot" />A real link, filled with the color of the
          faster way
        </span>
      </div>
      <div ref={ref} className="link-map">
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={`${chart.title}. The values of every link are in the table below.`}
        >
          {picture && (
            <image
              href={picture}
              {...box}
              preserveAspectRatio="none"
              data-areas
            />
          )}
          {decades(grid.x).map((v, i) => (
            <g key={v}>
              <path className="grid" d={`M${X(v)} ${box.y}v${box.height}`} />
              <text
                x={Math.min(X(v), width - 26)}
                y={box.y + box.height + 17}
                textAnchor="middle"
              >
                {(!narrow || i % 2 === 0) && quantity(v, "s")}
              </text>
            </g>
          ))}
          {/* Rates are read in bits, so the round numbers are those of bits. */}
          {decades(grid.y, 8).map((v) => (
            <g key={v}>
              <path className="grid" d={`M${box.x} ${Y(v)}h${box.width}`} />
              <text
                x={box.x - 7}
                y={Math.max(Y(v) + 4, box.y + 11)}
                textAnchor="end"
              >
                {narrow
                  ? linkValue(v, "B/s").replace("bit/s", "")
                  : linkValue(v, "B/s")}
              </text>
            </g>
          ))}
          <text x={box.x + box.width / 2} y={height - 8} textAnchor="middle">
            {narrow
              ? "Time until a small message has arrived"
              : "Time until a small message has arrived, with the time the program adds (left is better)"}
          </text>
          <path className="split" d={path("split_change")} />
          <path className="needed" d={path("conversation")} />
          {gain &&
            (["layers", "tensor"] as const).map((way) => (
              <path
                key={way}
                className="gain"
                stroke={colors[way]}
                d={path(way + "_faster_below_5_percent")}
              />
            ))}
          {areas.map((a) => (
            <text key={a.way} className="area">
              {a.lines.map((line, i) => (
                <tspan key={i} x={a.x} y={a.y + 16 * i}>
                  {line}
                </tspan>
              ))}
            </text>
          ))}
          <rect
            {...box}
            fill="transparent"
            onPointerMove={follow}
            onPointerDown={follow}
            onPointerLeave={() => setSpot(undefined)}
          />
          {map.points.map((p, i) => {
            const way = fasterWay(p);
            const name = names[i];
            return (
              <g
                key={p.link}
                className={"place" + (point === p ? " active" : "")}
                tabIndex={0}
                role="img"
                aria-label={`${nameOf(p.link)}: ${words(p)}`}
                onPointerEnter={() => setSpot(p)}
                onPointerDown={() => setSpot(p)}
                onPointerLeave={() => setSpot(undefined)}
                onFocus={() => setSpot(p)}
                onBlur={() => setSpot(undefined)}
              >
                <circle
                  cx={dots[i].x}
                  cy={dots[i].y}
                  r={narrow ? 8 : 6}
                  fill={narrow || !way ? "var(--panel)" : colors[way]}
                  style={narrow && way ? { stroke: colors[way] } : undefined}
                />
                {p.wrong_colour && (
                  <circle
                    cx={dots[i].x}
                    cy={dots[i].y}
                    r={narrow ? 12 : 10}
                    className="wrong"
                  />
                )}
                {narrow ? (
                  <text x={dots[i].x} y={dots[i].y + 4} textAnchor="middle">
                    {i + 1}
                  </text>
                ) : (
                  name && (
                    <text x={name.x} y={name.y + 12}>
                      {name.text}
                    </text>
                  )
                )}
              </g>
            );
          })}
        </svg>
      </div>
      {moved.size > 0 && (
        <p className="map-note">
          Moved to the right to be readable: {[...moved].join(", ")}. The exact
          values are in the list below.
        </p>
      )}
      <p className="map-readout">
        {spot && read ? (
          <>
            <strong>{point ? nameOf(point.link) : "Here"}</strong> (
            {quantity(spot.x, "s")}
            {point?.x_basis === "assumed" && " assumed"},{" "}
            {linkValue(spot.y, "B/s")}): {words(read)}.
            {point?.wrong_colour &&
              " The area around it has the other color, because it assumes a faster way to add up than today's programs use on this link."}
          </>
        ) : (
          "Point at the map or at a link to read the speeds there."
        )}
      </p>
      {wrong.length > 0 && (
        <p className="figure-note">
          <TriangleAlert size={14} /> The area is wrong for{" "}
          {wrong.map((p) => nameOf(p.link)).join(" and ")}, which has a ring:
          today's programs add up more slowly there than the map assumes. Faster
          there: {lower(label(fasterWay(wrong[0]) ?? "layers"))}.
        </p>
      )}
      <label className="check">
        <input
          type="checkbox"
          checked={gain}
          onChange={(e) => setGain(e.target.checked)}
        />{" "}
        Show above which data rate a faster link brings less than 5%
      </label>
      {gain && (
        <p className="figure-note">
          Above the line of its color, even an endless data rate would make that
          way less than 5% faster, at this delay and at every longer one. A
          shorter delay can still help: that is a step to the left.
          {map.users > 1 &&
            ` To the right of a step in a line, the ${map.users} requests are best served in a different number of groups.`}
        </p>
      )}
      <p className="figure-note">
        <strong>Calculated, not simulated.</strong> {map.assumptions}
      </p>
      <details open={narrow}>
        <summary>The {map.points.length} links in this map</summary>
        <TableWrap>
          <table className="glance">
            <thead>
              <tr>
                <th scope="col">Link</th>
                <th scope="col">A small message arrives after</th>
                <th scope="col">Data rate</th>
                <th scope="col">{label("layers")}</th>
                <th scope="col">{label("tensor")}</th>
              </tr>
            </thead>
            <tbody>
              {map.points.map((p, i) => (
                <tr key={p.link}>
                  <th scope="row">
                    {narrow && `${i + 1}. `}
                    {nameOf(p.link)}
                  </th>
                  <td data-label="A small message arrives after">
                    {quantity(p.x, "s")}
                    {p.x_basis && <BasisMark basis={p.x_basis} />}
                  </td>
                  <td data-label="Data rate">{linkValue(p.y, "B/s")}</td>
                  {(["layers", "tensor"] as const).map((way) => (
                    <td key={way} data-label={label(way)}>
                      {fasterWay(p) === way ? (
                        <strong>{speed(p[way])}, faster</strong>
                      ) : (
                        speed(p[way])
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      </details>
    </>
  );
}
