import { duration, fact } from "./format";
import type { Channel, HardwareNode, Specs } from "./types";

type Hardware = Pick<Specs["hardware"], "nodes" | "channels" | "resources">;
export type Box = {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
};
export type Link = {
  id: string;
  from: string;
  to: string;
  /** Both directions, and parallel channels, are one line. */
  channels: Channel[];
  label: string;
  between: boolean;
  path: [number, number, number, number];
  at: [number, number];
};
// A capacity in two units takes two lines above the name.
const node = { width: 150, height: 72 };
const pad = 18;
const head = 34;

export const hostOf = (n?: HardwareNode) => n?.host_id ?? "no host";

/** The slowest part a transfer passes, as in the list of what was simulated. */
export function channelText(c: Channel, hardware: Hardware): string {
  const rates = hardware.resources
    .filter((r) => c.resource_demands.some(([id]) => id === r.id))
    .map((r) => Number(r.capacity));
  const rate = Math.min(c.payload_Bps, ...rates);
  const speed =
    c.kind === "network" ? fact(rate * 8, "bit/s") : fact(rate, "byte/s");
  return c.latency_s ? `${speed} · ${duration(c.latency_s)}` : speed;
}

function links(
  hardware: Hardware,
  keyOf: (nodeId: string) => string,
  boxes: Map<string, Box>,
  among: Channel[],
  between: boolean,
): Link[] {
  const pairs = new Map<string, Channel[]>();
  for (const c of among) {
    const [a, b] = [keyOf(c.src), keyOf(c.dst)];
    if (a === b || !boxes.has(a) || !boxes.has(b)) continue;
    const key = JSON.stringify([a, b].sort());
    pairs.set(key, [...(pairs.get(key) ?? []), c]);
  }
  const taken = [...boxes.values()];
  return [...pairs].map(([key, channels]) => {
    const [from, to] = JSON.parse(key) as [string, string];
    const text = (src: string) => [
      ...new Set(
        channels
          .filter((c) => keyOf(c.src) === src)
          .map((c) => channelText(c, hardware)),
      ),
    ];
    const [there, back] = [text(from).join(", "), text(to).join(", ")];
    const label =
      there === back || (!between && !(there && back))
        ? there || back
        : [
            there && `${from} → ${to}: ${there}`,
            back && `${to} → ${from}: ${back}`,
          ]
            .filter(Boolean)
            .join("\n");
    const a = boxes.get(from)!;
    const b = boxes.get(to)!;
    const path = visible(a, b);
    // Lines between hosts that are not neighbours cross in the middle.
    const order = [...boxes.keys()];
    const steps = Math.abs(order.indexOf(from) - order.indexOf(to));
    const crosses = between && steps > 1 && steps < boxes.size - 1;
    const at = [...(crosses ? [] : [0.5]), 0.25, 0.75, 0.35, 0.65, 0.5]
      .map((t): [number, number] => [
        path[0] + (path[2] - path[0]) * t,
        path[1] + (path[3] - path[1]) * t,
      ])
      .map((centre) => ({ centre, box: labelBox(centre, label) }));
    // The first place where the label covers neither a box nor another label.
    const free =
      at.find(({ box }) => !taken.some((other) => overlap(box, other))) ??
      at[0];
    taken.push(free.box);
    return {
      id: key,
      from,
      to,
      channels,
      label,
      between,
      path,
      at: free.centre,
    };
  });
}
export const overlap = (a: Box, b: Box) =>
  a.x < b.x + b.width &&
  b.x < a.x + a.width &&
  a.y < b.y + b.height &&
  b.y < a.y + a.height;
/** About the room a label takes at its font size. */
export const labelBox = ([x, y]: [number, number], label: string): Box => {
  const lines = label.split("\n");
  const width = Math.max(...lines.map((l) => l.length)) * 5.6 + 16;
  const height = lines.length * 15 + 10;
  return { id: label, x: x - width / 2, y: y - height / 2, width, height };
};
/** The part of the line between two centres that no box covers. */
function visible(a: Box, b: Box): Link["path"] {
  const centre = (box: Box) => [box.x + box.width / 2, box.y + box.height / 2];
  const [[ax, ay], [bx, by]] = [centre(a), centre(b)];
  const [dx, dy] = [bx - ax, by - ay];
  const inside = (box: Box) =>
    Math.min(
      box.width / 2 / Math.abs(dx || 1e-9),
      box.height / 2 / Math.abs(dy || 1e-9),
      0.5,
    );
  const [s, e] = [inside(a), 1 - inside(b)];
  return [ax + dx * s, ay + dy * s, ax + dx * e, ay + dy * e];
}

/** One box per host, and one line per pair of hosts. Positions are absolute. */
export function topology(hardware: Hardware, show = hardware.nodes) {
  const groups = new Map<string, HardwareNode[]>();
  for (const n of show)
    groups.set(hostOf(n), [...(groups.get(hostOf(n)) ?? []), n]);
  const single = groups.size === 1;
  // Inside a single host the links are the topology, so they need room for a label.
  const gap = single ? { x: 150, y: 90 } : { x: 24, y: 34 };
  const rowsOf = (nodes: HardwareNode[]) => {
    const rows: HardwareNode[][] = [];
    for (const compute of [true, false]) {
      const kind = nodes.filter((n) => (n.kind === "compute") === compute);
      for (let i = 0; i < kind.length; i += 4) rows.push(kind.slice(i, i + 4));
    }
    return rows;
  };
  const sizes = [...groups].map(([id, nodes]) => {
    const rows = rowsOf(nodes);
    const widest = Math.max(...rows.map((r) => r.length));
    return {
      id,
      rows,
      width: 2 * pad + widest * (node.width + gap.x) - gap.x,
      height: head + pad + rows.length * (node.height + gap.y) - gap.y,
    };
  });
  const n = sizes.length;
  // Neighbours on the ellipse keep room for one label between their boxes.
  const spread = n > 1 ? 1 / (2 * Math.sin(Math.PI / n)) : 0;
  const rx = (Math.max(0, ...sizes.map((s) => s.width)) + 260) * spread;
  const ry = (Math.max(0, ...sizes.map((s) => s.height)) + 120) * spread;
  const hosts: Box[] = [];
  const nodes: (Box & { host: string })[] = [];
  sizes.forEach(({ id, rows, width, height }, i) => {
    const angle =
      n === 2 ? Math.PI * (1 + i) : (2 * Math.PI * (i - 0.5)) / n - Math.PI / 2;
    const x = rx * Math.cos(angle) - width / 2;
    const y = ry * Math.sin(angle) - height / 2;
    hosts.push({ id, x, y, width, height });
    rows.forEach((row, r) => {
      const used = row.length * (node.width + gap.x) - gap.x;
      row.forEach((item, c) =>
        nodes.push({
          ...node,
          id: item.id,
          host: id,
          x: x + (width - used) / 2 + c * (node.width + gap.x),
          y: y + head + r * (node.height + gap.y),
        }),
      );
    });
  });
  const host = new Map(hardware.nodes.map((item) => [item.id, hostOf(item)]));
  const across = (c: Channel) => host.get(c.src) !== host.get(c.dst);
  const byId = (boxes: Box[]) => new Map(boxes.map((b) => [b.id, b]));
  return {
    hosts,
    nodes,
    links: [
      ...links(
        hardware,
        (id) => host.get(id) ?? id,
        byId(hosts),
        hardware.channels.filter(across),
        true,
      ),
      ...links(
        hardware,
        (id) => id,
        byId(nodes),
        hardware.channels.filter((c) => !across(c)),
        false,
      ),
    ],
  };
}

/** Resources that carry data between hosts: the channels, and what they share. */
export function networkNames(hardware: Hardware): Map<string, string> {
  const host = new Map(hardware.nodes.map((n) => [n.id, hostOf(n)]));
  const names = new Map<string, string>();
  const shared = new Map<string, string>();
  for (const c of hardware.channels) {
    const [a, b] = [host.get(c.src), host.get(c.dst)];
    if (a === b) continue;
    names.set("channel:" + c.id, `${a} → ${b}`);
    for (const [id] of c.resource_demands) shared.set(id, id);
  }
  return new Map([...names, ...shared]);
}
