import { useMemo, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  Panel,
  useReactFlow,
  MarkerType,
  BaseEdge,
  EdgeLabelRenderer,
  type EdgeProps,
  type Node,
  type Edge,
} from "@xyflow/react";
import dagre from "@dagrejs/dagre";
import "@xyflow/react/dist/style.css";
import type { Specs } from "./types";
import { bytes, fact } from "./format";
import { ErrorBox, JsonView, Loading } from "./ui";
import { palettes, useTheme } from "./theme";
import { hostOf, topology, type Link } from "./topology";

type Entity = { id: string; label: string; kind: string; data: unknown };
export function Graphs({
  specs: brief,
  onActivity,
  full,
}: {
  specs: Specs;
  onActivity?: (id: string) => void;
  /** The operators and steps, if `specs` leaves them out; they are asked for when needed. */
  full?: { data?: Specs; error: unknown; ask: () => void };
}) {
  const { theme } = useTheme();
  const palette = palettes[theme];
  const [mode, setMode] = useState("hardware");
  const specs = full?.data ?? brief;
  const lacking = !!full && !full.data && mode !== "hardware";
  const [search, setSearch] = useState("");
  const [tensors, setTensors] = useState(false);
  const [selected, setSelected] = useState<Entity | null>(null);
  const graph = useMemo(() => {
    if (mode === "hardware" || lacking)
      return hardwareGraph(specs, search, palette);
    let entities: Entity[] = [];
    let edges: Edge[] = [];
    if (mode === "workload") {
      entities = specs.workload.operators.map((o) => ({
        id: "op:" + o.id,
        label: o.id,
        kind: o.op_type,
        data: o,
      }));
      if (tensors) {
        entities.push(
          ...specs.workload.tensors.map((t) => ({
            id: "tensor:" + t.id,
            label: t.id,
            kind: "tensor",
            data: t,
          })),
        );
        for (const t of specs.workload.tensors) {
          if (t.producer_id)
            edges.push({
              id: "produce:" + t.id,
              source: "op:" + t.producer_id,
              target: "tensor:" + t.id,
            });
          for (const c of t.consumer_ids)
            edges.push({
              id: t.id + "→" + c,
              source: "tensor:" + t.id,
              target: "op:" + c,
            });
        }
      } else {
        for (const t of specs.workload.tensors)
          if (t.producer_id)
            for (const c of t.consumer_ids)
              edges.push({
                id: t.id + "→" + c,
                source: "op:" + t.producer_id,
                target: "op:" + c,
                label: bytes(t.storage_bytes),
                data: t,
              });
      }
      for (const o of specs.workload.operators)
        for (const pred of o.control_predecessors ?? [])
          edges.push({
            id: "control:" + pred + "→" + o.id,
            source: "op:" + pred,
            target: "op:" + o.id,
            label: "control",
            style: { stroke: palette.graphControl, strokeDasharray: "6 4" },
          });
    } else {
      entities = (specs.execution?.activities ?? []).map((a) => ({
        id: a.id,
        label: a.op_id ?? a.tensor_id ?? a.id,
        kind: a.kind,
        data: a,
      }));
      edges = (specs.execution?.activities ?? []).flatMap((a) =>
        a.predecessor_ids.map((p) => ({
          id: p + "→" + a.id,
          source: p,
          target: a.id,
        })),
      );
    }
    const matches = entities.filter(
      (e) =>
        !search ||
        JSON.stringify(e).toLowerCase().includes(search.toLowerCase()),
    );
    const visible = matches.slice(0, 400);
    const ids = new Set(visible.map((e) => e.id));
    edges = edges.filter((e) => ids.has(e.source) && ids.has(e.target));
    const layout = new dagre.graphlib.Graph({ multigraph: true });
    layout.setGraph({
      rankdir: "TB",
      ranksep: 85,
      nodesep: 38,
    });
    layout.setDefaultEdgeLabel(() => ({}));
    visible.forEach((e) => layout.setNode(e.id, { width: 220, height: 82 }));
    edges.forEach((e) => layout.setEdge(e.source, e.target, {}, e.id));
    dagre.layout(layout);
    const nodes: Node[] = visible.map(
      (e) =>
        ({
          id: e.id,
          data: {
            label: (
              <>
                <span className="graph-kind">{e.kind}</span>
                <strong title={e.label}>{e.label}</strong>
              </>
            ),
          },
          position: {
            x: layout.node(e.id).x - 110,
            y: layout.node(e.id).y - 41,
          },
          className:
            "graph-node " +
            (e.kind === "transfer"
              ? "transfer"
              : e.kind === "memory"
                ? "memory"
                : e.kind === "tensor"
                  ? "tensor"
                  : ""),
          width: 220,
          height: 82,
          style: { width: 220, height: 82 },
          sourcePosition: "bottom",
          targetPosition: "top",
        }) as Node,
    );
    return {
      entities: visible,
      nodes,
      edges: edges.map((e) => ({
        ...e,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: e.style?.stroke ?? palette.graphEdge,
          width: 20,
          height: 20,
        },
        style: { stroke: palette.graphEdge, ...e.style, strokeWidth: 2 },
        labelStyle: { fill: palette.graphLabel, fontSize: 11, fontWeight: 600 },
        labelShowBg: true,
        labelBgPadding: [7, 4] as [number, number],
        labelBgBorderRadius: 4,
        labelBgStyle: { fill: palette.graphLabelBg, fillOpacity: 1 },
      })),
      total: matches.length,
      note: "",
    };
  }, [specs, mode, lacking, search, tensors, palette]);
  const nodes = useMemo(
    () => graph.nodes.map((n) => ({ ...n, selected: selected?.id === n.id })),
    [graph.nodes, selected?.id],
  );
  const edges = useMemo(
    () =>
      graph.edges.map((e) => ({
        ...e,
        selected: selected?.kind === "edge" && selected.id === e.id,
      })),
    [graph.edges, selected],
  );
  return (
    <>
      <div className="toolbar">
        <div className="segmented">
          {["hardware", "workload", "execution"].map((m) => (
            <button
              key={m}
              className={mode === m ? "selected" : ""}
              onClick={() => {
                setMode(m);
                if (m !== "hardware") full?.ask();
                setSelected(null);
              }}
            >
              {m === "hardware"
                ? "Hardware topology"
                : m === "workload"
                  ? "Workload DAG"
                  : "Execution DAG"}
            </button>
          ))}
        </div>
        <input
          aria-label="Filter graph"
          placeholder="Find a node…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        {mode === "workload" && (
          <label className="checkbox">
            <input
              type="checkbox"
              checked={tensors}
              onChange={(e) => setTensors(e.target.checked)}
            />{" "}
            Show tensors
          </label>
        )}
      </div>
      {graph.total > 400 && (
        <div className="notice">
          Showing 400 of {graph.total} matching nodes. Filter to inspect the
          rest.
        </div>
      )}
      {lacking && (full.error ? <ErrorBox error={full.error} /> : <Loading />)}
      {!lacking && (
        <div className={"graph-layout " + (selected ? "has-inspector" : "")}>
          <div className="graph-canvas">
            <ReactFlow
              key={mode + search + tensors}
              nodes={nodes}
              edges={edges}
              edgeTypes={edgeTypes}
              onEdgeClick={(_, edge) => {
                if (edge.data)
                  setSelected({
                    id: edge.id,
                    label: String(edge.data.title ?? edge.id),
                    kind: "edge",
                    data: edge.data.inspect ?? edge.data,
                  });
              }}
              nodesDraggable={false}
              nodesConnectable={false}
              deleteKeyCode={null}
              fitView
              fitViewOptions={{
                padding: 0.2,
                minZoom: mode === "hardware" ? 0.05 : 0.8,
                maxZoom: 1,
                ...(mode !== "hardware" && graph.nodes.length > 8
                  ? { nodes: graph.nodes.slice(0, 1) }
                  : {}),
              }}
              minZoom={0.05}
              maxZoom={2}
              colorMode={theme}
              onPaneClick={() => setSelected(null)}
              onNodeClick={(_, n) =>
                setSelected(graph.entities.find((e) => e.id === n.id) ?? null)
              }
            >
              <Background
                color={palette.graphGrid}
                bgColor={palette.graphCanvas}
                gap={24}
              />
              <Panel position="top-left">
                <ViewButtons firstId={graph.nodes[0]?.id} />
              </Panel>
              <Controls showInteractive={false} />
              {mode !== "hardware" && (
                <MiniMap
                  pannable
                  zoomable
                  style={{ width: 140, height: 95 }}
                  nodeColor={palette.graphComputeBorder}
                  maskColor={palette.graphMask}
                />
              )}
            </ReactFlow>
            <div className="graph-caption">
              {graph.note ||
                `${graph.nodes.length} nodes · ${graph.edges.length} edges`}
              {" · scroll to zoom"}
            </div>
          </div>
          {selected && (
            <aside className="inspector">
              <div className="eyebrow">
                Selected {selected.kind === "edge" ? "link" : "node"}
              </div>
              <h3>{selected.label}</h3>
              {onActivity && mode !== "hardware" && (
                <button
                  onClick={() =>
                    onActivity(
                      mode === "execution"
                        ? selected.id
                        : (selected.data as { id: string }).id,
                    )
                  }
                >
                  Find in timeline →
                </button>
              )}
              <JsonView value={selected.data} />
            </aside>
          )}
        </div>
      )}
    </>
  );
}

/** Hosts as boxes; only what crosses between them is labelled. */
function hardwareGraph(
  specs: Specs,
  search: string,
  palette: (typeof palettes)["dark"],
) {
  const { hardware } = specs;
  const capacities = new Map(hardware.resources.map((r) => [r.id, r.capacity]));
  const shown = hardware.nodes.filter(
    (n) =>
      !search || JSON.stringify(n).toLowerCase().includes(search.toLowerCase()),
  );
  const { hosts, nodes, links } = topology(hardware, shown);
  const byId = new Map(hardware.nodes.map((n) => [n.id, n]));
  const used = new Set(
    (specs.execution?.activities ?? [])
      .filter((a) => a.kind === "transfer")
      .flatMap((a) => a.rate_demands.map(([id]) => id)),
  );
  const between = links.filter((l) => l.between);
  // With one host its inner links are all there is to label.
  const labelled = hosts.length > 1 ? between : links;
  const counts = new Map<string, number>();
  for (const l of labelled) counts.set(l.label, (counts.get(l.label) ?? 0) + 1);
  const [common, times] = [...counts].sort((a, b) => b[1] - a[1])[0] ?? ["", 0];
  const crowded = labelled.length > 8 && times > 1;
  const isUsed = (l: Link) =>
    l.channels.some((c) => used.has("channel:" + c.id));
  const anyUsed = between.some(isUsed);
  const config = specs.config as Record<string, unknown>;
  const varies = [
    "capacity_processes",
    "latency_processes",
    "environment_trace",
  ].some((key) => (config[key] as unknown[] | undefined)?.length);
  const entities: Entity[] = [
    ...hosts.map((h) => ({
      id: "host:" + h.id,
      label: h.id,
      kind: "host",
      data: hardware.nodes.filter((n) => hostOf(n) === h.id),
    })),
    ...shown.map((n) => ({ id: n.id, label: n.id, kind: n.kind, data: n })),
  ];
  return {
    entities,
    nodes: [
      ...hosts.map((h) => ({
        id: "host:" + h.id,
        position: { x: h.x, y: h.y },
        className: "graph-host",
        width: h.width,
        height: h.height,
        style: { width: h.width, height: h.height },
        data: { label: <strong>{h.id}</strong> },
      })),
      ...nodes.map((box) => {
        const n = byId.get(box.id)!;
        const capacity = capacities.get(n.capacity_resource_id ?? "");
        return {
          id: n.id,
          position: { x: box.x, y: box.y },
          zIndex: 1,
          className:
            "graph-node small " + (n.kind === "memory" ? "memory" : ""),
          width: box.width,
          height: box.height,
          style: { width: box.width, height: box.height },
          data: {
            label: (
              <>
                <span className="graph-kind">
                  {n.kind === "memory"
                    ? "memory" +
                      (capacity != null
                        ? " · " + fact(Number(capacity), "memory byte")
                        : "")
                    : (n.device_type ?? n.kind)}
                </span>
                <strong title={n.id}>{n.id}</strong>
              </>
            ),
          },
        };
      }),
    ] as Node[],
    edges: links.map((l) => {
      const idle = l.between && anyUsed && !isUsed(l);
      const ends = l.between ? "host:" : "";
      return {
        id: l.id,
        source: ends + l.from,
        target: ends + l.to,
        type: "channel",
        label:
          !labelled.includes(l) || (crowded && l.label === common)
            ? undefined
            : l.label,
        data: {
          path: l.path,
          at: l.at,
          title: `${l.from} – ${l.to}`,
          inspect: l.channels.length === 1 ? l.channels[0] : l.channels,
        },
        style: {
          stroke: l.between ? palette.accent : palette.graphEdge,
          strokeWidth: l.between && !idle ? 3 : 1.5,
          ...(idle ? { strokeDasharray: "4 5", opacity: 0.6 } : {}),
        },
      };
    }) as Edge[],
    total: shown.length,
    note: [
      between.length
        ? "On a line: speed and one-way delay between hosts"
        : `${shown.length} parts of one host`,
      crowded && `${common} where no label is shown`,
      anyUsed && between.some((l) => !isUsed(l)) && "Dashed: not used",
      varies && "The network changes during the run; these are its base values",
    ]
      .filter(Boolean)
      .join(". "),
  };
}

function ChannelEdge({ id, data, label, style }: EdgeProps) {
  const [x1, y1, x2, y2] = data!.path as Link["path"];
  const [x, y] = data!.at as Link["at"];
  return (
    <>
      <BaseEdge id={id} path={`M ${x1},${y1} L ${x2},${y2}`} style={style} />
      {label && (
        <EdgeLabelRenderer>
          <div
            className="channel-label nodrag nopan"
            style={{
              transform: `translate(-50%,-50%) translate(${x}px,${y}px)`,
            }}
          >
            {label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}
const edgeTypes = { channel: ChannelEdge };

function ViewButtons({ firstId }: { firstId?: string }) {
  const { fitView } = useReactFlow();
  return (
    <div className="graph-view-actions">
      <button
        disabled={!firstId}
        onClick={() =>
          void fitView({
            nodes: [{ id: firstId! }],
            padding: 0.2,
            minZoom: 0.8,
            maxZoom: 1,
            duration: 150,
          })
        }
      >
        Readable view
      </button>
      <button
        onClick={() =>
          void fitView({
            padding: 0.2,
            minZoom: 0.05,
            maxZoom: 1,
            duration: 150,
          })
        }
      >
        Fit all
      </button>
    </div>
  );
}
