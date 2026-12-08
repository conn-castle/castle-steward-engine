import { computeNodeRounds, humanizeNode } from "./format";
import type { JobDetail, RunEvent, WorkflowDescription, WorkflowNode } from "./types";

const END_NODE = "__end__";
export const NODE_W = 148;
export const NODE_H = 44;
const COL_GAP = 42;
const ROW_GAP = 18;
const PAD_X = 18;
const PAD_TOP = 30;
const PAD_BOTTOM = 22;

interface DagEdgeRaw {
  src: string;
  dst: string;
  kind: "edge" | "fanout" | "branch";
}

interface PositionedNode {
  node: WorkflowNode;
  col: number;
  row: number;
  x: number;
  y: number;
}

export interface DagEdgeLayout {
  key: string;
  className: string;
  d: string;
}

export interface DagNodeLayout {
  name: string;
  x: number;
  y: number;
  className: string;
  titleText: string;
  displayName: string;
  displayKind: string;
  rounds: number;
  badgeLabel: string;
  badgeW: number;
}

export interface DagLayout {
  width: number;
  totalHeight: number;
  edges: DagEdgeLayout[];
  nodes: DagNodeLayout[];
}

function truncateLabel(text: string, maxLen = 19): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen - 1)}\u2026`;
}

function collectEdges(workflow: WorkflowDescription): DagEdgeRaw[] {
  const edges: DagEdgeRaw[] = [];
  const seen = new Set<string>();
  const add = (src: string, dst: string, kind: DagEdgeRaw["kind"]) => {
    if (!src || !dst || dst === END_NODE) return;
    const key = `${src}->${dst}:${kind}`;
    if (seen.has(key)) return;
    seen.add(key);
    edges.push({ src, dst, kind });
  };
  for (const [src, dst] of workflow.edges || []) add(src, dst, "edge");
  for (const fo of workflow.fan_outs || []) add(fo.src, fo.dst, "fanout");
  for (const br of workflow.branches || []) {
    for (const dst of Object.values(br.targets || {})) add(br.src, dst, "branch");
  }
  return edges;
}

function computePositions(
  workflow: WorkflowDescription,
  edges: DagEdgeRaw[],
): { pos: Map<string, PositionedNode>; width: number; height: number } {
  const nodes = workflow.nodes || [];
  const byName = new Map(nodes.map((n) => [n.name, n]));
  const adj = new Map<string, string[]>(nodes.map((n) => [n.name, []]));
  for (const e of edges) {
    if (adj.has(e.src) && byName.has(e.dst)) adj.get(e.src)!.push(e.dst);
  }

  const layer = new Map<string, number>();
  if (workflow.entry_node && byName.has(workflow.entry_node)) {
    layer.set(workflow.entry_node, 0);
    const queue = [workflow.entry_node];
    while (queue.length > 0) {
      const curr = queue.shift()!;
      const nextLayer = layer.get(curr)! + 1;
      for (const dst of adj.get(curr) || []) {
        if (!layer.has(dst)) {
          layer.set(dst, nextLayer);
          queue.push(dst);
        }
      }
    }
  }
  for (const n of nodes) {
    if (!layer.has(n.name)) layer.set(n.name, 0);
  }

  const columns = new Map<number, WorkflowNode[]>();
  for (const n of nodes) {
    const col = layer.get(n.name)!;
    if (!columns.has(col)) columns.set(col, []);
    columns.get(col)!.push(n);
  }

  const maxRows = Math.max(1, ...Array.from(columns.values(), (col) => col.length));
  const maxCol = Math.max(0, ...columns.keys());
  const gridH = maxRows * NODE_H + (maxRows - 1) * ROW_GAP;

  const pos = new Map<string, PositionedNode>();
  for (const [col, list] of columns.entries()) {
    const colH = list.length * NODE_H + (list.length - 1) * ROW_GAP;
    const startY = PAD_TOP + (gridH - colH) / 2;
    list.forEach((node, row) => {
      pos.set(node.name, {
        node,
        col,
        row,
        x: PAD_X + col * (NODE_W + COL_GAP),
        y: startY + row * (NODE_H + ROW_GAP),
      });
    });
  }

  const width = PAD_X * 2 + (maxCol + 1) * NODE_W + maxCol * COL_GAP;
  const height = PAD_TOP + gridH + PAD_BOTTOM;
  return { pos, width, height };
}

function deriveNodeStates(job: JobDetail, events: RunEvent[]) {
  const waitNodes = new Set(
    (job.pending_waits || []).filter((w) => !w.answered).map((w) => w.node),
  );
  const currentNodes = new Set([
    ...(job.next_nodes || []),
    ...(job.active_turns || []).map((t) => t.node),
  ]);
  const doneNodes = new Set<string>();
  for (const ev of events || []) {
    if (
      ev.node &&
      (ev.type === "step_completed" ||
        ev.type === "turn_completed" ||
        ev.type === "reply_recorded")
    ) {
      doneNodes.add(ev.node);
    }
  }
  return { waitNodes, currentNodes, doneNodes };
}

export function computeDagLayout(
  workflow: WorkflowDescription,
  job: JobDetail,
  events: RunEvent[],
  selectedNode: string | null,
): DagLayout | null {
  if (!workflow || !Array.isArray(workflow.nodes) || workflow.nodes.length === 0) {
    return null;
  }
  const rawEdges = collectEdges(workflow);
  const { pos, width, height } = computePositions(workflow, rawEdges);
  const { waitNodes, currentNodes, doneNodes } = deriveNodeStates(job, events);
  const { counts: nodeCounts } = computeNodeRounds(events);

  let backCount = 0;
  let extraBottom = 0;
  const edges: DagEdgeLayout[] = [];

  for (const e of rawEdges) {
    const a = pos.get(e.src);
    const b = pos.get(e.dst);
    if (!a || !b) continue;

    let d: string;
    const classes = ["dag-edge"];
    if (e.kind === "branch") classes.push("branch");
    if (e.kind === "fanout") classes.push("fanout");

    if (b.col > a.col) {
      const x1 = a.x + NODE_W;
      const y1 = a.y + NODE_H / 2;
      const x2 = b.x - 2;
      const y2 = b.y + NODE_H / 2;
      const dx = Math.max(20, (x2 - x1) * 0.5);
      d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
    } else if (b.col === a.col && a.row !== b.row) {
      const goingDown = b.row > a.row;
      const x = a.x + NODE_W / 2;
      const y1 = goingDown ? a.y + NODE_H : a.y;
      const y2 = goingDown ? b.y - 2 : b.y + NODE_H + 2;
      const bow = goingDown ? 18 : -18;
      d = `M ${x} ${y1} Q ${x + bow} ${(y1 + y2) / 2}, ${x} ${y2}`;
    } else {
      // Back-edge or self-loop: route cleanly under the graph in staggered lanes.
      classes.push("back");
      const lane = backCount++;
      const arcY = height - 8 + lane * 10;
      extraBottom = Math.max(extraBottom, (lane + 1) * 10 + 8);
      const x1 = a.x + NODE_W * 0.65;
      const y1 = a.y + NODE_H;
      const x2 = b.x + NODE_W * 0.35;
      const y2 = b.y + NODE_H + 2;
      d = `M ${x1} ${y1} C ${x1} ${arcY}, ${x2} ${arcY}, ${x2} ${y2}`;
    }
    edges.push({ key: `${e.src}->${e.dst}:${e.kind}`, className: classes.join(" "), d });
  }

  const totalHeight = height + extraBottom;
  const nodes: DagNodeLayout[] = [];
  for (const { node, x, y } of pos.values()) {
    let state = "pending";
    if (waitNodes.has(node.name)) state = "wait";
    else if (currentNodes.has(node.name)) state = "current";
    else if (doneNodes.has(node.name)) state = "done";

    const classes = ["dag-node", state];
    if (selectedNode === node.name) classes.push("selected");
    const kindText = node.role ? `${node.kind} · ${node.role}` : node.kind;
    const rounds = nodeCounts.get(node.name) || 0;
    const roundSuffix = rounds > 1 ? ` · ${rounds} rounds` : "";
    const titleText = `${humanizeNode(node.name)} (${kindText}) — ${state}${roundSuffix}`;
    const badgeLabel = `\u00D7${rounds}`;
    const badgeW = Math.max(22, badgeLabel.length * 6.5 + 10);

    nodes.push({
      name: node.name,
      x,
      y,
      className: classes.join(" "),
      titleText,
      displayName: truncateLabel(node.name, rounds > 1 ? 15 : 19),
      displayKind: truncateLabel(kindText, 22),
      rounds,
      badgeLabel,
      badgeW,
    });
  }

  return { width, totalHeight, edges, nodes };
}
