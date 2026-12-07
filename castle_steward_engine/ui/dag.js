// Pure interactive SVG DAG renderer for WorkflowDescription + live JobStatus/RunEvents.

const END_NODE = "__end__";
const NODE_W = 148;
const NODE_H = 44;
const COL_GAP = 42;
const ROW_GAP = 18;
const PAD_X = 18;
const PAD_TOP = 30;
const PAD_BOTTOM = 22;

export function escHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function truncateLabel(text, maxLen = 19) {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen - 1)}\u2026`;
}

function collectEdges(workflow) {
  const edges = [];
  const seen = new Set();
  const add = (src, dst, kind) => {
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

function computeLayout(workflow, edges) {
  const nodes = workflow.nodes || [];
  const byName = new Map(nodes.map((n) => [n.name, n]));
  const adj = new Map(nodes.map((n) => [n.name, []]));
  for (const e of edges) {
    if (adj.has(e.src) && byName.has(e.dst)) adj.get(e.src).push(e.dst);
  }

  const layer = new Map();
  if (workflow.entry_node && byName.has(workflow.entry_node)) {
    layer.set(workflow.entry_node, 0);
    const queue = [workflow.entry_node];
    while (queue.length > 0) {
      const curr = queue.shift();
      const nextLayer = layer.get(curr) + 1;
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

  const columns = new Map();
  for (const n of nodes) {
    const col = layer.get(n.name);
    if (!columns.has(col)) columns.set(col, []);
    columns.get(col).push(n);
  }

  const maxRows = Math.max(1, ...Array.from(columns.values(), (col) => col.length));
  const maxCol = Math.max(0, ...columns.keys());
  const gridH = maxRows * NODE_H + (maxRows - 1) * ROW_GAP;

  const pos = new Map();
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

export function humanizeNode(name) {
  if (!name) return "";
  const acronyms = { pr: "PR", html: "HTML", ci: "CI", mcp: "MCP", api: "API" };
  return String(name)
    .split("_")
    .filter(Boolean)
    .map((word, idx) => {
      const lower = word.toLowerCase();
      if (acronyms[lower]) return acronyms[lower];
      return idx === 0 ? lower[0].toUpperCase() + lower.slice(1) : lower;
    })
    .join(" ");
}

export function computeNodeRounds(events) {
  const counts = new Map();
  const roundBySeq = new Map();
  let activeTurnNode = null;
  let waveSessions = new Set();

  for (const ev of events || []) {
    const node = ev.node;
    if (!node) continue;

    if (ev.type === "turn_started") {
      // Only a task's initial turn (`:0`, attempt 1) can start a new round; follow-ups
      // (`:1`, `:2` from nudges or agent questions) and retries stay in the same visit.
      const isInitialTaskTurn =
        (ev.attempt || 1) === 1 && (!ev.turn_key || String(ev.turn_key).endsWith(":0"));
      if (isInitialTaskTurn) {
        const key = ev.session_name || ev.turn_key || String(ev.seq);
        if (activeTurnNode !== node || waveSessions.has(key)) {
          counts.set(node, (counts.get(node) || 0) + 1);
          activeTurnNode = node;
          waveSessions = new Set([key]);
        } else {
          waveSessions.add(key);
        }
      }
      roundBySeq.set(ev.seq, counts.get(node) || 1);
      continue;
    }

    if (ev.type === "turn_completed" || ev.type === "agent_wait_opened") {
      roundBySeq.set(ev.seq, counts.get(node) || 1);
      continue;
    }

    if (ev.type === "reply_recorded" && activeTurnNode === node) {
      roundBySeq.set(ev.seq, counts.get(node) || 1);
      continue;
    }

    if (activeTurnNode !== null && node !== activeTurnNode) {
      activeTurnNode = null;
      waveSessions = new Set();
    }

    if (ev.type === "step_started" || ev.type === "wait_opened") {
      const next = (counts.get(node) || 0) + 1;
      counts.set(node, next);
      roundBySeq.set(ev.seq, next);
    } else {
      roundBySeq.set(ev.seq, counts.get(node) || 1);
    }
  }
  return { counts, roundBySeq };
}

function deriveNodeStates(job, events) {
  const waitNodes = new Set(
    (job.pending_waits || []).filter((w) => !w.answered).map((w) => w.node),
  );
  const currentNodes = new Set([
    ...(job.next_nodes || []),
    ...(job.active_turns || []).map((t) => t.node),
  ]);
  const doneNodes = new Set();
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

export function renderDagSvg(workflow, job, events, selectedNode) {
  if (!workflow || !Array.isArray(workflow.nodes) || workflow.nodes.length === 0) {
    return "";
  }
  const edges = collectEdges(workflow);
  const { pos, width, height } = computeLayout(workflow, edges);
  const { waitNodes, currentNodes, doneNodes } = deriveNodeStates(job, events);
  const { counts: nodeCounts } = computeNodeRounds(events);

  let backCount = 0;
  let extraBottom = 0;
  const edgePaths = [];

  for (const e of edges) {
    const a = pos.get(e.src);
    const b = pos.get(e.dst);
    if (!a || !b) continue;

    let d;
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
    edgePaths.push(
      `<path class="${classes.join(" ")}" d="${d}" marker-end="url(#dag-arrow)" />`,
    );
  }

  const totalHeight = height + extraBottom;
  const nodeMarkup = [];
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
    const badgeMarkup =
      rounds > 1
        ? `<g class="dag-loop-badge">` +
          `<rect x="${x + NODE_W - badgeW - 4}" y="${y - 10}" width="${badgeW}" height="15" rx="7.5" ry="7.5" />` +
          `<text x="${x + NODE_W - badgeW / 2 - 4}" y="${y + 1}" text-anchor="middle">${escHtml(badgeLabel)}</text>` +
          `</g>`
        : "";
    nodeMarkup.push(
      `<g class="${classes.join(" ")}" data-node="${escHtml(node.name)}" role="button" tabindex="0" aria-label="${escHtml(titleText)}">` +
        `<title>${escHtml(titleText)}</title>` +
        `<rect x="${x}" y="${y}" width="${NODE_W}" height="${NODE_H}" rx="2" ry="2" />` +
        `<text class="dag-name" x="${x + 10}" y="${y + 18}">${escHtml(truncateLabel(node.name, rounds > 1 ? 15 : 19))}</text>` +
        `<text class="dag-kind" x="${x + 10}" y="${y + 33}">${escHtml(truncateLabel(kindText, 22))}</text>` +
        badgeMarkup +
        `</g>`,
    );
  }

  return (
    `<svg class="dag-svg" width="${width}" height="${totalHeight}" viewBox="0 0 ${width} ${totalHeight}" aria-label="Workflow DAG">` +
    `<defs><marker id="dag-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">` +
    `<path d="M 0 1 L 7 4 L 0 7 z" fill="var(--text-3)" /></marker></defs>` +
    `<g class="dag-edges">${edgePaths.join("")}</g>` +
    `<g class="dag-nodes">${nodeMarkup.join("")}</g>` +
    `</svg>`
  );
}
