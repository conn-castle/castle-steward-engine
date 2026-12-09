import { memo } from "react";
import { computeDagLayout, NODE_H, NODE_W } from "../dag";
import type { JobDetail, RunEvent, WorkflowDescription } from "../types";

export const DagSvg = memo(function DagSvg({
  workflow,
  job,
  events,
  selectedNode,
  onToggleNode,
}: {
  workflow: WorkflowDescription;
  job: JobDetail;
  events: RunEvent[];
  selectedNode: string | null;
  onToggleNode: (nodeName: string) => void;
}) {
  const layout = computeDagLayout(workflow, job, events, selectedNode);
  if (!layout) return null;

  return (
    <svg
      className="dag-svg"
      width={layout.width}
      height={layout.totalHeight}
      viewBox={`0 0 ${layout.width} ${layout.totalHeight}`}
      aria-label="Workflow DAG"
    >
      <defs>
        <marker
          id="dag-arrow"
          viewBox="0 0 8 8"
          refX={7}
          refY={4}
          markerWidth={6}
          markerHeight={6}
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--text-3)" />
        </marker>
      </defs>
      <g className="dag-edges">
        {layout.edges.map((e) => (
          <path key={e.key} className={e.className} d={e.d} markerEnd="url(#dag-arrow)" />
        ))}
      </g>
      <g className="dag-nodes">
        {layout.nodes.map((n) => (
          <g
            key={n.name}
            className={n.className}
            role="button"
            tabIndex={0}
            aria-label={n.titleText}
            onClick={() => onToggleNode(n.name)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onToggleNode(n.name);
              }
            }}
          >
            <title>{n.titleText}</title>
            <rect x={n.x} y={n.y} width={NODE_W} height={NODE_H} rx={2} ry={2} />
            <text className="dag-name" x={n.x + 10} y={n.y + 18}>
              {n.displayName}
            </text>
            <text className="dag-kind" x={n.x + 10} y={n.y + 33}>
              {n.displayKind}
            </text>
            {n.rounds > 1 && (
              <g className="dag-loop-badge">
                <rect
                  x={n.x + NODE_W - n.badgeW - 4}
                  y={n.y - 10}
                  width={n.badgeW}
                  height={15}
                  rx={7.5}
                  ry={7.5}
                />
                <text x={n.x + NODE_W - n.badgeW / 2 - 4} y={n.y + 1} textAnchor="middle">
                  {n.badgeLabel}
                </text>
              </g>
            )}
          </g>
        ))}
      </g>
    </svg>
  );
});
