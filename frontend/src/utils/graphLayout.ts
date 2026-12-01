import { GraphEdgeDTO, GraphNodeDTO } from '../types/api';

export type GraphLayoutMode = 'ast_hierarchical' | 'cfg_layered' | 'force_cose';

export interface NodePosition {
  x: number;
  y: number;
}

/**
 * Compute crisp non-overlapping top-down AST coordinates using leaf-order midpoint placement.
 * Guarantees nodes never collapse into a single horizontal row even when CFG/DFG cycles exist.
 */
export function computeAstHierarchicalPositions(
  nodes: GraphNodeDTO[],
  edges: GraphEdgeDTO[]
): Record<string, NodePosition> {
  const positions: Record<string, NodePosition> = {};
  if (nodes.length === 0) return positions;

  const nodeMap = new Map<number, GraphNodeDTO>();
  const children = new Map<number, number[]>();
  const hasParent = new Set<number>();

  for (const n of nodes) {
    nodeMap.set(n.node_id, n);
    children.set(n.node_id, []);
  }

  for (const e of edges) {
    if (e.edge_type === 'AST_CHILD' && nodeMap.has(e.source) && nodeMap.has(e.target)) {
      children.get(e.source)!.push(e.target);
      hasParent.add(e.target);
    }
  }

  // Sort children by source position so left-to-right matches source order
  for (const [, ch] of children) {
    ch.sort((a, b) => {
      const na = nodeMap.get(a)!;
      const nb = nodeMap.get(b)!;
      return na.start_line - nb.start_line || na.start_col - nb.start_col || a - b;
    });
  }

  const roots = nodes
    .filter((n) => !hasParent.has(n.node_id))
    .sort((a, b) => a.start_line - b.start_line || a.node_id - b.node_id);

  const visited = new Set<number>();
  let leafIndex = 0;
  const X_GAP = 148;
  const Y_GAP = 92;

  function dfs(nid: number, depth: number): [number, number] {
    visited.add(nid);
    const ch = (children.get(nid) || []).filter((cid) => !visited.has(cid));
    if (ch.length === 0) {
      const x = leafIndex * X_GAP;
      leafIndex += 1;
      positions[String(nid)] = { x, y: depth * Y_GAP };
      return [x, x];
    }
    let minX = Infinity;
    let maxX = -Infinity;
    for (const cid of ch) {
      const [cMin, cMax] = dfs(cid, depth + 1);
      minX = Math.min(minX, cMin);
      maxX = Math.max(maxX, cMax);
    }
    const midX = (minX + maxX) / 2;
    positions[String(nid)] = { x: midX, y: depth * Y_GAP };
    return [minX, maxX];
  }

  for (const r of roots) {
    if (!visited.has(r.node_id)) {
      dfs(r.node_id, r.ast_depth || 0);
      leafIndex += 0.5;
    }
  }

  // Place any unreachable nodes cleanly
  for (const n of nodes) {
    if (!visited.has(n.node_id)) {
      positions[String(n.node_id)] = { x: leafIndex * X_GAP, y: (n.ast_depth || 0) * Y_GAP };
      leafIndex += 1;
    }
  }

  return positions;
}

/**
 * Compute top-to-bottom directed layered coordinates based on CFG depth and source order.
 */
export function computeCfgLayeredPositions(
  nodes: GraphNodeDTO[],
  edges: GraphEdgeDTO[]
): Record<string, NodePosition> {
  const positions: Record<string, NodePosition> = {};
  if (nodes.length === 0) return positions;

  // Group nodes by cfg_depth layer
  const layers = new Map<number, GraphNodeDTO[]>();
  const cfgNodes = new Set<number>();
  for (const e of edges) {
    if (e.edge_type.startsWith('CFG_') || e.edge_type === 'CALL_SITE') {
      cfgNodes.add(e.source);
      cfgNodes.add(e.target);
    }
  }

  for (const n of nodes) {
    const layer = Math.max(0, n.cfg_depth ?? n.ast_depth ?? 0);
    if (!layers.has(layer)) layers.set(layer, []);
    layers.get(layer)!.push(n);
  }

  const X_GAP = 162;
  const Y_GAP = 108;

  const sortedLayers = Array.from(layers.keys()).sort((a, b) => a - b);
  sortedLayers.forEach((layerKey, rowIdx) => {
    const rowNodes = layers.get(layerKey)!;
    // Put CFG-participating nodes first, sorted by line
    rowNodes.sort((a, b) => {
      const aCfg = cfgNodes.has(a.node_id) ? 0 : 1;
      const bCfg = cfgNodes.has(b.node_id) ? 0 : 1;
      return aCfg - bCfg || a.start_line - b.start_line || a.start_col - b.start_col;
    });
    const half = (rowNodes.length - 1) / 2;
    rowNodes.forEach((n, colIdx) => {
      positions[String(n.node_id)] = {
        x: (colIdx - half) * X_GAP,
        y: rowIdx * Y_GAP,
      };
    });
  });

  return positions;
}
