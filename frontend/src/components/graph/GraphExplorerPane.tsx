import React, { useEffect, useMemo, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import {
  Expand,
  Maximize2,
  Minimize2,
  Network,
  PlusCircle,
  Search,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { EdgeFilterGroup, useWorkbenchStore } from '../../stores/workbenchStore';
import { GraphEdgeDTO } from '../../types/api';
import {
  computeAstHierarchicalPositions,
  computeCfgLayeredPositions,
  GraphLayoutMode,
} from '../../utils/graphLayout';
import { Button, EmptyState, StatusBadge } from '../shared/UI';

function mapEdgeGroup(edgeType: string): EdgeFilterGroup {
  if (edgeType.startsWith('CFG_')) return 'CFG';
  if (edgeType.startsWith('DFG_')) return 'DFG';
  if (edgeType === 'CALL_SITE') return 'CALL';
  return 'AST';
}

export function GraphExplorerPane({
  isMaximized,
  onToggleMaximize,
}: {
  isMaximized?: boolean;
  onToggleMaximize?: () => void;
}) {
  const {
    auditResult,
    selectedLine,
    setSelectedLine,
    selectedNodeId,
    setSelectedNodeId,
    subgraphOnly,
    setSubgraphOnly,
    blastRadiusOnly,
    setBlastRadiusOnly,
    edgeFilters,
    toggleEdgeFilter,
  } = useWorkbenchStore();

  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [layoutMode, setLayoutMode] = useState<GraphLayoutMode>('ast_hierarchical');
  const [renderLimit, setRenderLimit] = useState<number>(120);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdgeDTO | null>(null);
  const [minimapDots, setMinimapDots] = useState<{ x: number; y: number; color: string }[]>([]);

  const graph = auditResult?.graph;
  const triggerSet = useMemo(
    () => new Set(auditResult?.explanation?.trigger_subgraph_nodes || []),
    [auditResult]
  );
  const counterfactualEdgeKeys = useMemo(() => {
    const keys = new Set<string>();
    const list = (auditResult?.explanation?.counterfactual as any)?.minimal_edges || [];
    for (const e of list) {
      keys.add(`${e.source}_${e.target}_${e.edge_type}`);
    }
    return keys;
  }, [auditResult]);

  // Progressive rendering limit + edge filtering + Blast Radius
  const visibleData = useMemo(() => {
    if (!graph) return { nodes: [], edges: [], simplified: false };
    let nodes = graph.nodes;
    let simplified = false;

    if (blastRadiusOnly) {
      const seeds = new Set<number>(
        selectedNodeId != null ? [selectedNodeId] : Array.from(triggerSet)
      );
      const blastNodes = new Set<number>(seeds);
      for (let hop = 0; hop < 2; hop++) {
        for (const e of graph.edges) {
          const grp = mapEdgeGroup(e.edge_type);
          if (grp === 'CALL' || grp === 'DFG' || grp === 'CFG') {
            if (blastNodes.has(e.source) || blastNodes.has(e.target)) {
              blastNodes.add(e.source);
              blastNodes.add(e.target);
            }
          }
        }
      }
      if (blastNodes.size > 0) {
        nodes = nodes.filter((n) => blastNodes.has(n.node_id));
      }
    } else if (subgraphOnly && triggerSet.size > 0) {
      // Include trigger nodes + 1-hop neighbors for context
      const expanded = new Set<number>(triggerSet);
      for (const e of graph.edges) {
        if (triggerSet.has(e.source)) expanded.add(e.target);
        if (triggerSet.has(e.target)) expanded.add(e.source);
      }
      nodes = nodes.filter((n) => expanded.has(n.node_id));
    } else if (nodes.length > renderLimit) {
      simplified = true;
      const keep = new Set<number>(triggerSet);
      for (const n of nodes) {
        if (keep.size >= renderLimit) break;
        if (n.kb_risk > 0 || (n.importance ?? 0) > 0.25 || n.ast_depth <= 3) {
          keep.add(n.node_id);
        }
      }
      for (const n of nodes) {
        if (keep.size >= renderLimit) break;
        keep.add(n.node_id);
      }
      nodes = nodes.filter((n) => keep.has(n.node_id));
    }

    const nodeIdSet = new Set(nodes.map((n) => n.node_id));
    const edges = graph.edges.filter(
      (e) =>
        nodeIdSet.has(e.source) &&
        nodeIdSet.has(e.target) &&
        (blastRadiusOnly ? mapEdgeGroup(e.edge_type) !== 'AST' : edgeFilters[mapEdgeGroup(e.edge_type)])
    );
    return { nodes, edges, simplified };
  }, [graph, subgraphOnly, blastRadiusOnly, selectedNodeId, triggerSet, edgeFilters, renderLimit]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !graph || visibleData.nodes.length === 0) {
      setMinimapDots([]);
      return;
    }

    const presetPositions =
      layoutMode === 'ast_hierarchical'
        ? computeAstHierarchicalPositions(visibleData.nodes, visibleData.edges)
        : layoutMode === 'cfg_layered'
        ? computeCfgLayeredPositions(visibleData.nodes, visibleData.edges)
        : null;

    const elements: cytoscape.ElementDefinition[] = [
      ...visibleData.nodes.map((n) => ({
        data: {
          id: String(n.node_id),
          label: `${n.node_type.slice(0, 6)}: ${n.token_repr.slice(0, 14)}`,
          node_type: n.node_type,
          start_line: n.start_line,
          importance: n.importance ?? 0,
          kb_risk: n.kb_risk,
          alpha_c: n.alpha_c ?? 0,
          alpha_s: n.alpha_s ?? 0,
        },
        ...(presetPositions?.[String(n.node_id)]
          ? { position: presetPositions[String(n.node_id)] }
          : {}),
      })),
      ...visibleData.edges.map((e, i) => ({
        data: {
          id: `e_${i}_${e.source}_${e.target}_${e.edge_type}`,
          source: String(e.source),
          target: String(e.target),
          edge_type: e.edge_type,
          importance: e.importance ?? 0,
          group: mapEdgeGroup(e.edge_type),
          is_cf: counterfactualEdgeKeys.has(`${e.source}_${e.target}_${e.edge_type}`) ? 1 : 0,
        },
      })),
    ];

    const cy = cytoscape({
      container: el,
      elements,
      minZoom: 0.15,
      maxZoom: 3.0,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': (ele: any) => {
              const imp = ele.data('importance') || 0;
              const kb = ele.data('kb_risk') || 0;
              if (imp >= 0.55) return '#F43F5E';
              if (kb > 0.4 || imp >= 0.3) return '#F59E0B';
              return '#172235';
            },
            'border-color': (ele: any) => {
              const imp = ele.data('importance') || 0;
              return imp >= 0.55 ? '#FDA4AF' : '#38BDF8';
            },
            'border-width': 1.5,
            label: 'data(label)',
            color: '#E7EDF6',
            'font-size': 9,
            'font-family': 'JetBrains Mono, monospace',
            'text-valign': 'bottom',
            'text-margin-y': 4,
            'text-background-color': '#090D14',
            'text-background-opacity': 0.75,
            'text-background-padding': '2px',
            width: 24,
            height: 24,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': '#38BDF8',
            'border-width': 3,
            'background-color': '#0284C7',
          },
        },
        {
          selector: 'edge[group = "AST"]',
          style: {
            'line-color': '#475569',
            'target-arrow-color': '#475569',
            'target-arrow-shape': 'triangle',
            width: 1.2,
            opacity: 0.55,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge[group = "CFG"]',
          style: {
            'line-color': '#38BDF8',
            'target-arrow-color': '#38BDF8',
            'target-arrow-shape': 'triangle',
            width: 2,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge[group = "DFG"]',
          style: {
            'line-color': '#A855F7',
            'target-arrow-color': '#A855F7',
            'target-arrow-shape': 'triangle',
            'line-style': 'dashed',
            width: 2,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge[group = "CALL"]',
          style: {
            'line-color': '#F59E0B',
            'target-arrow-color': '#F59E0B',
            'target-arrow-shape': 'triangle',
            width: 2.2,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge[is_cf = 1]',
          style: {
            'line-color': '#F43F5E',
            'target-arrow-color': '#F43F5E',
            'target-arrow-shape': 'triangle',
            width: 3.4,
            opacity: 1,
            'z-index': 15,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge:selected',
          style: {
            width: 3.5,
            'line-color': '#E7EDF6',
            'target-arrow-color': '#E7EDF6',
            opacity: 1,
          },
        },
      ],
      layout:
        layoutMode === 'force_cose'
          ? {
              name: 'cose',
              animate: false,
              padding: 28,
              nodeRepulsion: () => 8500,
              idealEdgeLength: () => 95,
              nodeOverlap: 22,
              numIter: 280,
            }
          : {
              name: 'preset',
              padding: 28,
              fit: true,
            },
    });

    cy.on('tap', 'node', (evt) => {
      const nid = Number(evt.target.id());
      const line = Number(evt.target.data('start_line'));
      setSelectedEdge(null);
      setSelectedNodeId(nid);
      if (Number.isFinite(line) && line >= 1) {
        setSelectedLine(line);
      }
    });

    cy.on('tap', 'edge', (evt) => {
      const d = evt.target.data();
      setSelectedEdge({
        source: Number(d.source),
        target: Number(d.target),
        edge_type: String(d.edge_type),
        importance: Number(d.importance ?? 0),
      });
    });

    // Compute normalized minimap coordinates
    const bb = cy.elements().boundingBox();
    if (bb.w > 0 && bb.h > 0) {
      const dots = cy.nodes().map((n) => {
        const p = n.position();
        const imp = n.data('importance') || 0;
        const kb = n.data('kb_risk') || 0;
        return {
          x: ((p.x - bb.x1) / bb.w) * 100,
          y: ((p.y - bb.y1) / bb.h) * 100,
          color: imp >= 0.55 ? '#F43F5E' : kb > 0.4 || imp >= 0.3 ? '#F59E0B' : '#38BDF8',
        };
      });
      setMinimapDots(dots);
    }

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [graph, visibleData, layoutMode, counterfactualEdgeKeys, setSelectedLine, setSelectedNodeId]);

  // Synchronize line selection from editor -> graph nodes
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy || !selectedLine) return;
    cy.nodes().unselect();
    cy.nodes().forEach((n) => {
      if (Number(n.data('start_line')) === selectedLine) {
        n.select();
      }
    });
  }, [selectedLine]);

  // Search node highlight
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy || !searchTerm.trim()) return;
    const q = searchTerm.trim().toLowerCase();
    cy.nodes().unselect();
    const matched = cy.nodes().filter((n) => String(n.data('label')).toLowerCase().includes(q));
    matched.select();
    if (matched.length > 0) {
      cy.center(matched[0]);
    }
  }, [searchTerm]);

  const selectedNode = useMemo(
    () => graph?.nodes.find((n) => n.node_id === selectedNodeId) || null,
    [graph, selectedNodeId]
  );

  return (
    <div className="flex h-full flex-col bg-[#090D14]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#233248] bg-[#0D1420] px-3 py-2">
        <div className="flex items-center gap-2">
          <Network className="h-4 w-4 text-[#38BDF8]" />
          <span className="text-xs font-semibold">Graph Explorer</span>
          {graph && (
            <StatusBadge
              tone="muted"
              label={`${visibleData.nodes.length}/${graph.num_nodes}N · ${visibleData.edges.length}E`}
            />
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1">
          <select
            aria-label="Graph layout mode"
            value={layoutMode}
            onChange={(e) => setLayoutMode(e.target.value as GraphLayoutMode)}
            className="rounded border border-[#233248] bg-[#111B2A] px-2 py-1 font-mono text-[11px] text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
          >
            <option value="ast_hierarchical">AST Hierarchical</option>
            <option value="cfg_layered">CFG Layered</option>
            <option value="force_cose">Force Combined</option>
          </select>

          <Button
            size="sm"
            variant={subgraphOnly ? 'primary' : 'secondary'}
            onClick={() => {
              setBlastRadiusOnly(false);
              setSubgraphOnly(!subgraphOnly);
            }}
            disabled={!graph}
          >
            {subgraphOnly ? 'Trigger Subgraph' : 'Full Graph'}
          </Button>

          <Button
            size="sm"
            variant={blastRadiusOnly ? 'primary' : 'secondary'}
            onClick={() => {
              setSubgraphOnly(false);
              setBlastRadiusOnly(!blastRadiusOnly);
            }}
            disabled={!graph}
            title="Show Caller/Callee + CFG/DFG causal blast radius"
          >
            Blast Radius
          </Button>

          <Button
            size="sm"
            variant="ghost"
            title="Zoom in"
            aria-label="Zoom in graph"
            onClick={() => cyRef.current?.zoom((cyRef.current.zoom() || 1) * 1.25)}
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            title="Zoom out"
            aria-label="Zoom out graph"
            onClick={() => cyRef.current?.zoom((cyRef.current.zoom() || 1) * 0.8)}
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            title="Fit graph to screen"
            aria-label="Fit graph"
            onClick={() => cyRef.current?.fit(undefined, 24)}
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </Button>
          {onToggleMaximize && (
            <Button
              size="sm"
              variant="ghost"
              title={isMaximized ? 'Restore panels' : 'Maximize graph'}
              aria-label={isMaximized ? 'Restore panels' : 'Maximize graph'}
              onClick={onToggleMaximize}
            >
              {isMaximized ? (
                <Minimize2 className="h-3.5 w-3.5 text-[#38BDF8]" />
              ) : (
                <Expand className="h-3.5 w-3.5" />
              )}
            </Button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#233248] bg-[#0D1420]/70 px-3 py-1.5">
        <div className="flex flex-wrap items-center gap-1.5">
          {(['AST', 'CFG', 'DFG', 'CALL'] as EdgeFilterGroup[]).map((grp) => {
            const colorMap: Record<EdgeFilterGroup, string> = {
              AST: 'text-[#91A1B8]',
              CFG: 'text-[#38BDF8]',
              DFG: 'text-[#A855F7]',
              CALL: 'text-[#F59E0B]',
            };
            return (
              <button
                key={grp}
                type="button"
                onClick={() => toggleEdgeFilter(grp)}
                className={`rounded border px-2 py-0.5 font-mono text-[10px] transition ${
                  edgeFilters[grp]
                    ? `border-[#233248] bg-[#172235] ${colorMap[grp]}`
                    : 'border-transparent bg-transparent text-[#91A1B8]/40'
                }`}
              >
                {grp}
              </button>
            );
          })}
          {graph && graph.num_nodes > renderLimit && !subgraphOnly && (
            <button
              type="button"
              onClick={() => setRenderLimit((l) => Math.min(graph.num_nodes, l + 100))}
              className="inline-flex items-center gap-1 rounded border border-[#233248] bg-[#172235] px-2 py-0.5 font-mono text-[10px] text-[#38BDF8] hover:bg-[#1E2C45]"
            >
              <PlusCircle className="h-3 w-3" />
              Expand +100
            </button>
          )}
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2 top-1.5 h-3 w-3 text-[#91A1B8]" />
          <input
            type="text"
            aria-label="Search graph node"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Find node..."
            className="w-32 rounded border border-[#233248] bg-[#111B2A] py-0.5 pl-6 pr-2 font-mono text-[11px] text-[#E7EDF6] placeholder-[#91A1B8]/60 focus:border-[#38BDF8] focus:outline-none"
          />
        </div>
      </div>

      {/* Compact Graph Legend */}
      <div className="flex flex-wrap items-center gap-3 border-b border-[#233248]/60 bg-[#090D14] px-3 py-1 font-mono text-[10px] text-[#91A1B8]">
        <span className="flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-[#F43F5E]" /> High Attribution
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-[#F59E0B]" /> KB / Call
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-0.5 w-3 bg-[#38BDF8]" /> CFG
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-0.5 w-3 border-b border-dashed border-[#A855F7]" /> DFG
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-0.5 w-3 bg-[#F43F5E]" /> CF Cut Edge
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-0.5 w-3 bg-[#475569]" /> AST
        </span>
      </div>

      <div className="relative min-h-[300px] flex-1">
        {!graph ? (
          <div className="flex h-full items-center justify-center p-6">
            <EmptyState
              title="No Graph Loaded"
              description="Click Run Audit to parse the C/C++ function with Tree-sitter and inspect AST, CFG, DFG, and Call structures."
            />
          </div>
        ) : (
          <>
            <div ref={containerRef} className="h-full w-full" data-testid="cytoscape-canvas" />
            {minimapDots.length > 0 && (
              <div
                aria-label="Graph minimap"
                onClick={() => cyRef.current?.fit(undefined, 24)}
                title="Graph Minimap (click to fit)"
                className="absolute bottom-3 right-3 h-20 w-28 cursor-pointer rounded-lg border border-[#233248] bg-[#0D1420]/90 p-1.5 shadow-lg"
              >
                <div className="relative h-full w-full">
                  {minimapDots.map((d, idx) => (
                    <span
                      key={idx}
                      className="absolute h-1 w-1 rounded-full"
                      style={{
                        left: `${Math.min(96, Math.max(2, d.x))}%`,
                        top: `${Math.min(96, Math.max(2, d.y))}%`,
                        backgroundColor: d.color,
                      }}
                    />
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {(selectedNode || selectedEdge) && (
        <div className="border-t border-[#233248] bg-[#111B2A] px-3 py-2 text-xs">
          {selectedEdge ? (
            <div className="space-y-1">
              <div className="flex items-center justify-between font-mono">
                <span className="font-semibold text-[#A855F7]">
                  Edge: #{selectedEdge.source} → #{selectedEdge.target}
                </span>
                <StatusBadge tone="info" label={selectedEdge.edge_type} />
              </div>
              <div className="font-mono text-[11px] text-[#91A1B8]">
                Edge attribution score: {(selectedEdge.importance ?? 0).toFixed(4)}
              </div>
            </div>
          ) : (
            selectedNode && (
              <>
                <div className="flex items-center justify-between">
                  <span className="font-mono font-semibold text-[#38BDF8]">
                    Node #{selectedNode.node_id} · {selectedNode.node_type}
                  </span>
                  <span className="font-mono text-[11px] text-[#91A1B8]">
                    L{selectedNode.start_line}–L{selectedNode.end_line}
                  </span>
                </div>
                <div className="mt-1 truncate font-mono text-[11px] text-[#E7EDF6]">
                  {selectedNode.token_repr}
                </div>
                <div className="mt-1.5 flex flex-wrap gap-3 font-mono text-[11px] text-[#91A1B8]">
                  <span>imp: {(selectedNode.importance ?? 0).toFixed(4)}</span>
                  {selectedNode.alpha_c != null && (
                    <span className="text-[#10B981]">
                      alpha_c: {selectedNode.alpha_c.toFixed(4)}
                    </span>
                  )}
                  {selectedNode.alpha_s != null && (
                    <span className="text-[#F59E0B]">
                      alpha_s: {selectedNode.alpha_s.toFixed(4)}
                    </span>
                  )}
                  <span>kb_risk: {selectedNode.kb_risk.toFixed(2)}</span>
                </div>
              </>
            )
          )}
        </div>
      )}
    </div>
  );
}
