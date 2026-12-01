"""Source line mapping and explanation heatmap utilities."""

from __future__ import annotations

from typing import Any, Dict, List


def aggregate_node_scores_to_lines(
    nodes: List[Dict[str, Any]],
    node_scores: List[float],
    total_lines: int,
) -> Dict[int, float]:
    """Map node-level importance or attention scores back to 1-based source lines.

    Uses max-pooling per line so multi-token expressions on a line retain peak signal,
    and ensures every line score stays in [0, 1].
    """
    line_scores: Dict[int, float] = {}
    for node, score in zip(nodes, node_scores):
        start_line = int(node.get("start_line", 1))
        end_line = int(node.get("end_line", start_line))
        # Avoid letting the whole-function root node wash out individual lines
        if node.get("node_type") == "FUNCTION" and (end_line - start_line) > 3:
            continue
        clamped_start = max(1, start_line)
        clamped_end = max(clamped_start, min(total_lines, end_line))
        s_val = float(max(0.0, min(1.0, score)))
        for ln in range(clamped_start, clamped_end + 1):
            prev = line_scores.get(ln, 0.0)
            if s_val > prev:
                line_scores[ln] = s_val
    return dict(sorted(line_scores.items()))


def top_suspicious_lines(
    line_scores: Dict[int, float],
    source_lines: List[str],
    top_k: int = 8,
    min_score: float = 0.05,
) -> List[Dict[str, Any]]:
    """Return ranked suspicious lines with snippets."""
    ranked = sorted(
        [(ln, sc) for ln, sc in line_scores.items() if sc >= min_score],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    out: List[Dict[str, Any]] = []
    for ln, sc in ranked:
        snippet = source_lines[ln - 1].rstrip() if 1 <= ln <= len(source_lines) else ""
        out.append({"line": ln, "score": round(float(sc), 4), "snippet": snippet[:180]})
    return out
