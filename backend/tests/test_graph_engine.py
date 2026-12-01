"""Unit tests for Tree-sitter parsing, AST/CFG/DFG graph construction, and PyG encoding."""

from __future__ import annotations

import pytest

from backend.app.core.exceptions import CausalGateError
from backend.app.pipeline.feature_encoder import CodeTokenizer, EDGE_ATTR_DIM, POS_ENC_DIM, SEC_FEAT_DIM, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder


SAMPLE_C = """
#include <string.h>
void copy_input(char *src, int flag) {
    char buf[16];
    int i = 0;
    if (flag > 0) {
        strcpy(buf, src);
    } else {
        buf[0] = '\\0';
    }
    for (i = 0; i < 4; i++) {
        buf[i] = src[i];
    }
    return;
}
"""


def test_ast_cfg_dfg_call_edges_and_line_mapping() -> None:
    builder = GraphBuilder()
    graph = builder.build_from_source(SAMPLE_C, language="c")

    assert graph.num_nodes > 15
    assert graph.num_edges > 15
    assert len(graph.functions) == 1
    assert graph.functions[0].name == "copy_input"

    edge_types = {e["edge_type"] for e in graph.edges}
    assert "AST_CHILD" in edge_types
    assert "CFG_TRUE" in edge_types
    assert "CFG_FALSE" in edge_types
    assert "CFG_LOOP_BACK" in edge_types
    assert "CFG_RETURN" in edge_types
    assert "DFG_DEF_USE" in edge_types
    assert "CALL_SITE" in edge_types

    # Check line mappings are 1-based and within source lines
    for node in graph.nodes:
        assert 1 <= node["start_line"] <= node["end_line"] <= graph.total_lines

    # KB should flag strcpy
    assert any(m.pattern == "strcpy" for m in graph.kb_matches)


def test_malformed_code_produces_partial_graph_with_warnings() -> None:
    malformed = "void broken(int x { if (x > 0) { strcpy(a, b ; }"
    builder = GraphBuilder()
    graph = builder.build_from_source(malformed, language="c")
    assert graph.is_partial is True
    assert len(graph.parser_warnings) > 0
    assert graph.num_nodes >= 1


def test_empty_source_raises_validation_error() -> None:
    builder = GraphBuilder()
    with pytest.raises(CausalGateError):
        builder.build_from_source("   \n  ", language="c")


def test_large_code_respects_node_cap() -> None:
    stmts = "\n".join(f"    x += {i};" for i in range(250))
    large_fn = f"int big(int x) {{\n{stmts}\n    return x;\n}}"
    builder = GraphBuilder(max_nodes=80, max_edges=200)
    graph = builder.build_from_source(large_fn, language="c")
    assert graph.num_nodes <= 80
    assert graph.num_edges <= 200
    assert graph.is_partial is True


def test_feature_encoder_produces_valid_pyg_tensors() -> None:
    builder = GraphBuilder()
    graph = builder.build_from_source(SAMPLE_C, language="c")
    tok = CodeTokenizer.load_or_create()
    encoder = GraphFeatureEncoder(tok)
    data = encoder.encode(graph, label=1)

    assert data.node_tokens.shape == (graph.num_nodes, 8)
    assert data.node_token_mask.shape == (graph.num_nodes, 8)
    assert data.x_sec.shape == (graph.num_nodes, SEC_FEAT_DIM)
    assert data.pos_enc.shape == (graph.num_nodes, POS_ENC_DIM)
    assert data.edge_index.shape == (2, graph.num_edges)
    assert data.edge_attr.shape == (graph.num_edges, EDGE_ATTR_DIM)
    assert int(data.edge_index.min()) >= 0
    assert int(data.edge_index.max()) < graph.num_nodes
    assert float(data.y.item()) == 1.0
