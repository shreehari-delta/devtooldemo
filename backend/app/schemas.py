"""Pydantic request and response schemas (single source of truth for API contracts)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: Optional[str] = None
    recoverable: bool = True
    stage: str
    details: Dict[str, Any] = Field(default_factory=dict)


class AuditRequest(BaseModel):
    source: str = Field(..., min_length=1, description="C/C++ source code to audit")
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    include_explanation: bool = Field(default=True)
    explanation_method: str = Field(
        default="gradient", pattern="^(gradient|gnn_explainer|counterfactual)$"
    )
    retain_source: Optional[bool] = Field(
        default=None,
        description="Explicitly retain source in audit history; defaults to server privacy policy (false).",
    )


class GraphNodeDTO(BaseModel):
    node_id: int
    node_type: str
    ts_type: str
    token_repr: str
    start_line: int
    end_line: int
    start_col: int
    end_col: int
    ast_depth: int
    cfg_depth: int
    degree: int
    kb_risk: float
    kb_rule_ids: List[str] = Field(default_factory=list)
    alpha_c: Optional[float] = None
    alpha_s: Optional[float] = None
    importance: Optional[float] = None


class GraphEdgeDTO(BaseModel):
    source: int
    target: int
    edge_type: str
    importance: Optional[float] = None


class GraphDTO(BaseModel):
    num_nodes: int
    num_edges: int
    is_partial: bool
    functions: List[Dict[str, Any]] = Field(default_factory=list)
    nodes: List[GraphNodeDTO]
    edges: List[GraphEdgeDTO]


class AuditResponse(BaseModel):
    request_id: str
    audit_id: Optional[str] = None
    history_saved: bool = True
    mandatory_warning: str
    model_name: str
    model_state: str
    training_status: str
    language: str
    source_hash: str
    probability: float
    logit: float
    verdict: str
    threshold: float
    calibrated: bool
    calibrated_alarm: bool
    alpha: float
    cwe_hints: List[Dict[str, Any]] = Field(default_factory=list)
    model_finding: Dict[str, Any]
    static_rule_findings: List[Dict[str, Any]] = Field(default_factory=list)
    combined_evidence: Dict[str, Any]
    parser_warnings: List[str] = Field(default_factory=list)
    is_partial_graph: bool
    timings_ms: Dict[str, float]
    telemetry: Dict[str, Any] = Field(default_factory=dict)
    firewall: Dict[str, Any] = Field(default_factory=dict)
    rag: Dict[str, Any] = Field(default_factory=dict)
    graph: GraphDTO
    explanation: Dict[str, Any]


class StressTestRequest(BaseModel):
    source: str = Field(..., min_length=1)
    transform_name: str = Field(default="rename_local_vars")
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    variant: int = Field(default=0, ge=0, le=100)


class StressTestResponse(BaseModel):
    request_id: str
    transform_name: str
    applied: bool
    validation_status: str
    validation_details: str
    transformation_details: Dict[str, Any]
    original_source: str
    transformed_source: str
    original_probability: float
    transformed_probability: float
    original_verdict: str
    transformed_verdict: str
    score_diff: float
    verdict_changed: bool
    is_stable: bool
    alpha_c_change: Optional[float] = None
    alpha_s_change: Optional[float] = None


class PatchFlipRequest(BaseModel):
    vulnerable_source: str = Field(..., min_length=1)
    fixed_source: str = Field(..., min_length=1)
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class PatchFlipResponse(BaseModel):
    request_id: str
    model_name: str
    vulnerable_probability: float
    fixed_probability: float
    score_diff: float
    vulnerable_verdict: str
    fixed_verdict: str
    verdict_flipped: bool
    direction_correct: bool
    changed_lines: Dict[str, Any]


class VerifyPatchRequest(BaseModel):
    vulnerable_source: str = Field(..., min_length=1)
    patched_source: str = Field(..., min_length=1)
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class FirewallPreviewRequest(BaseModel):
    source: str = Field(..., min_length=1)
    suspicious_lines: List[int] = Field(default_factory=list)
    cwe_hints: List[str] = Field(default_factory=list)
    include_full_source: bool = Field(default=False)


class RagLookupRequest(BaseModel):
    code_slice: str = Field(..., min_length=1)
    is_flagged: bool = Field(default=True)
    cwe_hints: List[str] = Field(default_factory=list)
    use_ollama: bool = Field(default=False)


class RedTeamRequest(BaseModel):
    source: str = Field(..., min_length=1)
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    max_depth: int = Field(default=6, ge=1, le=10)
    max_attempts: int = Field(default=32, ge=1, le=80)


class RedTeamResponse(BaseModel):
    request_id: str
    model_name: str
    metric_name: str
    search_budget: Dict[str, Any]
    elapsed_ms: float
    attempts: int
    accepted_transformations: int
    rejected_transformations: int
    minimum_edit_count: Optional[int] = None
    verdict_changed: bool
    original_score: float
    modified_score: float
    original_verdict: str
    modified_verdict: str
    edit_sequence: List[Dict[str, Any]]
    trajectory: List[Dict[str, Any]]
    asr_curve: List[Dict[str, Any]]
    random_baseline: Dict[str, Any]
    modified_source: str


class ExperimentRunRequest(BaseModel):
    experiment_type: str = Field(..., pattern="^(cpu_benchmark|calibrate)$")
    model_name: str = Field(default="causalgate")
    target_functions: int = Field(default=50, ge=10, le=200)
    warmup_runs: int = Field(default=10, ge=2, le=20)
