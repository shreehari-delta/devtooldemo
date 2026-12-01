import { z } from 'zod';

export const ApiErrorSchema = z.object({
  error_code: z.string(),
  message: z.string(),
  request_id: z.string().nullable().optional(),
  recoverable: z.boolean().optional(),
  stage: z.string().optional(),
  details: z.record(z.unknown()).optional(),
});

export type ApiErrorPayload = z.infer<typeof ApiErrorSchema>;

export const HealthResponseSchema = z.object({
  status: z.string(),
  version: z.string(),
  active_model: z.string().nullable(),
  models_ready: z.boolean(),
  database_ok: z.boolean(),
  mandatory_warning: z.string(),
});
export type HealthResponse = z.infer<typeof HealthResponseSchema>;

export const GraphNodeSchema = z.object({
  node_id: z.number(),
  node_type: z.string(),
  ts_type: z.string(),
  token_repr: z.string(),
  start_line: z.number(),
  end_line: z.number(),
  start_col: z.number(),
  end_col: z.number(),
  ast_depth: z.number(),
  cfg_depth: z.number(),
  degree: z.number(),
  kb_risk: z.number(),
  kb_rule_ids: z.array(z.string()),
  alpha_c: z.number().nullable().optional(),
  alpha_s: z.number().nullable().optional(),
  importance: z.number().nullable().optional(),
});
export type GraphNodeDTO = z.infer<typeof GraphNodeSchema>;

export const GraphEdgeSchema = z.object({
  source: z.number(),
  target: z.number(),
  edge_type: z.string(),
  importance: z.number().nullable().optional(),
});
export type GraphEdgeDTO = z.infer<typeof GraphEdgeSchema>;

export const AuditResponseSchema = z.object({
  request_id: z.string(),
  audit_id: z.string().nullable().optional(),
  history_saved: z.boolean(),
  mandatory_warning: z.string(),
  model_name: z.string(),
  model_state: z.string(),
  training_status: z.string(),
  language: z.string(),
  source_hash: z.string(),
  probability: z.number(),
  logit: z.number(),
  verdict: z.string(),
  threshold: z.number(),
  calibrated: z.boolean(),
  calibrated_alarm: z.boolean(),
  alpha: z.number(),
  cwe_hints: z.array(z.record(z.any())),
  model_finding: z.record(z.any()),
  static_rule_findings: z.array(z.record(z.any())),
  combined_evidence: z.record(z.any()),
  parser_warnings: z.array(z.string()),
  is_partial_graph: z.boolean(),
  timings_ms: z.record(z.number()),
  telemetry: z.record(z.any()).optional(),
  firewall: z.record(z.any()).optional(),
  rag: z.record(z.any()).optional(),
  graph: z.object({
    num_nodes: z.number(),
    num_edges: z.number(),
    is_partial: z.boolean(),
    functions: z.array(z.record(z.any())),
    nodes: z.array(GraphNodeSchema),
    edges: z.array(GraphEdgeSchema),
  }),
  explanation: z.object({
    available: z.boolean(),
    method: z.string(),
    warnings: z.array(z.string()),
    disclaimer: z.string(),
    node_scores: z.array(z.number()),
    edge_scores: z.array(z.number()),
    line_scores: z.record(z.number()),
    suspicious_lines: z.array(
      z.object({
        line: z.number(),
        score: z.number(),
        snippet: z.string(),
      })
    ),
    important_nodes: z.array(z.record(z.any())),
    important_edges: z.array(z.record(z.any())),
    trigger_subgraph_nodes: z.array(z.number()),
    counterfactual: z.record(z.any()).nullable().optional(),
  }),
});
export type AuditResponse = z.infer<typeof AuditResponseSchema>;

export interface FirewallPreviewResponse {
  request_id: string;
  travels_to_agent: {
    sanitized_slice: string;
    line_range: string;
    cwe_hints: string[];
    redacted_secret_placeholders: string[];
    char_count: number;
  };
  stays_private_locally: {
    total_lines: number;
    omitted_lines: number;
    secret_findings_count: number;
    secret_kinds: string[];
    raw_source_retained_on_device: boolean;
    ast_cfg_dfg_tensor_stays_local: boolean;
  };
  firewall: {
    sanitized_text: string;
    had_secrets: boolean;
    masked_count: number;
    findings: { placeholder: string; kind: string; line: number; preview_redacted: string }[];
  };
}

export interface VerifyPatchResponse {
  request_id: string;
  model_name: string;
  vulnerable_probability: number;
  patched_probability: number;
  score_diff: number;
  vulnerable_verdict: string;
  patched_verdict: string;
  verdict_flipped: boolean;
  direction_correct: boolean;
  patched_static_findings_count: number;
  patched_static_findings: Record<string, any>[];
  verified_safe: boolean;
  changed_lines: Record<string, any>;
  telemetry: Record<string, any>;
}

export const StressTestResponseSchema = z.object({
  request_id: z.string(),
  transform_name: z.string(),
  applied: z.boolean(),
  validation_status: z.string(),
  validation_details: z.string(),
  transformation_details: z.record(z.any()),
  original_source: z.string(),
  transformed_source: z.string(),
  original_probability: z.number(),
  transformed_probability: z.number(),
  original_verdict: z.string(),
  transformed_verdict: z.string(),
  score_diff: z.number(),
  verdict_changed: z.boolean(),
  is_stable: z.boolean(),
  alpha_c_change: z.number().nullable().optional(),
  alpha_s_change: z.number().nullable().optional(),
});
export type StressTestResponse = z.infer<typeof StressTestResponseSchema>;

export const PatchFlipResponseSchema = z.object({
  request_id: z.string(),
  model_name: z.string(),
  vulnerable_probability: z.number(),
  fixed_probability: z.number(),
  score_diff: z.number(),
  vulnerable_verdict: z.string(),
  fixed_verdict: z.string(),
  verdict_flipped: z.boolean(),
  direction_correct: z.boolean(),
  changed_lines: z.object({
    vulnerable_changed_lines: z.array(z.number()),
    fixed_changed_lines: z.array(z.number()),
    hunks: z.array(z.record(z.any())),
  }),
});
export type PatchFlipResponse = z.infer<typeof PatchFlipResponseSchema>;

export const RedTeamResponseSchema = z.object({
  request_id: z.string(),
  model_name: z.string(),
  metric_name: z.string(),
  search_budget: z.record(z.any()),
  elapsed_ms: z.number(),
  attempts: z.number(),
  accepted_transformations: z.number(),
  rejected_transformations: z.number(),
  minimum_edit_count: z.number().nullable().optional(),
  verdict_changed: z.boolean(),
  original_score: z.number(),
  modified_score: z.number(),
  original_verdict: z.string(),
  modified_verdict: z.string(),
  edit_sequence: z.array(z.record(z.any())),
  trajectory: z.array(z.record(z.any())),
  asr_curve: z.array(z.record(z.any())),
  random_baseline: z.record(z.any()),
  modified_source: z.string(),
});
export type RedTeamResponse = z.infer<typeof RedTeamResponseSchema>;

export interface PresetItem {
  id: string;
  title: string;
  cwe: string;
  language: 'c' | 'cpp';
  expected_label: string;
  provenance: string;
  educational_explanation: string;
  source: string;
  fixed_source: string | null;
  flaw_lines: number[];
}

export interface ThresholdResponse {
  calibrated: boolean;
  model_name: string;
  alpha: number;
  threshold: number;
  calibration_sample_count: number;
  observed_seen_false_alarm_rate: number | null;
  observed_unseen_false_alarm_rate: number | null;
  warning: string | null;
  exchangeability_warning: string;
  supported_alphas: number[];
}

export interface ModelSummary {
  name: string;
  state: string;
  training_status: string;
  parameter_count: number;
  checkpoint_size_bytes: number;
  checkpoint_sha256: string | null;
  dataset_version: string;
  self_test_passed: boolean;
  error_message: string | null;
  config: Record<string, any>;
}

export interface AuditHistoryRecord {
  id: string;
  timestamp: string;
  language: string;
  source_hash: string;
  model_mode: string;
  probability: number;
  verdict: string;
  cwe_hint: string | null;
  processing_time_ms: number;
  parser_warning_count: number;
  has_retained_source: number | boolean;
  retained_source: string | null;
}
