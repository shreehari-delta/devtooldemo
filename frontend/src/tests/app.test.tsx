import React from 'react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../app/App';
import {
  computeAstHierarchicalPositions,
  computeCfgLayeredPositions,
} from '../utils/graphLayout';

// Mock Monaco Editor for jsdom
vi.mock('@monaco-editor/react', () => ({
  default: ({ value, onChange }: { value: string; onChange?: (v: string) => void }) => (
    <textarea
      aria-label="Monaco Source Editor"
      value={value}
      onChange={(e) => onChange?.(e.target.value)}
    />
  ),
}));

// Mock Cytoscape for jsdom
vi.mock('cytoscape', () => ({
  default: () => ({
    on: vi.fn(),
    nodes: () => ({
      unselect: vi.fn(),
      forEach: vi.fn(),
      filter: () => ({ length: 0, select: vi.fn() }),
      map: () => [],
    }),
    elements: () => ({ boundingBox: () => ({ w: 0, h: 0, x1: 0, y1: 0 }) }),
    zoom: () => 1,
    fit: vi.fn(),
    center: vi.fn(),
    destroy: vi.fn(),
  }),
}));

const mockHealth = {
  status: 'ok',
  version: '1.0.0',
  active_model: 'causalgate',
  models_ready: true,
  database_ok: true,
  mandatory_warning:
    'Research prototype. Triage aid, not a replacement for security review. Expect false positives.',
};

const mockSystemStatus = {
  backend_status: 'READY',
  app_version: '1.0.0',
  parser: { ok: true, message: 'Tree-sitter C/C++ operational' },
  model_registry: {
    initialized: true,
    active_model: 'causalgate',
    models: [
      {
        name: 'causalgate',
        state: 'DEMO',
        training_status: 'DEMO (5-minute CPU run)',
        parameter_count: 1060394,
        checkpoint_size_bytes: 4263557,
        checkpoint_sha256: 'abc123',
        dataset_version: '1.0.0',
        self_test_passed: true,
        error_message: null,
        config: {},
      },
    ],
  },
  checkpoint_integrity: { all_verified: true, total_registered: 5 },
  database: { ok: true, schema_version: 1, audit_count: 3 },
  audit_stats: { total_audits: 3, potential_vulnerabilities: 1, avg_latency_ms: 34.5 },
  background_job_running: false,
  dataset: {
    processed_available: true,
    splits_available: true,
    quality_report: {
      dataset_source: 'bstee615/diversevul',
      retained_records: 19969,
      distinct_projects: 705,
      class_distribution: { safe_0: 18819, vulnerable_1: 1150, positive_rate: 0.0576 },
      cwe_distribution_top25: { 'CWE-787': 2391 },
      project_distribution_top20: { linux: 4364 },
    },
    split_summary: {
      leakage_audit: { passed: true },
      unseen_projects: ['projA'],
      split_counts: { train: 12171, val: 1743 },
      split_positive_counts: { train: 718, val: 115 },
    },
  },
  resources: {
    device: 'cpu',
    torch_version: '2.15.0',
    cpu_cores_logical: 16,
    cpu_percent: 12.5,
    ram_percent: 48.0,
    available_ram_gb: 8.5,
    total_ram_gb: 15.7,
    process_rss_mb: 240,
  },
};

function setupFetchMock(opts: { offline?: boolean; conflictAudit?: boolean; modelOnlyVuln?: boolean } = {}) {
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
    if (opts.offline) {
      throw new TypeError('Failed to fetch');
    }
    const url = String(input);
    const jsonResp = (data: unknown) =>
      new Response(JSON.stringify(data), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });

    if (url.includes('/api/health')) return jsonResp(mockHealth);
    if (url.includes('/api/system/status')) return jsonResp(mockSystemStatus);
    if (url.includes('/api/models')) {
      return jsonResp({
        active_model: 'causalgate',
        tokenizer: { source_name: 'bpe_train_only_fallback', vocab_size: 49152 },
        models: mockSystemStatus.model_registry.models,
        training_histories: {},
      });
    }
    if (url.includes('/api/history')) {
      return jsonResp({
        count: 1,
        records: [
          {
            id: 'aud-1',
            timestamp: new Date().toISOString(),
            language: 'c',
            source_hash: 'deadbeef123456',
            model_mode: 'causalgate',
            probability: 0.87,
            verdict: 'POTENTIALLY_VULNERABLE',
            cwe_hint: 'CWE-787',
            processing_time_ms: 34.5,
            parser_warning_count: 0,
            has_retained_source: 0,
            retained_source: null,
          },
        ],
      });
    }
    if (url.includes('/api/metrics')) {
      return jsonResp({ evaluation: {}, benchmarks: {}, recent_experiments: [] });
    }
    if (url.includes('/api/presets')) {
      return jsonResp({
        presets: [
          {
            id: 'cwe-787-oob-write',
            title: 'CWE-787: Out-of-bounds Write (strcpy)',
            cwe: 'CWE-787',
            language: 'c',
            expected_label: 'VULNERABLE',
            provenance: 'Curated',
            educational_explanation: 'Buffer overflow',
            source: 'void f(char *s) { char b[8]; strcpy(b, s); }',
            fixed_source: 'void f(char *s) { char b[8]; snprintf(b, sizeof(b), "%s", s); }',
            flaw_lines: [1],
          },
        ],
        disclaimer: 'Educational only',
      });
    }
    if (url.includes('/api/transforms')) {
      return jsonResp({ transforms: ['rename_local_vars', 'whitespace_reformat'] });
    }
    if (url.includes('/api/threshold')) {
      return jsonResp({
        calibrated: true,
        model_name: 'causalgate',
        alpha: 0.05,
        threshold: 0.7445,
        calibration_sample_count: 250,
        observed_seen_false_alarm_rate: 0.0894,
        observed_unseen_false_alarm_rate: 0.0882,
        warning: null,
        exchangeability_warning: 'Exchangeability caveat',
        supported_alphas: [0.01, 0.05, 0.1, 0.2],
      });
    }
    if (url.includes('/api/checkpoints')) {
      return jsonResp({ count: 0, checkpoints: [] });
    }
    if (url.includes('/api/engineer/samples')) {
      return jsonResp({
        samples: [
          {
            id: 'py_syntax_and_logic',
            title: 'Python Syntax + ZeroDivision Logic Bug',
            category: 'syntax_and_runtime',
            description: 'Missing colon and ZeroDivisionError',
            path: 'data/engineer_samples/py_syntax_and_logic',
            files: ['calculator.py', 'test_calculator.py'],
          },
        ],
      });
    }
    if (url.includes('/api/engineer/file')) {
      return jsonResp({
        project_path: 'data/engineer_samples/py_syntax_and_logic',
        file: 'calculator.py',
        language: 'python',
        content: 'def safe_divide(a, b)\n    return a / b\n',
      });
    }
    if (url.includes('/api/engineer/sessions')) {
      return jsonResp({ sessions: [] });
    }
    if (url.includes('/api/ai/settings')) {
      return jsonResp({
        routing_mode: 'auto',
        preference: 'local_first',
        privacy_mode: 'redacted_cloud',
        ollama_url: 'http://127.0.0.1:11434',
        ollama_model: 'qwen2.5-coder:7b',
        providers: {
          ollama: { configured: true },
          openai: { configured: false },
          gemini: { configured: false },
          anthropic: { configured: false },
        },
      });
    }
    if (url.includes('/api/build-studio/projects')) {
      return jsonResp({ projects: [] });
    }
    if (url.includes('/api/engineer/repair')) {
      return jsonResp({
        session_id: 'eng-sess-1',
        source_dir: 'data/engineer_samples/py_syntax_and_logic',
        final_status: 'VERIFIED',
        can_apply: true,
        applied: false,
        project_context: {
          file_count: 2,
          languages: ['python'],
          test_files: ['test_calculator.py'],
          project_fingerprint: 'abcd1234efgh5678',
          dependencies: [{ name: 'torch', spec: '>=2.0.0', source: 'requirements.txt', line: 1 }],
          dependency_intel: {
            declared: [{ name: 'torch', spec: '>=2.0.0' }],
            installed: [{ package: 'torch', version: '2.15.0+cpu' }],
            runtime_imported: [{ package: 'torch', locations: ['calculator.py:1'] }],
            transitive: [{ package: 'sympy', installed_version: '1.14' }],
            missing: [],
            conflicts: [],
          },
          context_graph: { num_nodes: 5, num_edges: 3 },
        },
        error_analysis: [
          {
            error_id: 'ERR-001',
            affected_file: 'calculator.py',
            line: 1,
            col: 41,
            category: 'SYNTAX_ERROR',
            confirmed_status: 'CONFIRMED',
            root_cause: 'Invalid syntax in calculator.py',
            supporting_evidence: 'Parser diagnostic L1:41',
            confidence: 'HIGH (direct diagnostic match)',
          },
        ],
        attempts: [
          {
            attempt: 1,
            strategy: 'sequential_syntax_error',
            note: 'Inserted missing colon',
            gate_status: 'FAILED',
            review_decision: 'REJECTED',
            tests_summary: '1 passed, 1 failed',
          },
          {
            attempt: 2,
            strategy: 'sequential_runtime_or_logic_error',
            note: 'Added explicit zero-divisor ValueError guard',
            gate_status: 'VERIFIED',
            review_decision: 'APPROVED',
            tests_summary: '2 passed, 0 failed (exit=0)',
          },
        ],
        code_diffs: [
          {
            file: 'calculator.py',
            original_sha256: '1111aaaa',
            patched_sha256: '2222bbbb',
            original_source: 'def safe_divide(a, b)\n    return a / b\n',
            modified_source: 'def safe_divide(a, b):\n    if b == 0:\n        raise ValueError("Division by zero")\n    return a / b\n',
            unified_diff: '--- a/calculator.py\n+++ b/calculator.py',
          },
        ],
        model_compatibility: {
          baseline: { invariants: { architecture_signatures: [] } },
          post_patch: { status: 'NOT_APPLICABLE', detail: 'No ML framework imports or weights in project.' },
        },
        validation: {
          parse: { passed: true },
          build: { status: 'PASS', detail: 'Compiled 2 Python module(s) cleanly.' },
          targeted_tests: { status: 'PASS', detail: '2 passed, 0 failed (exit=0)' },
          security: { status: 'PASS' },
        },
        regression: {
          passed: true,
          status: 'PASS',
          classification: 'clean_pass',
          baseline_passed: 0,
          after_passed: 2,
          detail: 'All 2 tests pass',
        },
        independent_review: {
          decision: 'APPROVED',
          concerns: [],
          summary: 'Independent review passed with zero regressions.',
        },
        acceptance_gate: {
          final_status: 'VERIFIED',
          can_apply_to_original: true,
          checklist: {
            parse_ok: { passed: true, status: 'PASS', detail: 'OK' },
            regression_no_new_failures: { passed: true, status: 'PASS', detail: 'OK' },
          },
        },
      });
    }
    if (url.includes('/api/approvals/demo-approval')) {
      return jsonResp({
        approval_id: 'demo-approval',
        status: 'VERIFIED_READY',
        language: 'c',
        original_source: 'strcpy(buf, s);',
        patched_source: 'snprintf(buf, sizeof(buf), "%s", s);',
        verification: {
          vulnerable_probability: 0.85,
          patched_probability: 0.12,
          vulnerable_verdict: 'POTENTIALLY_VULNERABLE',
          patched_verdict: 'Likely Benign',
          verified_safe: true,
        },
        firewall: { masked_count: 1 },
      });
    }
    if (url.includes('/api/dataset/status')) {
      return jsonResp(mockSystemStatus.dataset);
    }
    if (url.includes('/api/audit')) {
      const isConflict = Boolean(opts.conflictAudit);
      const isModelOnly = Boolean(opts.modelOnlyVuln);
      const hasStatic = !isModelOnly;
      return jsonResp({
        request_id: 'req-1',
        audit_id: 'aud-1',
        history_saved: true,
        mandatory_warning: mockHealth.mandatory_warning,
        model_name: 'causalgate',
        model_state: 'DEMO',
        training_status: 'DEMO (5-minute CPU run)',
        language: 'c',
        source_hash: 'deadbeef',
        probability: isConflict ? 0.36 : 0.87,
        logit: isConflict ? -0.57 : 1.9,
        verdict: isConflict ? 'SAFE' : 'POTENTIALLY_VULNERABLE',
        threshold: 0.7445,
        calibrated: true,
        calibrated_alarm: !isConflict,
        alpha: 0.05,
        cwe_hints: hasStatic
          ? [
              {
                cwe_id: 'CWE-787',
                name: 'Out-of-bounds Write',
                lines: [1],
                remediation: 'Use bounded snprintf.',
              },
            ]
          : [],
        model_finding: {
          verdict: isConflict ? 'SAFE' : 'POTENTIALLY_VULNERABLE',
          probability: isConflict ? 0.36 : 0.87,
        },
        static_rule_findings: hasStatic
          ? [
              {
                rule_id: 'KB-001',
                pattern: 'strcpy',
                cwe_hint: 'CWE-787',
                line: 1,
                explanation: 'Unbounded strcpy.',
              },
            ]
          : [],
        combined_evidence: { summary: 'test' },
        parser_warnings: [],
        is_partial_graph: false,
        timings_ms: { total_ms: 12.4, model_ms: 4.1 },
        graph: {
          num_nodes: 2,
          num_edges: 1,
          is_partial: false,
          functions: [],
          nodes: [
            {
              node_id: 0,
              node_type: 'FUNCTION',
              ts_type: 'function_definition',
              token_repr: 'f',
              start_line: 1,
              end_line: 1,
              start_col: 0,
              end_col: 10,
              ast_depth: 0,
              cfg_depth: 0,
              degree: 1,
              kb_risk: 0.9,
              kb_rule_ids: ['KB-001'],
              alpha_c: 0.7,
              alpha_s: 0.3,
              importance: 0.9,
            },
          ],
          edges: [{ source: 0, target: 0, edge_type: 'AST_CHILD', importance: 0.8 }],
        },
        explanation: {
          available: true,
          method: 'Gradient x Input + CausalGate alpha_c',
          warnings: [],
          disclaimer: 'Interpretation only',
          node_scores: [0.9],
          edge_scores: [0.8],
          line_scores: { '1': 0.9 },
          suspicious_lines: [{ line: 1, score: 0.9, snippet: 'strcpy(b, s);' }],
          important_nodes: [],
          important_edges: [],
          trigger_subgraph_nodes: [0],
        },
      });
    }
    return jsonResp({});
  }) as unknown as typeof fetch;
}

describe('Graph Layout Engine', () => {
  it('computes multi-row hierarchical AST and layered CFG positions (never single horizontal row)', () => {
    const nodes = [
      { node_id: 0, node_type: 'FUNCTION', ts_type: 'function_definition', token_repr: 'f', start_line: 1, end_line: 5, start_col: 0, end_col: 1, ast_depth: 0, cfg_depth: 0, degree: 2, kb_risk: 0, kb_rule_ids: [] },
      { node_id: 1, node_type: 'IF', ts_type: 'if_statement', token_repr: 'if', start_line: 2, end_line: 4, start_col: 4, end_col: 5, ast_depth: 1, cfg_depth: 1, degree: 2, kb_risk: 0, kb_rule_ids: [] },
      { node_id: 2, node_type: 'CALL_EXPRESSION', ts_type: 'call_expression', token_repr: 'strcpy', start_line: 3, end_line: 3, start_col: 8, end_col: 14, ast_depth: 2, cfg_depth: 2, degree: 1, kb_risk: 0.9, kb_rule_ids: ['KB-001'] },
      { node_id: 3, node_type: 'RETURN', ts_type: 'return_statement', token_repr: 'return', start_line: 4, end_line: 4, start_col: 4, end_col: 10, ast_depth: 1, cfg_depth: 2, degree: 1, kb_risk: 0, kb_rule_ids: [] },
    ];
    const edges = [
      { source: 0, target: 1, edge_type: 'AST_CHILD' },
      { source: 1, target: 2, edge_type: 'AST_CHILD' },
      { source: 0, target: 3, edge_type: 'AST_CHILD' },
    ];

    const astPos = computeAstHierarchicalPositions(nodes, edges);
    const astYs = new Set(Object.values(astPos).map((p) => p.y));
    expect(astYs.size).toBe(3);

    const cfgPos = computeCfgLayeredPositions(nodes, edges);
    const cfgYs = new Set(Object.values(cfgPos).map((p) => p.y));
    expect(cfgYs.size).toBe(3);
  });
});

describe('CausalGate Frontend', () => {
  beforeEach(() => {
    window.history.pushState({}, '', '/');
  });

  it('renders operational overview metrics and quick-start presets from backend status', async () => {
    setupFetchMock();
    render(<App />);
    expect(
      await screen.findByText(/Research prototype\. Triage aid, not a replacement for security review/i)
    ).toBeInTheDocument();
    expect(await screen.findByText(/19,969/i)).toBeInTheDocument();
    expect(await screen.findByText(/Quick-Start Sample Cases/i)).toBeInTheDocument();
  });

  it('shows backend offline screen when API is unreachable', async () => {
    setupFetchMock({ offline: true });
    render(<App />);
    expect(
      await screen.findByText(/CausalGate Backend Offline/i, {}, { timeout: 4000 })
    ).toBeInTheDocument();
  });

  it('enforces Review required and displays Evidence Conflict when model score is below threshold but KB flagged a risk', async () => {
    setupFetchMock({ conflictAudit: true });
    render(<App />);
    fireEvent.click(await screen.findByRole('link', { name: /Workbench/i }));

    const runBtn = await screen.findByRole('button', { name: /Run Audit/i });
    fireEvent.click(runBtn);

    await waitFor(() => {
      expect(screen.getByText(/36\.00%/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/^Review required$/i)).toBeInTheDocument();
    expect(screen.getByText(/^Manual Review Required$/i)).toBeInTheDocument();
  });

  it('shows model verdict honestly with Manual Review Required when model flags code but static analysis finds no issue', async () => {
    setupFetchMock({ modelOnlyVuln: true });
    render(<App />);
    fireEvent.click(await screen.findByRole('link', { name: /Workbench/i }));

    const runBtn = await screen.findByRole('button', { name: /Run Audit/i });
    fireEvent.click(runBtn);

    await waitFor(() => {
      expect(screen.getByText(/87\.00%/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Potential vulnerability/i)).toBeInTheDocument();
    expect(screen.getByText(/Manual Review Required/i)).toBeInTheDocument();
    expect(screen.getByText(/No risky API rules matched/i)).toBeInTheDocument();
  });

  it('navigates across Experiments Lab, Model Lab, Audit History, and System Health', async () => {
    setupFetchMock();
    render(<App />);

    fireEvent.click(await screen.findByRole('link', { name: /Experiments Lab/i }));
    expect(await screen.findByText(/A\. Dataset Intelligence/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('link', { name: /Model Lab/i }));
    expect(await screen.findByText(/Architecture Overview/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('link', { name: /Audit History/i }));
    expect(await screen.findByText(/deadbeef1234/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('link', { name: /System Health/i }));
    expect(await screen.findByText(/CONNECTED/i)).toBeInTheDocument();
  });

  it('displays Trust Boundary bar in Workbench and renders Mobile Approval Gate view', async () => {
    setupFetchMock();
    render(<App />);
    fireEvent.click(await screen.findByRole('link', { name: /Workbench/i }));
    expect(
      await screen.findByText(/TRUST BOUNDARY: ON-DEVICE · 0 NETWORK CALLS/i)
    ).toBeInTheDocument();

    window.history.pushState({}, '', '/approve/demo-approval?token=abc123');
    render(<App />);
    expect(await screen.findByText(/Patch Approval Gate/i)).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: /Approve Patch/i })).toBeInTheDocument();
  });

  it('navigates to Adaptive Engineer and renders reference layout and repair gate outputs', async () => {
    setupFetchMock();
    render(<App />);
    fireEvent.click(await screen.findByRole('link', { name: /Adaptive Engineer/i }));
    expect(await screen.findByText(/NEW: Input Code to Test/i)).toBeInTheDocument();
    expect(await screen.findByText(/Original Code/i)).toBeInTheDocument();
    expect(await screen.findByText(/Optimized Code/i)).toBeInTheDocument();
    expect(await screen.findByText(/Which part of this code would you like me to analyse and improve\?/i)).toBeInTheDocument();

    const runBtn = await screen.findByRole('button', { name: /Run Repair & Verify/i });
    fireEvent.click(runBtn);

    expect(await screen.findByText(/Root Cause Summary/i)).toBeInTheDocument();
    expect(await screen.findByText(/FINAL STATUS: VERIFIED/i)).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: /Test Results/i })).toBeInTheDocument();
  });

  it('navigates to Autonomous Build Studio and renders provider settings and build controls', async () => {
    setupFetchMock();
    render(<App />);
    fireEvent.click(await screen.findByRole('link', { name: /Build Studio/i }));
    expect(await screen.findByText(/CausalGate Autonomous Build Studio/i)).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: /AI Providers & Router Settings/i })).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: /Generate & Verify Project/i })).toBeInTheDocument();
  });
});
