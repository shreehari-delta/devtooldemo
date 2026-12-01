import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  AlertCircle,
  AlertTriangle,
  GitCompare,
  Play,
  Shield,
  Sliders,
  Sparkles,
  Swords,
  Zap,
} from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../../services/apiClient';
import { ProofDrawerTab, useWorkbenchStore } from '../../stores/workbenchStore';
import { StressTestResponse } from '../../types/api';
import { assessSecurityOutcome } from '../../utils/verdict';
import { PatchReviewGate } from './PatchReviewGate';
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  OutcomeBadge,
  StatusBadge,
  Tooltip,
} from '../shared/UI';

const TABS: { id: ProofDrawerTab; label: string }[] = [
  { id: 'verdict', label: 'Verdict' },
  { id: 'explanation', label: 'Explain' },
  { id: 'robustness', label: 'Robustness' },
  { id: 'patchflip', label: 'Patch-Flip' },
  { id: 'redteam', label: 'Red-Team' },
  { id: 'riskdial', label: 'Risk Dial' },
  { id: 'efficiency', label: 'Efficiency' },
  { id: 'honesty', label: 'Honesty' },
];

export function ProofDrawer({ onToast }: { onToast: (msg: string) => void }) {
  const {
    source,
    fixedSource,
    setFixedSource,
    language,
    modelName,
    alpha,
    setAlpha,
    activeTab,
    setActiveTab,
    auditResult,
    stressResult,
    setStressResult,
    patchResult,
    setPatchResult,
    redteamResult,
    setRedteamResult,
    setSelectedLine,
  } = useWorkbenchStore();

  const [selectedTransform, setSelectedTransform] = useState('rename_local_vars');
  const [maxDepth, setMaxDepth] = useState(5);
  const [invariancePair, setInvariancePair] = useState<StressTestResponse[] | null>(null);

  const transformsQuery = useQuery({
    queryKey: ['transforms'],
    queryFn: api.getTransforms,
  });

  const thresholdQuery = useQuery({
    queryKey: ['threshold', modelName, alpha],
    queryFn: () => api.getThreshold(modelName, alpha),
  });

  const modelsQuery = useQuery({
    queryKey: ['models'],
    queryFn: api.getModels,
  });

  const metricsQuery = useQuery({
    queryKey: ['metrics'],
    queryFn: api.getMetrics,
  });

  const stressMut = useMutation({
    mutationFn: () =>
      api.runStressTest({
        source,
        transform_name: selectedTransform,
        language,
        model_name: modelName,
        alpha,
      }),
    onSuccess: (data) => {
      setStressResult(data);
      onToast(`Stress test (${data.transform_name}): ${data.validation_status}`);
    },
  });

  const causalInvarianceMut = useMutation({
    mutationFn: async () => {
      const [renameRes, deadBranchRes] = await Promise.all([
        api.runStressTest({
          source,
          transform_name: 'rename_local_vars',
          language,
          model_name: modelName,
          alpha,
        }),
        api.runStressTest({
          source,
          transform_name: 'insert_dead_branch',
          language,
          model_name: modelName,
          alpha,
        }),
      ]);
      return [renameRes, deadBranchRes];
    },
    onSuccess: (results) => {
      setInvariancePair(results);
      if (results[0]) setStressResult(results[0]);
      onToast('Causal Invariance suite completed (Var Rename + Dead Branch)');
    },
  });

  const patchMut = useMutation({
    mutationFn: () =>
      api.runPatchFlip({
        vulnerable_source: source,
        fixed_source: fixedSource,
        language,
        model_name: modelName,
        alpha,
      }),
    onSuccess: (data) => {
      setPatchResult(data);
      onToast(`Patch comparison complete (Δp=${data.score_diff.toFixed(4)})`);
    },
  });

  const redteamMut = useMutation({
    mutationFn: () =>
      api.runRedTeam({
        source,
        language,
        model_name: modelName,
        alpha,
        max_depth: maxDepth,
        max_attempts: 30,
      }),
    onSuccess: (data) => {
      setRedteamResult(data);
      onToast(
        data.verdict_changed
          ? `Verdict flipped in ${data.minimum_edit_count} benign edits`
          : 'Verdict held under bounded search'
      );
    },
  });

  const activeModelMeta = modelsQuery.data?.models.find((m) => m.name === modelName);
  const activeBenchmark = metricsQuery.data?.benchmarks?.[`cpu_benchmark_${modelName}`];
  const assessment = auditResult ? assessSecurityOutcome(auditResult) : null;

  return (
    <div className="flex h-full flex-col bg-[#0D1420]">
      <div
        className="flex flex-wrap gap-1 border-b border-[#233248] px-2 py-2"
        role="tablist"
        aria-label="Security Findings Tabs"
      >
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={activeTab === t.id}
            type="button"
            onClick={() => setActiveTab(t.id)}
            className={`rounded-md px-2 py-1 text-[11px] font-medium transition focus:outline-none focus:ring-1 focus:ring-[#38BDF8] ${
              activeTab === t.id
                ? 'bg-[#38BDF8]/15 text-[#38BDF8] border border-[#38BDF8]/40'
                : 'text-[#91A1B8] hover:bg-[#172235] hover:text-[#E7EDF6]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {activeTab === 'verdict' && (
          <>
            {!auditResult || !assessment ? (
              <EmptyState
                title="Awaiting Audit"
                description="Run an audit to inspect the model risk score, decision threshold, conformal status, and separate static heuristic findings."
              />
            ) : (
              <>
                <Card className="p-3 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[#91A1B8] flex items-center gap-1">
                      Triage Outcome
                      <Tooltip content="Combines model decision, parser completeness, and static heuristics. Never reports No issue detected if static rules flagged a risk or the graph is partial." />
                    </span>
                    <OutcomeBadge outcome={assessment.outcome} tone={assessment.tone} />
                  </div>

                  <div className="flex items-baseline justify-between">
                    <div>
                      <div className="text-[10px] uppercase text-[#91A1B8]">Model Risk Score</div>
                      <div className="font-mono text-2xl font-bold text-[#E7EDF6]">
                        {(auditResult.probability * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div className="text-right font-mono text-[11px] text-[#91A1B8]">
                      <div>Threshold: {(auditResult.threshold * 100).toFixed(1)}%</div>
                      <div>Raw decision: {auditResult.verdict}</div>
                    </div>
                  </div>

                  <div className="relative h-2 w-full overflow-hidden rounded-full bg-[#172235]">
                    <div
                      className={`h-full transition-all ${
                        assessment.tone === 'vuln'
                          ? 'bg-[#F43F5E]'
                          : assessment.tone === 'warn'
                          ? 'bg-[#F59E0B]'
                          : 'bg-[#10B981]'
                      }`}
                      style={{ width: `${Math.min(100, auditResult.probability * 100)}%` }}
                    />
                    <div
                      title={`Configured decision threshold (${(auditResult.threshold * 100).toFixed(1)}%)`}
                      className="absolute top-0 bottom-0 w-0.5 bg-[#E7EDF6]"
                      style={{ left: `${Math.min(99, auditResult.threshold * 100)}%` }}
                    />
                  </div>

                  {/* Distinct metric separation: Probability vs Threshold vs Uncertainty vs Conformal */}
                  <div className="grid grid-cols-2 gap-1.5 pt-1 font-mono text-[10px]">
                    <div className="rounded border border-[#233248] bg-[#0D1420] px-2 py-1.5">
                      <span className="text-[#91A1B8]">Uncertainty: </span>
                      <span
                        className={
                          assessment.uncertaintyLevel === 'High'
                            ? 'text-[#F59E0B]'
                            : 'text-[#E7EDF6]'
                        }
                      >
                        {assessment.uncertaintyLevel} (Δ {(assessment.decisionMargin * 100).toFixed(1)}%)
                      </span>
                    </div>
                    <div className="rounded border border-[#233248] bg-[#0D1420] px-2 py-1.5">
                      <span className="text-[#91A1B8]">Conformal: </span>
                      <span className="text-[#38BDF8]">
                        {auditResult.calibrated
                          ? `α=${(auditResult.alpha * 100).toFixed(0)}% (${
                              auditResult.calibrated_alarm ? 'Alarm' : 'Below'
                            })`
                          : 'Uncalibrated'}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-1.5 pt-0.5">
                    <StatusBadge tone="info" label={auditResult.model_name} />
                    <StatusBadge tone="muted" label={auditResult.training_status} />
                  </div>
                </Card>

                {assessment.hasConflict && assessment.conflictReason && (
                  <Card className="border-[#F59E0B]/50 bg-[#F59E0B]/10 p-3 text-xs">
                    <div className="flex items-center justify-between gap-1.5 font-semibold text-[#F59E0B]">
                      <span className="flex items-center gap-1.5">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                        Manual Review Required
                      </span>
                      <StatusBadge tone="warn" label="MODEL / STATIC CONFLICT" />
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-[#E7EDF6]">
                      {assessment.conflictReason}
                    </p>
                  </Card>
                )}

                {auditResult.parser_warnings.length > 0 && (
                  <Card className="border-[#F59E0B]/40 bg-[#F59E0B]/10 p-3 text-xs">
                    <div className="font-semibold text-[#F59E0B]">Parser Warnings</div>
                    <ul className="mt-1 list-disc pl-4 space-y-0.5 text-[11px] text-[#E7EDF6]">
                      {auditResult.parser_warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  </Card>
                )}

                <Card className="p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs font-semibold text-[#91A1B8]">
                    <span>Static Heuristic Evidence (Non-ML)</span>
                    <StatusBadge
                      tone={auditResult.static_rule_findings.length > 0 ? 'warn' : 'muted'}
                      label={`${auditResult.static_rule_findings.length} match(es)`}
                    />
                  </div>
                  {auditResult.static_rule_findings.length === 0 ? (
                    <div className="text-xs text-[#91A1B8]">No risky API rules matched.</div>
                  ) : (
                    <div className="space-y-1.5">
                      {auditResult.static_rule_findings.slice(0, 6).map((f: any, idx: number) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => f.line && setSelectedLine(Number(f.line))}
                          className="w-full rounded border border-[#233248] bg-[#0D1420] p-2 text-left text-[11px] hover:border-[#38BDF8]"
                        >
                          <div className="flex items-center justify-between font-mono">
                            <span className="font-semibold text-[#F59E0B]">
                              {f.rule_id} · {f.pattern}
                            </span>
                            <span className="text-[#91A1B8]">
                              L{f.line} · {f.cwe_hint}
                            </span>
                          </div>
                          <div className="mt-0.5 text-[#91A1B8]">{f.explanation}</div>
                        </button>
                      ))}
                    </div>
                  )}
                </Card>

                {auditResult.cwe_hints.length > 0 && (
                  <Card className="p-3 space-y-2">
                    <div className="text-xs font-semibold text-[#91A1B8]">
                      CWE Hints & Suggested Remediation
                    </div>
                    {auditResult.cwe_hints.map((h: any) => (
                      <div
                        key={h.cwe_id}
                        className="rounded border border-[#233248] bg-[#0D1420] p-2 text-[11px] space-y-1"
                      >
                        <div className="flex items-center justify-between font-mono">
                          <span className="font-semibold text-[#F59E0B]">
                            {h.cwe_id} — {h.name}
                          </span>
                          <span className="text-[#91A1B8]">L{(h.lines || []).join(', L')}</span>
                        </div>
                        {h.remediation && (
                          <div className="text-[#10B981]">
                            <strong>Remediation:</strong> {h.remediation}
                          </div>
                        )}
                      </div>
                    ))}
                  </Card>
                )}
              </>
            )}
          </>
        )}

        {activeTab === 'explanation' && (
          <>
            {!auditResult ? (
              <EmptyState
                title="No Explanation Available"
                description="Run an audit to inspect node, edge, and line-level attribution."
              />
            ) : (
              <Card className="p-3 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold flex items-center gap-1.5">
                    <Sparkles className="h-3.5 w-3.5 text-[#38BDF8]" />
                    Graph Attribution
                  </span>
                  <StatusBadge tone="info" label={auditResult.explanation.method} />
                </div>
                <p className="text-[11px] text-[#91A1B8]">{auditResult.explanation.disclaimer}</p>
                <div>
                  <div className="mb-1 text-[11px] font-semibold uppercase text-[#91A1B8]">
                    Important Source Lines
                  </div>
                  {auditResult.explanation.suspicious_lines.length === 0 ? (
                    <div className="text-xs text-[#91A1B8]">No high-attribution lines.</div>
                  ) : (
                    <div className="space-y-1">
                      {auditResult.explanation.suspicious_lines.map((s) => (
                        <button
                          key={s.line}
                          type="button"
                          onClick={() => setSelectedLine(s.line)}
                          className="flex w-full items-center justify-between rounded border border-[#233248] bg-[#0D1420] px-2 py-1 text-left font-mono text-[11px] hover:border-[#38BDF8]"
                        >
                          <span className="truncate text-[#E7EDF6]">
                            L{s.line}: {s.snippet}
                          </span>
                          <span className="ml-2 text-[#F43F5E]">{s.score.toFixed(3)}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <div>
                  <div className="mb-1 text-[11px] font-semibold uppercase text-[#91A1B8]">
                    Important Edges ({auditResult.explanation.important_edges.length})
                  </div>
                  <div className="max-h-40 overflow-y-auto space-y-1">
                    {auditResult.explanation.important_edges.slice(0, 8).map((e: any, idx: number) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between rounded bg-[#0D1420] px-2 py-1 font-mono text-[11px]"
                      >
                        <span>
                          #{e.source} → #{e.target} ({e.edge_type})
                        </span>
                        <span className="text-[#38BDF8]">{Number(e.score).toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {auditResult.explanation.counterfactual && (
                  <div className="rounded-lg border border-[#F43F5E]/40 bg-[#F43F5E]/5 p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] font-semibold text-[#F43F5E]">
                      <span>CFExplainer Minimal Edge Cut</span>
                      <span className="font-mono">
                        {(Number((auditResult.explanation.counterfactual as any).original_prob || 0) * 100).toFixed(1)}%
                        {' → '}
                        {(Number((auditResult.explanation.counterfactual as any).counterfactual_prob || 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="text-[11px] text-[#91A1B8]">
                      Culprit lines:{' '}
                      <span className="font-mono text-[#E7EDF6]">
                        {((auditResult.explanation.counterfactual as any).source_lines || [])
                          .map((ln: number) => `L${ln}`)
                          .join(', ') || 'None isolated'}
                      </span>
                    </div>
                    {((auditResult.explanation.counterfactual as any).minimal_edges || []).slice(0, 4).map((edge: any, i: number) => (
                      <div key={i} className="font-mono text-[10px] text-[#E7EDF6]">
                        Cut #{edge.source}→#{edge.target} ({edge.edge_type}) · L{edge.source_line}→L{edge.target_line}
                      </div>
                    ))}
                  </div>
                )}

                {auditResult.rag && (auditResult.rag as any).triggered && (
                  <div className="rounded-lg border border-[#10B981]/30 bg-[#10B981]/5 p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] font-semibold text-[#10B981]">
                      <span>Selective Local Advisory RAG</span>
                      <span className="font-mono text-[10px]">{String((auditResult.rag as any).provider)}</span>
                    </div>
                    {((auditResult.rag as any).advisories || []).slice(0, 2).map((adv: any, i: number) => (
                      <div key={i} className="rounded bg-[#0D1420] p-2 text-[11px] text-[#E7EDF6]">
                        <div className="font-mono text-[10px] text-[#38BDF8]">{adv.source} (score {adv.score})</div>
                        <div className="mt-0.5 line-clamp-3 text-[#91A1B8]">{adv.content}</div>
                      </div>
                    ))}
                  </div>
                )}
              </Card>
            )}
          </>
        )}

        {activeTab === 'robustness' && (
          <Card className="p-3 space-y-3">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Shield className="h-3.5 w-3.5 text-[#10B981]" />
              Benign Transformation Stress Test
            </div>
            <div className="space-y-2">
              <label className="block text-[11px] text-[#91A1B8]">
                Validated Transformation
                <select
                  aria-label="Select benign transformation"
                  value={selectedTransform}
                  onChange={(e) => setSelectedTransform(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 font-mono text-xs text-[#E7EDF6]"
                >
                  {(transformsQuery.data?.transforms || ['rename_local_vars']).map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </label>
              <Button
                className="w-full"
                loading={stressMut.isPending}
                onClick={() => stressMut.mutate()}
              >
                <Play className="h-3.5 w-3.5" />
                Run Stress Test
              </Button>
              <Button
                variant="secondary"
                className="w-full"
                loading={causalInvarianceMut.isPending}
                onClick={() => causalInvarianceMut.mutate()}
              >
                <Sparkles className="h-3.5 w-3.5 text-[#38BDF8]" />
                Causal Invariance Stress Test (Rename + Dead Branch)
              </Button>
            </div>

            {invariancePair && invariancePair.length > 0 && (
              <div className="space-y-1.5 rounded-lg border border-[#38BDF8]/30 bg-[#0D1420] p-2.5 text-[11px]">
                <div className="font-semibold text-[#38BDF8]">
                  Side-by-Side Causal Invariance Report (ONNX Backend)
                </div>
                {invariancePair.map((r) => (
                  <div
                    key={r.transform_name}
                    className="flex items-center justify-between rounded bg-[#111B2A] px-2 py-1 font-mono"
                  >
                    <span className="text-[#E7EDF6]">{r.transform_name}</span>
                    <span className="text-[#91A1B8]">
                      {(r.original_probability * 100).toFixed(1)}%→{(r.transformed_probability * 100).toFixed(1)}% (Δ{r.score_diff.toFixed(4)})
                    </span>
                    <span className={r.is_stable ? 'text-[#10B981]' : 'text-[#F43F5E]'}>
                      {r.is_stable ? 'INVARIANT' : 'DRIFTED'}
                    </span>
                  </div>
                ))}
              </div>
            )}

            {stressMut.isError && (
              <ErrorBanner
                message={(stressMut.error as Error).message}
                onRetry={() => stressMut.mutate()}
              />
            )}
            {stressMut.isPending && <LoadingSkeleton lines={3} />}

            {stressResult && (
              <div className="space-y-2 border-t border-[#233248] pt-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-[#91A1B8]">Validation</span>
                  <StatusBadge
                    tone={stressResult.validation_status === 'REJECTED' ? 'vuln' : 'safe'}
                    label={stressResult.validation_status}
                  />
                </div>
                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded bg-[#0D1420] p-2">
                    <div className="text-[10px] text-[#91A1B8]">Original</div>
                    <div className="text-sm font-bold">
                      {(stressResult.original_probability * 100).toFixed(2)}%
                    </div>
                    <div className="text-[10px] text-[#91A1B8]">{stressResult.original_verdict}</div>
                  </div>
                  <div className="rounded bg-[#0D1420] p-2">
                    <div className="text-[10px] text-[#91A1B8]">Transformed</div>
                    <div className="text-sm font-bold">
                      {(stressResult.transformed_probability * 100).toFixed(2)}%
                    </div>
                    <div className="text-[10px] text-[#91A1B8]">
                      {stressResult.transformed_verdict}
                    </div>
                  </div>
                </div>
                <div className="flex justify-between font-mono text-[11px]">
                  <span>Score Δ: {stressResult.score_diff.toFixed(5)}</span>
                  <span className={stressResult.is_stable ? 'text-[#10B981]' : 'text-[#F43F5E]'}>
                    {stressResult.is_stable ? 'STABLE' : 'DRIFTED'}
                  </span>
                </div>
                {stressResult.alpha_c_change != null && (
                  <div className="flex justify-between font-mono text-[11px] text-[#91A1B8]">
                    <span>Δ alpha_c: {stressResult.alpha_c_change.toFixed(5)}</span>
                    <span>Δ alpha_s: {(stressResult.alpha_s_change ?? 0).toFixed(5)}</span>
                  </div>
                )}
              </div>
            )}
          </Card>
        )}

        {activeTab === 'patchflip' && (
          <Card className="p-3 space-y-3">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <GitCompare className="h-3.5 w-3.5 text-[#38BDF8]" />
              Vulnerable vs Fixed Patch-Flip
            </div>
            <label className="block text-[11px] text-[#91A1B8]">
              Fixed / Patched C/C++ Source
              <textarea
                aria-label="Fixed source code"
                rows={7}
                value={fixedSource}
                onChange={(e) => setFixedSource(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[#233248] bg-[#0D1420] p-2 font-mono text-[11px] text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
              />
            </label>
            <Button
              className="w-full"
              loading={patchMut.isPending}
              disabled={!fixedSource.trim()}
              onClick={() => patchMut.mutate()}
            >
              <GitCompare className="h-3.5 w-3.5" />
              Compare Vulnerable vs Fixed
            </Button>

            {patchMut.isError && (
              <ErrorBanner
                message={(patchMut.error as Error).message}
                onRetry={() => patchMut.mutate()}
              />
            )}

            {patchResult && (
              <div className="space-y-2 border-t border-[#233248] pt-2 text-xs">
                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded bg-[#0D1420] p-2">
                    <div className="text-[10px] text-[#91A1B8]">Vulnerable</div>
                    <div className="text-sm font-bold text-[#F43F5E]">
                      {(patchResult.vulnerable_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded bg-[#0D1420] p-2">
                    <div className="text-[10px] text-[#91A1B8]">Fixed</div>
                    <div className="text-sm font-bold text-[#10B981]">
                      {(patchResult.fixed_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                </div>
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span>Score Δ: {patchResult.score_diff.toFixed(4)}</span>
                  <StatusBadge
                    tone={patchResult.direction_correct ? 'safe' : 'warn'}
                    label={
                      patchResult.verdict_flipped
                        ? 'VERDICT FLIPPED'
                        : patchResult.direction_correct
                        ? 'SCORE DROPPED'
                        : 'NO DROP'
                    }
                  />
                </div>
                <div className="font-mono text-[11px] text-[#91A1B8]">
                  Changed vuln lines:{' '}
                  {patchResult.changed_lines.vulnerable_changed_lines.join(', ') || 'none'}
                </div>
              </div>
            )}

            <PatchReviewGate onToast={onToast} />
          </Card>
        )}

        {activeTab === 'redteam' && (
          <Card className="p-3 space-y-3">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Swords className="h-3.5 w-3.5 text-[#F59E0B]" />
              Bounded Defensive Search
            </div>
            <p className="text-[11px] text-[#91A1B8]">
              Measures Benign-Transformation Verdict-Flip Rate up to depth K={maxDepth} (no exploit
              generation).
            </p>
            <label className="block text-[11px] text-[#91A1B8]">
              Search Depth Budget (K={maxDepth})
              <input
                type="range"
                min={1}
                max={10}
                value={maxDepth}
                onChange={(e) => setMaxDepth(Number(e.target.value))}
                className="mt-1 w-full accent-[#38BDF8]"
              />
            </label>
            <Button
              className="w-full"
              loading={redteamMut.isPending}
              onClick={() => redteamMut.mutate()}
            >
              <Play className="h-3.5 w-3.5" />
              Run Bounded Search
            </Button>
            {redteamMut.isError && (
              <ErrorBanner
                message={(redteamMut.error as Error).message}
                onRetry={() => redteamMut.mutate()}
              />
            )}
            {redteamResult && (
              <div className="space-y-2 border-t border-[#233248] pt-2 text-xs">
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span>Attempts: {redteamResult.attempts}</span>
                  <span>
                    {redteamResult.verdict_changed
                      ? `Flipped @ ${redteamResult.minimum_edit_count} edits`
                      : 'Held verdict'}
                  </span>
                </div>
                <div className="h-36 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={redteamResult.trajectory}>
                      <CartesianGrid stroke="#233248" strokeDasharray="3 3" />
                      <XAxis dataKey="step" stroke="#91A1B8" fontSize={10} />
                      <YAxis domain={[0, 1]} stroke="#91A1B8" fontSize={10} />
                      <RechartsTooltip />
                      <Line
                        type="monotone"
                        dataKey="probability"
                        name="Model Probability"
                        stroke="#38BDF8"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </Card>
        )}

        {activeTab === 'riskdial' && (
          <Card className="p-3 space-y-3">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Sliders className="h-3.5 w-3.5 text-[#38BDF8]" />
              Conformal Risk Dial
            </div>
            <label className="block text-[11px] text-[#91A1B8]">
              Target False-Alarm Budget α = {(alpha * 100).toFixed(0)}%
              <input
                type="range"
                min={0.01}
                max={0.2}
                step={0.01}
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="mt-1 w-full accent-[#38BDF8]"
              />
            </label>
            <div className="flex gap-1.5">
              {[0.01, 0.05, 0.1, 0.2].map((a) => (
                <Button
                  key={a}
                  size="sm"
                  variant={Math.abs(alpha - a) < 0.005 ? 'primary' : 'secondary'}
                  onClick={() => setAlpha(a)}
                >
                  {(a * 100).toFixed(0)}%
                </Button>
              ))}
            </div>
            {thresholdQuery.data && (
              <div className="space-y-1.5 border-t border-[#233248] pt-2 font-mono text-xs">
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">Calibrated Threshold</span>
                  <span className="font-bold text-[#38BDF8]">
                    {thresholdQuery.data.threshold.toFixed(4)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">Status</span>
                  <span>{thresholdQuery.data.calibrated ? 'CALIBRATED' : '0.50 FALLBACK'}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">Safe Cal Samples</span>
                  <span>{thresholdQuery.data.calibration_sample_count}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">Seen Test FAR</span>
                  <span>{thresholdQuery.data.observed_seen_false_alarm_rate ?? 'N/A'}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">Unseen Test FAR</span>
                  <span>{thresholdQuery.data.observed_unseen_false_alarm_rate ?? 'N/A'}</span>
                </div>
                <p className="pt-1 font-sans text-[11px] text-[#F59E0B]">
                  {thresholdQuery.data.exchangeability_warning}
                </p>
              </div>
            )}
          </Card>
        )}

        {activeTab === 'efficiency' && (
          <Card className="p-3 space-y-2.5 text-xs font-mono">
            <div className="font-sans text-xs font-semibold flex items-center gap-1.5">
              <Zap className="h-3.5 w-3.5 text-[#38BDF8]" />
              Measured Model Efficiency
            </div>
            <div className="flex justify-between">
              <span className="text-[#91A1B8]">Parameters</span>
              <span>
                {activeModelMeta ? activeModelMeta.parameter_count.toLocaleString() : 'N/A'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#91A1B8]">Checkpoint Size</span>
              <span>
                {activeModelMeta
                  ? `${(activeModelMeta.checkpoint_size_bytes / 1024).toFixed(1)} KB`
                  : 'N/A'}
              </span>
            </div>
            {auditResult && (
              <>
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">This Audit Total</span>
                  <span>{auditResult.timings_ms.total_ms.toFixed(2)} ms</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#91A1B8]">Model Forward</span>
                  <span>{auditResult.timings_ms.model_ms.toFixed(2)} ms</span>
                </div>
              </>
            )}
            {activeBenchmark ? (
              <>
                <div className="border-t border-[#233248] pt-2 text-[#91A1B8]">
                  Benchmark (1 Thread / 4 Threads)
                </div>
                <div className="flex justify-between">
                  <span>1T p50 / p95</span>
                  <span>
                    {activeBenchmark.benchmarks.threads_1.end_to_end_p50_ms} /{' '}
                    {activeBenchmark.benchmarks.threads_1.end_to_end_p95_ms} ms
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>4T p50 / p95</span>
                  <span>
                    {activeBenchmark.benchmarks.threads_4.end_to_end_p50_ms} /{' '}
                    {activeBenchmark.benchmarks.threads_4.end_to_end_p95_ms} ms
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>CPU</span>
                  <span className="truncate max-w-[140px]">
                    {activeBenchmark.hardware.cpu_cores_logical} cores
                  </span>
                </div>
              </>
            ) : (
              <div className="font-sans text-[11px] text-[#91A1B8]">
                Run CPU benchmark in Experiments Lab to populate p50/p95 latencies.
              </div>
            )}
          </Card>
        )}

        {activeTab === 'honesty' && (
          <Card className="p-3 space-y-2.5 text-xs">
            <div className="font-semibold flex items-center gap-1.5 text-[#F59E0B]">
              <AlertCircle className="h-3.5 w-3.5" />
              Scientific Honesty & Limitations
            </div>
            <div className="space-y-1.5 text-[#91A1B8]">
              <p>
                <strong className="text-[#E7EDF6]">Training Status:</strong>{' '}
                {activeModelMeta?.training_status || 'Unknown'}
              </p>
              <p>
                <strong className="text-[#E7EDF6]">Known Failure Mode:</strong> Models can still
                false-positive on safe guarded calls (e.g. length-verified strcpy) when API tokens
                dominate.
              </p>
              <p>
                <strong className="text-[#E7EDF6]">Static Analysis Limits:</strong> CFG and DFG are
                intraprocedural approximations; no whole-program pointer aliasing or interprocedural
                proof.
              </p>
              <p>
                <strong className="text-[#E7EDF6]">Explanation Limits:</strong> Attribution scores
                reflect model sensitivity, not causal proof of vulnerability.
              </p>
              <p>
                <strong className="text-[#E7EDF6]">Calibration Limits:</strong> Split-conformal
                bounds can degrade under unseen-project distribution shift.
              </p>
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
