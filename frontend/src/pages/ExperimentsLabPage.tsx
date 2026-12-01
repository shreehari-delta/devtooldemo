import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Download, Play, Shield } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/apiClient';
import { useWorkbenchStore } from '../stores/workbenchStore';
import {
  BackendOfflineScreen,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  MetricTile,
  StatusBadge,
} from '../components/shared/UI';

const ROBUSTNESS_TRANSFORMS = [
  'rename_local_vars',
  'whitespace_reformat',
  'insert_benign_comment',
  'reorder_independent_decls',
];

export function ExperimentsLabPage() {
  const queryClient = useQueryClient();
  const { source, language } = useWorkbenchStore();
  const [selectedModel, setSelectedModel] = useState('causalgate');
  const [liveStressRows, setLiveStressRows] = useState<any[]>([]);

  const metricsQuery = useQuery({ queryKey: ['metrics'], queryFn: api.getMetrics, retry: 1 });
  const datasetQuery = useQuery({
    queryKey: ['dataset-status'],
    queryFn: api.getDatasetStatus,
    retry: 1,
  });

  const runBenchMut = useMutation({
    mutationFn: () =>
      api.runExperiment({
        experiment_type: 'cpu_benchmark',
        model_name: selectedModel,
        target_functions: 60,
        warmup_runs: 10,
      }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['metrics'] }),
  });

  const runCalMut = useMutation({
    mutationFn: () =>
      api.runExperiment({
        experiment_type: 'calibrate',
        model_name: selectedModel,
      }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['metrics'] }),
  });

  const runRobustSuiteMut = useMutation({
    mutationFn: async () => {
      const results = [];
      for (const t of ROBUSTNESS_TRANSFORMS) {
        const res = await api.runStressTest({
          source,
          transform_name: t,
          language,
          model_name: selectedModel,
          alpha: 0.05,
        });
        results.push(res);
      }
      return results;
    },
    onSuccess: (rows) => setLiveStressRows(rows),
  });

  if (metricsQuery.isError) {
    return <BackendOfflineScreen onRetry={() => metricsQuery.refetch()} />;
  }

  if (metricsQuery.isLoading || datasetQuery.isLoading) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <LoadingSkeleton lines={10} />
      </div>
    );
  }

  const metrics = metricsQuery.data || {};
  const evalComp = metrics.evaluation?.model_comparison;
  const ablations = metrics.evaluation?.ablations?.ablations;
  const benchmarks = metrics.benchmarks || {};
  const recentExperiments = metrics.recent_experiments || [];
  const dsQuality = datasetQuery.data?.quality_report;
  const splitSummary = datasetQuery.data?.split_summary;

  const modelRows = evalComp?.models
    ? Object.entries(evalComp.models).map(([name, m]: [string, any]) => {
        const bench = benchmarks[`cpu_benchmark_${name}`];
        return {
          name,
          status: m.training_status,
          params: m.parameter_count ?? 0,
          seen_pr_auc: m.test_seen?.pr_auc ?? 0,
          roc_auc: m.test_seen?.roc_auc ?? 0,
          precision: m.test_seen?.precision ?? 0,
          recall: m.test_seen?.recall ?? 0,
          f1: m.test_seen?.f1 ?? 0,
          unseen_pr_auc: m.test_unseen?.pr_auc ?? 0,
          p_pair: m.patch_flip?.pair_accuracy ?? 0,
          flip_rate: m.patch_flip?.verdict_flip_rate ?? 0,
          mean_pair_diff: m.patch_flip?.mean_score_diff ?? 0,
          r_robust: m.robustness?.r_robust ?? 0,
          asr_at_k: m.robustness?.asr_at_k ?? 0,
          r_ci_low: m.robustness?.r_robust_ci?.ci_low ?? 0,
          r_ci_high: m.robustness?.r_robust_ci?.ci_high ?? 0,
          cfs: m.robustness?.cfs ?? 0,
          latency_4t_ms: bench?.benchmarks?.threads_4?.end_to_end_p50_ms ?? null,
        };
      })
    : [];

  const cweRows = dsQuality?.cwe_distribution_top25
    ? Object.entries(dsQuality.cwe_distribution_top25)
        .slice(0, 10)
        .map(([cwe, count]) => ({ cwe, count }))
    : [];

  const projectRows = dsQuality?.project_distribution_top20
    ? Object.entries(dsQuality.project_distribution_top20)
        .slice(0, 8)
        .map(([project, count]) => ({ project, count }))
    : [];

  const splitRows = splitSummary?.split_counts
    ? Object.entries(splitSummary.split_counts).map(([split, count]) => ({
        split,
        total: Number(count),
        positive: Number(splitSummary.split_positive_counts?.[split] ?? 0),
      }))
    : [];

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(metrics, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'causalgate_metrics.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold">Experiments Lab</h1>
          <p className="text-xs text-[#91A1B8]">
            Measured validation, calibration, and test artifacts from `results/`. Validation,
            calibration, and held-out test splits are strictly separated.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Target model for experiment"
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="rounded-lg border border-[#233248] bg-[#111B2A] px-2.5 py-1.5 font-mono text-xs"
          >
            {['causalgate', 'vulgnn_edge', 'gcn', 'bow_mlp'].map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <Button
            size="sm"
            variant="secondary"
            loading={runCalMut.isPending}
            onClick={() => runCalMut.mutate()}
          >
            <Play className="h-3.5 w-3.5" />
            Calibrate Split
          </Button>
          <Button
            size="sm"
            loading={runBenchMut.isPending}
            onClick={() => runBenchMut.mutate()}
          >
            <Play className="h-3.5 w-3.5" />
            Run CPU Benchmark
          </Button>
          <Button size="sm" variant="secondary" onClick={exportJson}>
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </Button>
        </div>
      </div>

      {(runBenchMut.isError || runCalMut.isError || runRobustSuiteMut.isError) && (
        <ErrorBanner
          message={
            ((runBenchMut.error || runCalMut.error || runRobustSuiteMut.error) as Error).message
          }
        />
      )}

      {/* A. DATASET INTELLIGENCE */}
      <section aria-labelledby="sec-dataset" className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 id="sec-dataset" className="text-sm font-semibold uppercase tracking-wider text-[#91A1B8]">
            A. Dataset Intelligence
          </h2>
          {splitSummary?.leakage_audit && (
            <StatusBadge
              tone={splitSummary.leakage_audit.passed ? 'safe' : 'vuln'}
              label={`Leakage Audit: ${splitSummary.leakage_audit.passed ? 'PASSED' : 'FAILED'}`}
            />
          )}
        </div>

        {dsQuality ? (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
              <MetricTile label="Total Clean Samples" value={dsQuality.retained_records.toLocaleString()} />
              <MetricTile
                label="Vulnerable (y=1)"
                value={dsQuality.class_distribution?.vulnerable_1?.toLocaleString() ?? 0}
                tone="vuln"
              />
              <MetricTile
                label="Safe (y=0)"
                value={dsQuality.class_distribution?.safe_0?.toLocaleString() ?? 0}
                tone="safe"
              />
              <MetricTile
                label="Positive Rate"
                value={`${((dsQuality.class_distribution?.positive_rate ?? 0) * 100).toFixed(2)}%`}
                sub="Class imbalance"
                tone="warn"
              />
              <MetricTile
                label="Held-Out Unseen Projects"
                value={splitSummary?.unseen_projects?.length ?? 0}
                sub={`of ${dsQuality.distinct_projects} projects`}
                tone="info"
              />
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <Card className="p-4">
                <div className="mb-2 text-xs font-semibold">Top 10 CWE Distribution (Functions)</div>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={cweRows} margin={{ bottom: 20 }}>
                      <CartesianGrid stroke="#233248" strokeDasharray="3 3" />
                      <XAxis dataKey="cwe" stroke="#91A1B8" fontSize={10} angle={-25} textAnchor="end" />
                      <YAxis stroke="#91A1B8" fontSize={10} label={{ value: 'Functions', angle: -90, position: 'insideLeft', fill: '#91A1B8', fontSize: 10 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="count" name="Functions" fill="#38BDF8" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>

              <Card className="p-4">
                <div className="mb-2 text-xs font-semibold">Top Repositories & Split Allocation</div>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={projectRows} layout="vertical" margin={{ left: 20 }}>
                        <CartesianGrid stroke="#233248" strokeDasharray="3 3" />
                        <XAxis type="number" stroke="#91A1B8" fontSize={10} />
                        <YAxis dataKey="project" type="category" stroke="#91A1B8" fontSize={10} width={72} />
                        <Tooltip />
                        <Bar dataKey="count" name="Functions" fill="#A855F7" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="space-y-1.5 font-mono text-[11px]">
                    <div className="text-[#91A1B8] font-sans text-xs font-medium">
                      Split Manifest Breakdown
                    </div>
                    {splitRows.map((s) => (
                      <div
                        key={s.split}
                        className="flex items-center justify-between rounded bg-[#0D1420] px-2.5 py-1.5"
                      >
                        <span>{s.split}</span>
                        <span>
                          {s.total.toLocaleString()}{' '}
                          <span className="text-[#F43F5E]">({s.positive} pos)</span>
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </Card>
            </div>
          </>
        ) : (
          <EmptyState
            title="Dataset Quality Report Not Found"
            description="Run scripts/prepare_data.py to generate data/processed/data_quality_report.json and split manifests."
          />
        )}
      </section>

      {/* B. MODEL BENCHMARKING */}
      <section aria-labelledby="sec-bench" className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 id="sec-bench" className="text-sm font-semibold uppercase tracking-wider text-[#91A1B8]">
            B. Model Benchmarking (Seen vs Unseen Test Splits)
          </h2>
          {evalComp && (
            <StatusBadge tone="info" label={`Seeds evaluated: ${evalComp.seeds_evaluated}`} />
          )}
        </div>

        {modelRows.length > 0 ? (
          <Card className="p-4 space-y-4">
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modelRows}>
                  <CartesianGrid stroke="#233248" strokeDasharray="3 3" />
                  <XAxis dataKey="name" stroke="#91A1B8" fontSize={11} />
                  <YAxis
                    domain={[0, 1]}
                    stroke="#91A1B8"
                    fontSize={11}
                    label={{ value: 'Score [0–1]', angle: -90, position: 'insideLeft', fill: '#91A1B8', fontSize: 10 }}
                  />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="seen_pr_auc" name="Seen PR-AUC" fill="#38BDF8" />
                  <Bar dataKey="unseen_pr_auc" name="Unseen PR-AUC" fill="#A855F7" />
                  <Bar dataKey="roc_auc" name="Seen ROC-AUC" fill="#64748B" />
                  <Bar dataKey="f1" name="Seen F1" fill="#10B981" />
                  <Bar dataKey="cfs" name="CFS" fill="#F59E0B" />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs">
                <thead className="border-b border-[#233248] text-[10px] text-[#91A1B8]">
                  <tr>
                    <th className="py-2">Model</th>
                    <th>Seen PR-AUC</th>
                    <th>Unseen PR-AUC</th>
                    <th>ROC-AUC</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>4T Latency (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {modelRows.map((r) => (
                    <tr key={r.name} className="border-b border-[#233248]/50">
                      <td className="py-2 font-semibold">{r.name}</td>
                      <td>{r.seen_pr_auc}</td>
                      <td className="text-[#A855F7]">{r.unseen_pr_auc}</td>
                      <td>{r.roc_auc}</td>
                      <td>{r.precision}</td>
                      <td>{r.recall}</td>
                      <td>{r.f1}</td>
                      <td>{r.latency_4t_ms !== null ? `${r.latency_4t_ms} ms` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        ) : (
          <EmptyState
            title="No Benchmark Evaluation Results"
            description="Run scripts/evaluate.py to evaluate all trained checkpoints on held-out seen and unseen test splits."
          />
        )}
      </section>

      {/* C. ROBUSTNESS EXPERIMENTS & D. VULNERABLE/FIX EVALUATION */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">C. Robustness Experiments</h2>
            <Button
              size="sm"
              variant="secondary"
              loading={runRobustSuiteMut.isPending}
              onClick={() => runRobustSuiteMut.mutate()}
            >
              <Shield className="h-3.5 w-3.5" />
              Test Active Snippet
            </Button>
          </div>
          {modelRows.length > 0 && (
            <div className="space-y-1.5 font-mono text-xs">
              {modelRows.map((r) => (
                <div
                  key={r.name}
                  className="flex items-center justify-between rounded bg-[#0D1420] px-3 py-1.5"
                >
                  <span>{r.name}</span>
                  <span>
                    R_robust={r.r_robust}{' '}
                    <span className="text-[#91A1B8]">
                      (95% CI [{r.r_ci_low}, {r.r_ci_high}])
                    </span>{' '}
                    · Flip={r.asr_at_k}
                  </span>
                </div>
              ))}
            </div>
          )}
          {liveStressRows.length > 0 && (
            <div className="space-y-1 border-t border-[#233248] pt-2 font-mono text-[11px]">
              <div className="font-sans text-xs font-medium text-[#38BDF8]">
                Live Multi-Transform Suite ({selectedModel})
              </div>
              {liveStressRows.map((row) => (
                <div key={row.transform_name} className="flex justify-between">
                  <span>{row.transform_name}</span>
                  <span>
                    Δp={row.score_diff.toFixed(4)} · {row.is_stable ? 'STABLE' : 'DRIFTED'} (
                    {row.validation_status})
                  </span>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card className="p-4 space-y-3">
          <h2 className="text-sm font-semibold">D. Vulnerable / Fixed Pair Evaluation</h2>
          {modelRows.length > 0 ? (
            <>
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelRows}>
                    <CartesianGrid stroke="#233248" strokeDasharray="3 3" />
                    <XAxis dataKey="name" stroke="#91A1B8" fontSize={10} />
                    <YAxis domain={[0, 1]} stroke="#91A1B8" fontSize={10} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="p_pair" name="Pair Accuracy (P_pair)" fill="#10B981" />
                    <Bar dataKey="flip_rate" name="Verdict Flip Rate" fill="#38BDF8" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="space-y-1 font-mono text-xs">
                {modelRows.map((r) => (
                  <div
                    key={r.name}
                    className="flex justify-between rounded bg-[#0D1420] px-3 py-1"
                  >
                    <span>{r.name}</span>
                    <span>
                      P_pair={r.p_pair} · Flip={r.flip_rate} · Δscore={r.mean_pair_diff}
                    </span>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <EmptyState
              title="No Pair Evaluation Results"
              description="Run scripts/evaluate.py to compute paired vulnerable-vs-fixed metrics."
            />
          )}
        </Card>
      </div>

      {/* Ablations + E. Experiment History */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="p-4 space-y-2">
          <h2 className="text-sm font-semibold">CausalGate Component Ablations (Val PR-AUC)</h2>
          {ablations ? (
            <div className="space-y-1.5 font-mono text-xs">
              {Object.entries(ablations).map(([k, v]: [string, any]) => (
                <div
                  key={k}
                  className="flex justify-between rounded bg-[#0D1420] px-3 py-1.5"
                >
                  <span>{k}</span>
                  <span className="text-[#38BDF8]">{v.best_val_pr_auc}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-xs text-[#91A1B8]">
              Run scripts/evaluate_ablations.py to populate ablation comparisons.
            </div>
          )}
        </Card>

        <Card className="p-4 space-y-2">
          <h2 className="text-sm font-semibold">E. Persisted Experiment History</h2>
          {recentExperiments.length === 0 ? (
            <div className="text-xs text-[#91A1B8]">
              No triggered UI experiments yet. Click Calibrate Split or Run CPU Benchmark above.
            </div>
          ) : (
            <div className="max-h-56 overflow-y-auto space-y-1.5 font-mono text-[11px]">
              {recentExperiments.map((ex: any) => (
                <div
                  key={ex.id}
                  className="rounded border border-[#233248] bg-[#0D1420] p-2 space-y-0.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[#38BDF8]">
                      {ex.experiment_type} · {ex.model}
                    </span>
                    <StatusBadge tone="safe" label={ex.status} />
                  </div>
                  <div className="text-[#91A1B8] truncate">
                    ID: {ex.id.slice(0, 8)} · {new Date(ex.timestamp).toLocaleString()}
                  </div>
                  <div className="text-[#91A1B8] truncate">Ref: {ex.result_file_ref}</div>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
