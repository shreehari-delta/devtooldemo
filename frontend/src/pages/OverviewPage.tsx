import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight, Code2, Cpu, Database, FlaskConical, ShieldCheck } from 'lucide-react';
import { api } from '../services/apiClient';
import { useWorkbenchStore } from '../stores/workbenchStore';
import {
  BackendOfflineScreen,
  Button,
  Card,
  LoadingSkeleton,
  MetricTile,
  OutcomeBadge,
  StatusBadge,
} from '../components/shared/UI';

export function OverviewPage() {
  const navigate = useNavigate();
  const { setSource, setFixedSource, setLanguage, setSelectedPresetId, setAuditResult } =
    useWorkbenchStore();

  const statusQuery = useQuery({
    queryKey: ['system-status'],
    queryFn: api.getSystemStatus,
    retry: 1,
  });
  const historyQuery = useQuery({
    queryKey: ['history', 'overview'],
    queryFn: () => api.getHistory({}),
    retry: 1,
  });
  const metricsQuery = useQuery({
    queryKey: ['metrics'],
    queryFn: api.getMetrics,
    retry: 1,
  });
  const presetsQuery = useQuery({
    queryKey: ['presets'],
    queryFn: api.getPresets,
    retry: 1,
  });

  if (statusQuery.isError) {
    return <BackendOfflineScreen onRetry={() => statusQuery.refetch()} />;
  }

  if (statusQuery.isLoading) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <LoadingSkeleton lines={8} />
      </div>
    );
  }

  const sys = statusQuery.data;
  const models = sys?.model_registry?.models || [];
  const activeName = sys?.model_registry?.active_model;
  const activeModel = models.find((m: any) => m.name === activeName);
  const ds = sys?.dataset;
  const auditStats = sys?.audit_stats || {
    total_audits: historyQuery.data?.count || 0,
    potential_vulnerabilities: 0,
    avg_latency_ms: null,
  };
  const activeBenchmark = activeName
    ? metricsQuery.data?.benchmarks?.[`cpu_benchmark_${activeName}`]
    : null;
  const benchP50 = activeBenchmark?.benchmarks?.threads_4?.end_to_end_p50_ms;

  const evalModels = metricsQuery.data?.evaluation?.model_comparison?.models || {};
  const recentAudits = (historyQuery.data?.records || []).slice(0, 5);
  const recentExperiments = (metricsQuery.data?.recent_experiments || []).slice(0, 5);
  const presets = (presetsQuery.data?.presets || []).slice(0, 6);

  const openPresetInWorkbench = (p: any) => {
    setSelectedPresetId(p.id);
    setSource(p.source);
    setFixedSource(p.fixed_source || '');
    setLanguage(p.language);
    setAuditResult(null);
    navigate('/workbench');
  };

  return (
    <div className="mx-auto max-w-6xl space-y-5 p-5">
      {/* Top Operational Hero */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#233248] bg-[#111B2A] px-5 py-4">
        <div className="max-w-2xl space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone="info" label="CAUSAL-INSPIRED DUAL-BRANCH GNN" />
            <StatusBadge
              tone={activeModel ? 'safe' : 'warn'}
              label={activeModel ? activeModel.training_status : 'NO MODEL LOADED'}
            />
          </div>
          <h1 className="text-xl font-bold tracking-tight text-[#E7EDF6]">
            CausalGate: Edge-Deployable Code Security Intelligence
          </h1>
          <p className="text-xs leading-relaxed text-[#91A1B8]">
            Structural C/C++ vulnerability auditing via Tree-sitter AST + approximate CFG/DFG
            graphs, dual-branch security-semantic attention, validated benign-transformation
            stress-testing, and split-conformal risk calibration on CPU.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Link to="/workbench">
            <Button>
              Start Audit
              <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </Link>
          <Link to="/experiments">
            <Button variant="secondary">
              <FlaskConical className="h-3.5 w-3.5" />
              Open Experiments
            </Button>
          </Link>
        </div>
      </div>

      {/* Real Operational Metrics Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricTile
          label="Total Audited Functions"
          value={auditStats.total_audits}
          sub="Persisted in SQLite history"
          tone="info"
        />
        <MetricTile
          label="Potential Vulnerabilities"
          value={auditStats.potential_vulnerabilities}
          sub="Model score >= threshold"
          tone={auditStats.potential_vulnerabilities > 0 ? 'vuln' : 'default'}
        />
        <MetricTile
          label="Dataset Functions"
          value={
            ds?.quality_report ? ds.quality_report.retained_records.toLocaleString() : 'Not loaded'
          }
          sub={
            ds?.split_summary
              ? `${ds.split_summary.unseen_projects?.length || 0} held-out unseen projects`
              : 'Run prepare_data.py'
          }
          tone="safe"
        />
        <MetricTile
          label="Model Inference Latency"
          value={
            benchP50 != null
              ? `${benchP50} ms`
              : auditStats.avg_latency_ms != null
              ? `${auditStats.avg_latency_ms} ms`
              : '—'
          }
          sub={benchP50 != null ? '4-thread CPU e2e p50' : 'Mean measured audit time'}
          tooltip="Measured on host CPU; never synthetic."
        />
      </div>

      {/* System Status Strip */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <Card className="p-3.5 space-y-1">
          <div className="flex items-center justify-between text-xs text-[#91A1B8]">
            <span className="flex items-center gap-1.5 font-medium">
              <ShieldCheck className="h-3.5 w-3.5 text-[#10B981]" />
              Backend & Parser
            </span>
            <StatusBadge
              tone={sys?.database?.ok && sys?.parser?.ok ? 'safe' : 'warn'}
              label={sys?.backend_status || 'UNKNOWN'}
            />
          </div>
          <div className="font-mono text-xs font-semibold">
            {sys?.parser?.ok ? 'Tree-sitter C/C++ Operational' : 'Parser Error'}
          </div>
          <div className="text-[11px] text-[#91A1B8]">
            {sys?.resources?.device?.toUpperCase()} · {sys?.resources?.cpu_cores_logical} cores ·{' '}
            {sys?.resources?.available_ram_gb} GB free RAM
          </div>
        </Card>

        <Card className="p-3.5 space-y-1">
          <div className="flex items-center justify-between text-xs text-[#91A1B8]">
            <span className="flex items-center gap-1.5 font-medium">
              <Cpu className="h-3.5 w-3.5 text-[#38BDF8]" />
              Active Model
            </span>
            <StatusBadge
              tone={activeModel ? 'info' : 'warn'}
              label={activeModel ? activeModel.state : 'NONE'}
            />
          </div>
          <div className="font-mono text-xs font-semibold">{activeName || 'Not available'}</div>
          <div className="text-[11px] text-[#91A1B8]">
            {activeModel
              ? `${activeModel.parameter_count.toLocaleString()} params · SHA-256 verified`
              : 'Train or load verified checkpoints'}
          </div>
        </Card>

        <Card className="p-3.5 space-y-1">
          <div className="flex items-center justify-between text-xs text-[#91A1B8]">
            <span className="flex items-center gap-1.5 font-medium">
              <Database className="h-3.5 w-3.5 text-[#A855F7]" />
              Dataset Health
            </span>
            <StatusBadge
              tone={ds?.splits_available ? 'safe' : 'warn'}
              label={ds?.splits_available ? 'SPLITS READY' : 'NOT PREPARED'}
            />
          </div>
          <div className="font-mono text-xs font-semibold">
            {ds?.quality_report
              ? `${ds.quality_report.class_distribution?.vulnerable_1 || 0} vuln / ${
                  ds.quality_report.class_distribution?.safe_0 || 0
                } safe`
              : 'No dataset processed'}
          </div>
          <div className="text-[11px] text-[#91A1B8]">
            {ds?.split_summary?.leakage_audit?.passed
              ? 'Zero hash/project leakage verified'
              : 'Leakage audit pending'}
          </div>
        </Card>
      </div>

      {/* Model Capability Comparison + Recent Audits/Experiments */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Model Capability Comparison</h2>
            <Link to="/models" className="text-xs text-[#38BDF8] hover:underline">
              Model Lab →
            </Link>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead className="border-b border-[#233248] text-[10px] text-[#91A1B8]">
                <tr>
                  <th className="py-1.5">Model</th>
                  <th>Params</th>
                  <th>Unseen PR-AUC</th>
                  <th>P_pair</th>
                  <th>CFS</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m: any) => {
                  const ev = evalModels[m.name];
                  return (
                    <tr key={m.name} className="border-b border-[#233248]/50">
                      <td className="py-2 font-semibold">{m.name}</td>
                      <td>{m.parameter_count.toLocaleString()}</td>
                      <td>{ev?.test_unseen?.pr_auc ?? '—'}</td>
                      <td>{ev?.patch_flip?.pair_accuracy ?? '—'}</td>
                      <td className="text-[#38BDF8]">{ev?.robustness?.cfs ?? '—'}</td>
                      <td>
                        <StatusBadge
                          tone={m.state === 'READY' || m.state === 'DEMO' ? 'safe' : 'warn'}
                          label={m.state}
                        />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Recent Audits & Experiments</h2>
            <Link to="/history" className="text-xs text-[#38BDF8] hover:underline">
              Audit History →
            </Link>
          </div>
          {recentAudits.length === 0 && recentExperiments.length === 0 ? (
            <div className="py-6 text-center text-xs text-[#91A1B8]">
              No audits recorded yet. Launch a quick-start sample below or open Workbench.
            </div>
          ) : (
            <div className="space-y-1.5">
              {recentAudits.map((a) => (
                <div
                  key={a.id}
                  className="flex items-center justify-between rounded-lg border border-[#233248] bg-[#0D1420] px-3 py-1.5 text-xs"
                >
                  <div className="font-mono">
                    <span className="text-[#E7EDF6]">{a.model_mode}</span> ·{' '}
                    <span className="text-[#91A1B8]">{a.source_hash.slice(0, 10)}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono">{(a.probability * 100).toFixed(1)}%</span>
                    <OutcomeBadge outcome={a.verdict} />
                  </div>
                </div>
              ))}
              {recentExperiments.map((ex: any) => (
                <div
                  key={ex.id}
                  className="flex items-center justify-between rounded-lg border border-[#233248] bg-[#0D1420] px-3 py-1.5 text-xs"
                >
                  <span className="font-mono text-[#38BDF8]">{ex.experiment_type}</span>
                  <span className="font-mono text-[#91A1B8]">
                    {ex.model} · {ex.status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      {/* Quick-Start Sample Presets */}
      {presets.length > 0 && (
        <Card className="p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold">Quick-Start Sample Cases</h2>
              <p className="text-[11px] text-[#91A1B8]">
                Load a curated C/C++ vulnerability or safe reference case directly into the
                Workbench.
              </p>
            </div>
          </div>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {presets.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => openPresetInWorkbench(p)}
                className="flex flex-col justify-between rounded-lg border border-[#233248] bg-[#0D1420] p-3 text-left transition hover:border-[#38BDF8] focus:outline-none focus:ring-2 focus:ring-[#38BDF8]/60"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-[#38BDF8]">
                    <Code2 className="h-3.5 w-3.5" />
                    {p.cwe}
                  </span>
                  <StatusBadge
                    tone={p.expected_label === 'VULNERABLE' ? 'vuln' : 'safe'}
                    label={p.expected_label}
                  />
                </div>
                <div className="mt-1.5 text-xs font-medium text-[#E7EDF6]">{p.title}</div>
                <div className="mt-1 line-clamp-2 text-[11px] text-[#91A1B8]">
                  {p.educational_explanation}
                </div>
              </button>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
