import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { RefreshCw } from 'lucide-react';
import { api, getLastApiLatencyMs } from '../services/apiClient';
import {
  BackendOfflineScreen,
  Button,
  Card,
  CheckRow,
  LoadingSkeleton,
  MetricTile,
  StatusBadge,
} from '../components/shared/UI';

export function SystemHealthPage() {
  const statusQuery = useQuery({
    queryKey: ['system-status'],
    queryFn: api.getSystemStatus,
    retry: 1,
  });

  if (statusQuery.isError) {
    return <BackendOfflineScreen onRetry={() => statusQuery.refetch()} />;
  }
  if (statusQuery.isLoading) {
    return (
      <div className="mx-auto max-w-5xl p-6">
        <LoadingSkeleton lines={8} />
      </div>
    );
  }

  const s = statusQuery.data!;
  const res = s.resources || {};
  const apiLatency = getLastApiLatencyMs();
  const models = s.model_registry?.models || [];
  const modelErrors = models.filter((m: any) => Boolean(m.error_message));

  return (
    <div className="mx-auto max-w-5xl space-y-5 p-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold">System Health & Diagnostics</h1>
          <p className="text-xs text-[#91A1B8]">
            Live status of FastAPI connectivity, Tree-sitter parser, SHA-256 checkpoint integrity,
            SQLite, and host compute telemetry.
          </p>
        </div>
        <Button size="sm" variant="secondary" onClick={() => statusQuery.refetch()}>
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </Button>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricTile
          label="Frontend Connectivity"
          value="CONNECTED"
          sub={apiLatency !== null ? `Round-trip: ${apiLatency} ms` : 'Verified'}
          tone="safe"
        />
        <MetricTile
          label="CPU Utilization"
          value={res.cpu_percent != null ? `${res.cpu_percent}%` : '—'}
          sub={`${res.cpu_cores_logical || '?'} logical cores (${res.device?.toUpperCase()})`}
          tone="info"
        />
        <MetricTile
          label="Host RAM Usage"
          value={res.ram_percent != null ? `${res.ram_percent}%` : '—'}
          sub={`${res.available_ram_gb} GB free / ${res.total_ram_gb} GB`}
          tone={res.ram_percent > 85 ? 'warn' : 'default'}
        />
        <MetricTile
          label="Background Job"
          value={s.background_job_running ? 'RUNNING' : 'IDLE'}
          sub={`Process RSS: ${res.process_rss_mb} MB`}
          tone={s.background_job_running ? 'warn' : 'safe'}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Card className="p-4">
          <h2 className="mb-2 text-sm font-semibold">Core Subsystems</h2>
          <CheckRow ok={s.backend_status === 'READY'} label="Backend API" detail={`v${s.app_version}`} />
          <CheckRow ok={Boolean(s.parser?.ok)} label="Tree-sitter Parser" detail={s.parser?.message} />
          <CheckRow
            ok={Boolean(s.model_registry?.active_model)}
            label="Active Model"
            detail={s.model_registry?.active_model || 'No active model'}
          />
          <CheckRow
            ok={Boolean(s.checkpoint_integrity?.all_verified)}
            label="Checkpoint SHA-256 Integrity"
            detail={`${s.checkpoint_integrity?.total_registered || 0} artifacts verified`}
          />
          <CheckRow
            ok={Boolean(s.database?.ok)}
            label="SQLite Database"
            detail={`schema v${s.database?.schema_version} · ${s.database?.audit_count} audits`}
          />
          <CheckRow
            ok={Boolean(s.dataset?.splits_available)}
            label="Dataset Splits"
            detail={s.dataset?.splits_available ? 'Ready' : 'Not prepared'}
          />
        </Card>

        <Card className="p-4 space-y-3">
          <h2 className="text-sm font-semibold">Model Load & Diagnostic Status</h2>
          <div className="space-y-1.5">
            {models.map((m: any) => (
              <div
                key={m.name}
                className="flex items-center justify-between rounded bg-[#0D1420] px-3 py-1.5 font-mono text-xs"
              >
                <span>{m.name}</span>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-[#91A1B8]">{m.training_status}</span>
                  <StatusBadge
                    tone={m.state === 'READY' || m.state === 'DEMO' ? 'safe' : 'vuln'}
                    label={m.state}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-[#233248] pt-2">
            <div className="text-xs font-semibold text-[#91A1B8]">Recent Errors</div>
            {modelErrors.length === 0 ? (
              <div className="mt-1 text-xs text-[#10B981]">No model or subsystem errors reported.</div>
            ) : (
              <ul className="mt-1 space-y-1 text-xs text-[#F43F5E]">
                {modelErrors.map((m: any) => (
                  <li key={m.name} className="font-mono">
                    [{m.name}] {m.error_message}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
