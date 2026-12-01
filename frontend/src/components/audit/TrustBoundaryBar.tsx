import React from 'react';
import { Cpu, Eye, Lock, ShieldCheck, ShieldAlert } from 'lucide-react';
import { AuditResponse } from '../../types/api';
import { useWorkbenchStore } from '../../stores/workbenchStore';
import { Button, StatusBadge } from '../shared/UI';

export function TrustBoundaryBar({
  auditResult,
  onOpenSafeHandoff,
}: {
  auditResult: AuditResponse | null;
  onOpenSafeHandoff: () => void;
}) {
  const { trustBoundaryMode, setTrustBoundaryMode } = useWorkbenchStore();

  const isLocalOnly = trustBoundaryMode === 'on_device';
  const telemetry = auditResult?.telemetry || {};
  const firewall = auditResult?.firewall || {};
  const maskedCount = Number(firewall.masked_count || 0);
  const engine = String(telemetry.inference_engine || 'onnxruntime');
  const onnxSizeMb = telemetry.onnx_model_size_mb;
  const parseMs = telemetry.parse_time_ms ?? auditResult?.timings_ms?.graph_build_ms;
  const infMs = telemetry.inference_time_ms ?? auditResult?.timings_ms?.model_ms;

  return (
    <div
      data-testid="trust-boundary-bar"
      className="flex flex-wrap items-center justify-between gap-2 border-b border-[#233248] bg-[#0B121D] px-4 py-1.5 text-[11px]"
    >
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() =>
            setTrustBoundaryMode(isLocalOnly ? 'selective_handoff' : 'on_device')
          }
          title="Toggle Trust Boundary policy (On-Device Local vs Selective Sanitized Handoff)"
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-medium transition ${
            isLocalOnly
              ? 'border-[#10B981]/50 bg-[#10B981]/10 text-[#10B981]'
              : 'border-[#F59E0B]/50 bg-[#F59E0B]/10 text-[#F59E0B]'
          }`}
        >
          {isLocalOnly ? (
            <>
              <ShieldCheck className="h-3 w-3" />
              TRUST BOUNDARY: ON-DEVICE · 0 NETWORK CALLS
            </>
          ) : (
            <>
              <ShieldAlert className="h-3 w-3" />
              TRUST BOUNDARY: SELECTIVE FIREWALL HANDOFF
            </>
          )}
        </button>

        <StatusBadge
          tone={maskedCount > 0 ? 'warn' : 'info'}
          label={
            maskedCount > 0
              ? `Secret Firewall: ${maskedCount} redacted`
              : 'Secret Firewall: Armed'
          }
        />

        {auditResult && (
          <span className="hidden md:inline-flex items-center gap-2 rounded border border-[#233248] bg-[#111B2A] px-2 py-0.5 font-mono text-[10px] text-[#91A1B8]">
            <Cpu className="h-3 w-3 text-[#38BDF8]" />
            <span className="text-[#E7EDF6]">{engine.toUpperCase()}</span>
            {onnxSizeMb != null && <span>· {Number(onnxSizeMb).toFixed(2)} MB</span>}
            {parseMs != null && <span>· parse {Number(parseMs).toFixed(1)} ms</span>}
            {infMs != null && <span>· infer {Number(infMs).toFixed(1)} ms</span>}
          </span>
        )}
      </div>

      <div className="flex items-center gap-2">
        <span className="hidden lg:inline-flex items-center gap-1 font-mono text-[10px] text-[#91A1B8]">
          <Lock className="h-3 w-3 text-[#10B981]" />
          AES-GCM Checkpoints Ready
        </span>
        <Button size="sm" variant="secondary" onClick={onOpenSafeHandoff}>
          <Eye className="h-3.5 w-3.5 text-[#38BDF8]" />
          Safe Handoff Preview
        </Button>
      </div>
    </div>
  );
}
