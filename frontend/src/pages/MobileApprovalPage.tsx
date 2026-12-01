import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useParams, useSearchParams } from 'react-router-dom';
import { CheckCircle2, Lock, ShieldCheck, XCircle } from 'lucide-react';
import { api } from '../services/apiClient';
import { Button, Card, ErrorBanner, LoadingSkeleton, StatusBadge } from '../components/shared/UI';

export function MobileApprovalPage() {
  const { approvalId = '' } = useParams<{ approvalId: string }>();
  const [searchParams] = useSearchParams();
  const queryClient = useQueryClient();

  const [token, setToken] = useState(searchParams.get('token') || '');
  const [manualOverride, setManualOverride] = useState(false);

  const approvalQuery = useQuery({
    queryKey: ['approval', approvalId],
    queryFn: () => api.getApproval(approvalId),
    enabled: Boolean(approvalId),
  });

  const decisionMut = useMutation({
    mutationFn: (decision: 'approve' | 'reject') =>
      api.commitApproval(approvalId, {
        decision,
        approval_token: token.trim() || undefined,
        manual_override: manualOverride,
        apply_to_disk: false,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['approval', approvalId] });
    },
  });

  if (approvalQuery.isLoading) {
    return (
      <div className="mx-auto max-w-xl p-4">
        <LoadingSkeleton lines={6} />
      </div>
    );
  }

  if (approvalQuery.isError || !approvalQuery.data) {
    return (
      <div className="mx-auto max-w-xl p-4">
        <ErrorBanner
          message={(approvalQuery.error as Error)?.message || 'Approval session not found.'}
        />
      </div>
    );
  }

  const data = approvalQuery.data;
  const v = data.verification || {};
  const fw = data.firewall || {};

  return (
    <div className="mx-auto max-w-xl space-y-4 p-4">
      <Card className="p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h1 className="flex items-center gap-2 text-base font-semibold text-[#E7EDF6]">
            <ShieldCheck className="h-4 w-4 text-[#10B981]" />
            Patch Approval Gate
          </h1>
          <StatusBadge
            tone={data.status === 'APPROVED' || data.status === 'APPROVED_APPLIED' ? 'safe' : data.status === 'REJECTED' ? 'vuln' : 'warn'}
            label={String(data.status)}
          />
        </div>

        <div className="flex flex-wrap gap-2 text-[11px] font-mono">
          <StatusBadge tone="safe" label="TRUST BOUNDARY: ON-DEVICE" />
          <StatusBadge
            tone={Number(fw.masked_count || 0) > 0 ? 'warn' : 'info'}
            label={`Firewall Masked: ${fw.masked_count ?? 0}`}
          />
        </div>

        <div className="grid grid-cols-2 gap-2 font-mono text-xs">
          <div className="rounded bg-[#090D14] p-2.5">
            <div className="text-[10px] text-[#91A1B8]">Before Patch</div>
            <div className="text-sm font-bold text-[#F43F5E]">
              {(Number(v.vulnerable_probability || 0) * 100).toFixed(1)}%
            </div>
            <div className="text-[10px] text-[#91A1B8]">{v.vulnerable_verdict}</div>
          </div>
          <div className="rounded bg-[#090D14] p-2.5">
            <div className="text-[10px] text-[#91A1B8]">After Patch (ONNX)</div>
            <div className="text-sm font-bold text-[#10B981]">
              {(Number(v.patched_probability || 0) * 100).toFixed(1)}%
            </div>
            <div className="text-[10px] text-[#91A1B8]">{v.patched_verdict}</div>
          </div>
        </div>

        <div className="space-y-1">
          <div className="text-[11px] font-semibold uppercase text-[#91A1B8]">
            Proposed Patched Code
          </div>
          <pre className="max-h-60 overflow-auto rounded border border-[#233248] bg-[#090D14] p-2.5 font-mono text-[11px] text-[#E7EDF6]">
            {data.patched_source}
          </pre>
        </div>

        <label className="block text-[11px] text-[#91A1B8]">
          Confirmation Token
          <div className="mt-1 flex items-center gap-2">
            <Lock className="h-3.5 w-3.5 text-[#10B981]" />
            <input
              type="text"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Paste approval token"
              className="w-full rounded border border-[#233248] bg-[#090D14] px-2.5 py-1.5 font-mono text-xs text-[#E7EDF6]"
            />
          </div>
        </label>

        {!v.verified_safe && (
          <label className="flex items-center gap-2 text-xs text-[#F59E0B] cursor-pointer">
            <input
              type="checkbox"
              checked={manualOverride}
              onChange={(e) => setManualOverride(e.target.checked)}
              className="accent-[#F59E0B]"
            />
            Manual human override (allow approval despite gate warning)
          </label>
        )}

        {decisionMut.isError && (
          <ErrorBanner message={(decisionMut.error as Error).message} />
        )}

        <div className="grid grid-cols-2 gap-3 pt-1">
          <Button
            className="w-full"
            loading={decisionMut.isPending}
            disabled={(!v.verified_safe && !manualOverride) || !token.trim()}
            onClick={() => decisionMut.mutate('approve')}
          >
            <CheckCircle2 className="h-4 w-4" />
            Approve Patch
          </Button>
          <Button
            variant="danger"
            className="w-full"
            loading={decisionMut.isPending}
            disabled={!token.trim()}
            onClick={() => decisionMut.mutate('reject')}
          >
            <XCircle className="h-4 w-4" />
            Reject
          </Button>
        </div>
      </Card>
    </div>
  );
}
