import React, { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { CheckCircle2, Download, ExternalLink, Lock, Shield, Swords, Unlock } from 'lucide-react';
import { api } from '../../services/apiClient';
import { useWorkbenchStore } from '../../stores/workbenchStore';
import { encryptPayloadClientSide } from '../../utils/cryptoCheckpoints';
import { Button, ErrorBanner, StatusBadge } from '../shared/UI';

export function PatchReviewGate({ onToast }: { onToast: (msg: string) => void }) {
  const queryClient = useQueryClient();
  const { source, setSource, fixedSource, setFixedSource, language, modelName, alpha } =
    useWorkbenchStore();

  const [strategy, setStrategy] = useState<'defensive' | 'minimal'>('defensive');
  const [reviewRes, setReviewRes] = useState<Record<string, any> | null>(null);
  const [targetFile, setTargetFile] = useState('');
  const [manualOverride, setManualOverride] = useState(false);

  const proposeMut = useMutation({
    mutationFn: (override?: string) =>
      api.proposePatchReview({
        source,
        patched_source_override: override,
        strategy,
        language,
        model_name: modelName,
        alpha,
        target_file: targetFile.trim() || undefined,
      }),
    onSuccess: (res) => {
      setReviewRes(res);
      setFixedSource(res.patched_source || '');
      onToast(
        res.verification?.verified_safe
          ? 'ONNX Gate: Candidate patch verified Benign (Unlocked)'
          : 'ONNX Gate: Patch requires manual review (Locked)'
      );
    },
  });

  const commitMut = useMutation({
    mutationFn: (applyToDisk: boolean) => {
      if (!reviewRes) throw new Error('No approval session');
      return api.commitApproval(reviewRes.approval_id, {
        decision: 'approve',
        approval_token: reviewRes.approval_token,
        manual_override: manualOverride,
        apply_to_disk: applyToDisk,
        target_file: targetFile.trim() || undefined,
      });
    },
    onSuccess: (res) => {
      if (res.patched_source) {
        setSource(res.patched_source);
      }
      queryClient.invalidateQueries({ queryKey: ['checkpoints'] });
      onToast(
        res.applied_to_disk
          ? `Patch written to ${res.written_file} (backup saved)`
          : 'Patch approved & applied to editor buffer (checkpoint saved)'
      );
    },
  });

  const handleExportReplayCard = async (encrypted: boolean) => {
    if (!reviewRes?.approval_id) return;
    try {
      const card = await api.getReplayCard(reviewRes.approval_id, encrypted);
      let content = card.html;
      let filename = `causalgate-replay-${reviewRes.approval_id.slice(0, 8)}.html`;
      let mime = 'text/html';
      if (encrypted) {
        const clientEncrypted = await encryptPayloadClientSide(card.html);
        content = JSON.stringify(clientEncrypted, null, 2);
        filename = `causalgate-replay-${reviewRes.approval_id.slice(0, 8)}.enc.json`;
        mime = 'application/json';
      }
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
      onToast(encrypted ? 'Exported AES-GCM Encrypted Replay Card' : 'Exported HTML PR Replay Card');
    } catch (err: any) {
      onToast(err?.message || 'Replay Card export failed');
    }
  };

  const verification = reviewRes?.verification;
  const isLocked = verification ? verification.disk_write_locked && !manualOverride : true;

  return (
    <div className="space-y-3 border-t border-[#233248] pt-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold flex items-center gap-1.5 text-[#E7EDF6]">
          <Shield className="h-3.5 w-3.5 text-[#10B981]" />
          2-Agent Safe Patch & Approval Gate
        </span>
        <select
          aria-label="Patch strategy"
          value={strategy}
          onChange={(e) => setStrategy(e.target.value as 'defensive' | 'minimal')}
          className="rounded border border-[#233248] bg-[#0D1420] px-2 py-0.5 font-mono text-[10px]"
        >
          <option value="defensive">Defensive Bounds + Guard</option>
          <option value="minimal">Minimal Diff Fix</option>
        </select>
      </div>

      <div className="flex flex-wrap gap-1.5">
        <Button
          size="sm"
          loading={proposeMut.isPending}
          onClick={() => proposeMut.mutate(undefined)}
        >
          Run Defender vs Attacker
        </Button>
        <Button
          size="sm"
          variant="secondary"
          loading={proposeMut.isPending}
          disabled={!fixedSource.trim()}
          onClick={() => proposeMut.mutate(fixedSource)}
        >
          Verify Custom Edit
        </Button>
      </div>

      {proposeMut.isError && (
        <ErrorBanner message={(proposeMut.error as Error).message} />
      )}
      {commitMut.isError && (
        <ErrorBanner message={(commitMut.error as Error).message} />
      )}

      {reviewRes && (
        <div className="space-y-2.5 text-[11px]">
          {/* Selectable Defender Options */}
          <div className="rounded-lg border border-[#10B981]/30 bg-[#0D1420] p-2.5 space-y-1.5">
            <div className="flex items-center justify-between font-semibold text-[#10B981]">
              <span>Defender Agent ({reviewRes.defender?.provider})</span>
              <StatusBadge tone="safe" label={reviewRes.defender?.selected_strategy || 'defensive'} />
            </div>
            {(reviewRes.defender?.options || []).map((opt: any) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setStrategy(opt.id);
                  setFixedSource(opt.patched_source);
                  proposeMut.mutate(opt.patched_source);
                }}
                className="block w-full rounded border border-[#233248] bg-[#111B2A] px-2 py-1.5 text-left hover:border-[#38BDF8]"
              >
                <div className="font-semibold text-[#E7EDF6]">{opt.title}</div>
                <div className="text-[10px] text-[#91A1B8]">
                  {(opt.actions || []).slice(0, 2).join(' · ')}
                </div>
              </button>
            ))}
          </div>

          {/* Attacker Edge-Case Review */}
          <div className="rounded-lg border border-[#F59E0B]/30 bg-[#0D1420] p-2.5 space-y-1.5">
            <div className="flex items-center justify-between font-semibold text-[#F59E0B]">
              <span className="flex items-center gap-1">
                <Swords className="h-3 w-3" />
                Attacker / Tester Adversarial Check
              </span>
              <StatusBadge
                tone={reviewRes.attacker?.residual_static_count === 0 ? 'safe' : 'warn'}
                label={`Static hits: ${reviewRes.attacker?.residual_static_count ?? 0}`}
              />
            </div>
            {(reviewRes.attacker?.edge_cases || []).slice(0, 3).map((ec: any, idx: number) => (
              <div key={idx} className="font-mono text-[10px] text-[#91A1B8]">
                <span className="text-[#E7EDF6]">[{ec.severity}]</span> {ec.title}: {ec.detail}
              </div>
            ))}
          </div>

          {/* Redline Diff */}
          {Array.isArray(reviewRes.redline_diff) && reviewRes.redline_diff.length > 0 && (
            <div className="rounded-lg border border-[#233248] bg-[#090D14] p-2 font-mono text-[10px] max-h-36 overflow-auto">
              {reviewRes.redline_diff.map((d: any, i: number) => (
                <div
                  key={i}
                  className={
                    d.kind === 'add'
                      ? 'text-[#10B981]'
                      : d.kind === 'del'
                      ? 'text-[#F43F5E]'
                      : d.kind === 'hdr'
                      ? 'text-[#38BDF8]'
                      : 'text-[#91A1B8]'
                  }
                >
                  {d.text}
                </div>
              ))}
            </div>
          )}

          {/* Approve-Before-Commit ONNX Gate */}
          <div className="rounded-lg border border-[#233248] bg-[#111B2A] p-2.5 space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1 font-semibold">
                {verification?.verified_safe ? (
                  <Unlock className="h-3.5 w-3.5 text-[#10B981]" />
                ) : (
                  <Lock className="h-3.5 w-3.5 text-[#F43F5E]" />
                )}
                Approve-Before-Commit Gate
              </span>
              <StatusBadge
                tone={verification?.verified_safe ? 'safe' : 'vuln'}
                label={verification?.verified_safe ? 'VERIFIED SAFE' : 'LOCKED'}
              />
            </div>
            <div className="font-mono text-[10px] text-[#91A1B8]">
              ONNX: {(Number(verification?.vulnerable_probability || 0) * 100).toFixed(1)}% (
              {verification?.vulnerable_verdict}) →{' '}
              {(Number(verification?.patched_probability || 0) * 100).toFixed(1)}% (
              {verification?.patched_verdict})
            </div>

            {verification?.disk_write_locked && (
              <label className="flex items-center gap-1.5 text-[10px] text-[#F59E0B] cursor-pointer">
                <input
                  type="checkbox"
                  checked={manualOverride}
                  onChange={(e) => setManualOverride(e.target.checked)}
                  className="accent-[#F59E0B]"
                />
                Manual override (unlock commit despite unresolved model/static warning)
              </label>
            )}

            <input
              type="text"
              value={targetFile}
              onChange={(e) => setTargetFile(e.target.value)}
              placeholder="Optional workspace relative path to write (e.g. data/patched_demo.c)"
              className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[10px] text-[#E7EDF6]"
            />

            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                disabled={isLocked || commitMut.isPending}
                onClick={() => commitMut.mutate(false)}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                Apply Patch to Editor
              </Button>
              {targetFile.trim() && (
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={isLocked || commitMut.isPending}
                  onClick={() => commitMut.mutate(true)}
                >
                  Apply Patch to Disk
                </Button>
              )}
              <a
                href={`/approve/${encodeURIComponent(reviewRes.approval_id)}?token=${encodeURIComponent(
                  reviewRes.approval_token
                )}`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-mono text-[10px] text-[#38BDF8] hover:underline"
              >
                <ExternalLink className="h-3 w-3" />
                Mobile Approval Link
              </a>
              <button
                type="button"
                onClick={() => handleExportReplayCard(false)}
                className="inline-flex items-center gap-1 rounded border border-[#233248] bg-[#0D1420] px-2 py-0.5 font-mono text-[10px] text-[#E7EDF6] hover:border-[#38BDF8]"
              >
                <Download className="h-3 w-3 text-[#38BDF8]" />
                PR Replay HTML
              </button>
              <button
                type="button"
                onClick={() => handleExportReplayCard(true)}
                className="inline-flex items-center gap-1 rounded border border-[#233248] bg-[#0D1420] px-2 py-0.5 font-mono text-[10px] text-[#10B981] hover:border-[#10B981]"
              >
                <Lock className="h-3 w-3" />
                Encrypted Bundle
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
