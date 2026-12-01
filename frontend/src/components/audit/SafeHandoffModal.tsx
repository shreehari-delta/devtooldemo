import React, { useEffect, useState } from 'react';
import { Lock, Send, ShieldCheck, X } from 'lucide-react';
import { api } from '../../services/apiClient';
import { FirewallPreviewResponse } from '../../types/api';
import { Button, LoadingSkeleton, StatusBadge } from '../shared/UI';

export function SafeHandoffModal({
  open,
  onClose,
  source,
  suspiciousLines,
  cweHints,
}: {
  open: boolean;
  onClose: () => void;
  source: string;
  suspiciousLines: number[];
  cweHints: string[];
}) {
  const [data, setData] = useState<FirewallPreviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !source.trim()) return;
    let active = true;
    setLoading(true);
    setError(null);
    api
      .previewFirewall({
        source,
        suspicious_lines: suspiciousLines,
        cwe_hints: cweHints,
        include_full_source: false,
      })
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [open, source, suspiciousLines, cweHints]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Safe Handoff Firewall Preview"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
    >
      <div className="w-full max-w-4xl rounded-xl border border-[#233248] bg-[#0D1420] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[#233248] px-5 py-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[#10B981]" />
            <h2 className="text-sm font-semibold text-[#E7EDF6]">
              Zero-Secret Safe Handoff Preview ("Travels vs. Stays")
            </h2>
          </div>
          <Button size="sm" variant="ghost" onClick={onClose} aria-label="Close Safe Handoff modal">
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="p-5 space-y-4">
          {loading && <LoadingSkeleton lines={5} />}
          {error && (
            <div className="rounded border border-[#F43F5E]/40 bg-[#F43F5E]/10 p-3 text-xs text-[#F43F5E]">
              {error}
            </div>
          )}

          {data && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-lg border border-[#F59E0B]/40 bg-[#111B2A] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-[#F59E0B]">
                    <Send className="h-3.5 w-3.5" />
                    Travels to Patch / RAG Agent (Redacted Slice)
                  </span>
                  <StatusBadge
                    tone="warn"
                    label={`L${data.travels_to_agent.line_range}`}
                  />
                </div>
                <pre className="max-h-60 overflow-auto rounded border border-[#233248] bg-[#090D14] p-2.5 font-mono text-[11px] text-[#E7EDF6]">
                  {data.travels_to_agent.sanitized_slice}
                </pre>
                <div className="flex flex-wrap gap-2 text-[11px] font-mono text-[#91A1B8]">
                  <span>Chars: {data.travels_to_agent.char_count}</span>
                  <span>
                    Redacted Tokens:{' '}
                    {data.travels_to_agent.redacted_secret_placeholders.length > 0
                      ? data.travels_to_agent.redacted_secret_placeholders.join(', ')
                      : 'None'}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-[#10B981]/40 bg-[#111B2A] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-[#10B981]">
                    <Lock className="h-3.5 w-3.5" />
                    Stays Private Locally (Never Leaves Device)
                  </span>
                  <StatusBadge tone="safe" label="LOCAL ONLY" />
                </div>
                <div className="space-y-2 text-xs text-[#E7EDF6]">
                  <div className="flex justify-between rounded bg-[#090D14] px-3 py-2 font-mono text-[11px]">
                    <span className="text-[#91A1B8]">Raw Source File</span>
                    <span className="text-[#10B981]">
                      Retained on Device ({data.stays_private_locally.total_lines} lines)
                    </span>
                  </div>
                  <div className="flex justify-between rounded bg-[#090D14] px-3 py-2 font-mono text-[11px]">
                    <span className="text-[#91A1B8]">Omitted Non-Critical Lines</span>
                    <span>{data.stays_private_locally.omitted_lines} lines</span>
                  </div>
                  <div className="flex justify-between rounded bg-[#090D14] px-3 py-2 font-mono text-[11px]">
                    <span className="text-[#91A1B8]">Secrets Stripped Before Handoff</span>
                    <span className="text-[#F59E0B]">
                      {data.stays_private_locally.secret_findings_count}
                    </span>
                  </div>
                  <div className="flex justify-between rounded bg-[#090D14] px-3 py-2 font-mono text-[11px]">
                    <span className="text-[#91A1B8]">AST / CFG / DFG Tensors</span>
                    <span className="text-[#10B981]">Processed Locally in ONNX</span>
                  </div>
                </div>
                {data.firewall.findings.length > 0 && (
                  <div className="rounded border border-[#233248] bg-[#090D14] p-2 text-[11px] font-mono space-y-1">
                    <div className="text-[#F59E0B] font-semibold">Firewall Detections:</div>
                    {data.firewall.findings.map((f, idx) => (
                      <div key={idx} className="text-[#91A1B8]">
                        L{f.line}: {f.kind} → <span className="text-[#E7EDF6]">{f.placeholder}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="flex justify-end border-t border-[#233248] px-5 py-3">
          <Button variant="secondary" size="sm" onClick={onClose}>
            Close
          </Button>
        </div>
      </div>
    </div>
  );
}
