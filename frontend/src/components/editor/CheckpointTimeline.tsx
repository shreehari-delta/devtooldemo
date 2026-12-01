import React from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { History, Lock, RotateCcw, Save } from 'lucide-react';
import { api } from '../../services/apiClient';
import { useWorkbenchStore } from '../../stores/workbenchStore';
import { Button, StatusBadge } from '../shared/UI';

export function CheckpointTimeline({ onToast }: { onToast: (msg: string) => void }) {
  const queryClient = useQueryClient();
  const { source, setSource, language, setLanguage, modelName, alpha } = useWorkbenchStore();

  const cpQuery = useQuery({
    queryKey: ['checkpoints'],
    queryFn: api.listCheckpoints,
  });

  const saveMut = useMutation({
    mutationFn: () =>
      api.createCheckpoint({
        source,
        language,
        label: `Turn snapshot (${source.split('\n').length} lines)`,
        model_name: modelName,
        alpha,
      }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ['checkpoints'] });
      onToast(`Encrypted checkpoint saved [${res.risk_tag}]`);
    },
  });

  const restoreMut = useMutation({
    mutationFn: (checkpointId: string) => api.restoreCheckpoint(checkpointId),
    onSuccess: (res) => {
      setSource(res.source);
      setLanguage(res.language === 'cpp' ? 'cpp' : 'c');
      onToast(`Rolled back to checkpoint (${res.risk_tag})`);
    },
  });

  const checkpoints = cpQuery.data?.checkpoints || [];

  return (
    <div
      data-testid="checkpoint-timeline"
      className="border-t border-[#233248] bg-[#0B121D] px-3 py-2 space-y-1.5"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[#91A1B8]">
          <History className="h-3 w-3 text-[#38BDF8]" />
          <span>Encrypted Turn Checkpoints (AES-GCM)</span>
          <Lock className="h-2.5 w-2.5 text-[#10B981]" />
        </div>
        <Button
          size="sm"
          variant="secondary"
          loading={saveMut.isPending}
          disabled={!source.trim()}
          onClick={() => saveMut.mutate()}
        >
          <Save className="h-3 w-3" />
          Save Checkpoint
        </Button>
      </div>

      {checkpoints.length === 0 ? (
        <div className="font-mono text-[10px] text-[#91A1B8]">
          No encrypted checkpoints yet. Save snapshots before patching to enable 1-click rollback.
        </div>
      ) : (
        <div className="flex gap-1.5 overflow-x-auto pb-1">
          {checkpoints.slice(0, 8).map((cp) => (
            <div
              key={cp.id}
              className="flex shrink-0 items-center gap-2 rounded-lg border border-[#233248] bg-[#111B2A] px-2.5 py-1 text-[10px]"
            >
              <StatusBadge
                tone={cp.risk_tag === 'Clean' ? 'safe' : 'vuln'}
                label={cp.risk_tag}
              />
              <span className="font-mono text-[#E7EDF6] max-w-[140px] truncate">
                {cp.label || cp.id.slice(0, 8)}
              </span>
              <span className="font-mono text-[#91A1B8]">
                {(Number(cp.probability) * 100).toFixed(0)}%
              </span>
              <button
                type="button"
                title="Decrypt and restore this checkpoint into editor"
                disabled={restoreMut.isPending}
                onClick={() => restoreMut.mutate(cp.id)}
                className="inline-flex items-center gap-1 rounded border border-[#233248] bg-[#0D1420] px-1.5 py-0.5 font-mono text-[#38BDF8] hover:border-[#38BDF8]"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                Rollback
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
