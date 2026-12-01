import React from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/apiClient';
import {
  AccordionSection,
  BackendOfflineScreen,
  Card,
  EmptyState,
  LoadingSkeleton,
  StatusBadge,
} from '../components/shared/UI';

const ARCH_DESCRIPTIONS: Record<string, string> = {
  causalgate:
    'Dual-branch GNN separating raw token representations (h_orig, alpha_s) from identifier-invariant structural security features (h_security, alpha_c), fused across 5 edge-conditioned GeneralConv layers.',
  vulgnn_edge:
    '5-layer directed edge-conditioned GeneralConv network with shared node/edge token embeddings, PReLU activations, GraphNorm, and global mean pooling.',
  gcn: 'Standard 3-layer GCNConv baseline over AST, approximate CFG, and DFG topology with GraphNorm and residual connections.',
  bow_mlp:
    'Graph-agnostic Bag-of-Tokens MLP baseline pooling node token embeddings without message passing.',
};

export function ModelLabPage() {
  const modelsQuery = useQuery({ queryKey: ['models'], queryFn: api.getModels, retry: 1 });
  const metricsQuery = useQuery({ queryKey: ['metrics'], queryFn: api.getMetrics, retry: 1 });

  if (modelsQuery.isError) {
    return <BackendOfflineScreen onRetry={() => modelsQuery.refetch()} />;
  }
  if (modelsQuery.isLoading) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <LoadingSkeleton lines={8} />
      </div>
    );
  }

  const data = modelsQuery.data!;
  const histories = data.training_histories || {};
  const evalModels = metricsQuery.data?.evaluation?.model_comparison?.models || {};

  return (
    <div className="mx-auto max-w-6xl space-y-5 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold">Model Lab</h1>
          <p className="text-xs text-[#91A1B8]">
            Verified model checkpoints, SHA-256 integrity, tokenizer/dataset provenance, and real
            training/evaluation histories.
          </p>
        </div>
        <StatusBadge
          tone="info"
          label={`Tokenizer: ${data.tokenizer.source_name || 'N/A'} (V=${data.tokenizer.vocab_size})`}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {data.models.map((m) => {
          const hist = histories[m.name];
          const ev = evalModels[m.name];
          const isDemo = m.training_status.toUpperCase().includes('DEMO');

          return (
            <Card key={m.name} className="p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-mono text-base font-bold text-[#E7EDF6]">{m.name}</div>
                  <div className="font-mono text-[11px] text-[#91A1B8]">
                    Dataset: {m.dataset_version}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <StatusBadge
                    tone={isDemo ? 'warn' : m.state === 'READY' ? 'safe' : 'muted'}
                    label={m.training_status}
                  />
                  <StatusBadge
                    tone={m.self_test_passed ? 'safe' : 'vuln'}
                    label={m.self_test_passed ? 'SHA-256 OK' : m.state}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 font-mono text-xs sm:grid-cols-4">
                <div className="rounded bg-[#0D1420] p-2">
                  <div className="text-[10px] text-[#91A1B8]">Parameters</div>
                  <div className="font-semibold">{m.parameter_count.toLocaleString()}</div>
                </div>
                <div className="rounded bg-[#0D1420] p-2">
                  <div className="text-[10px] text-[#91A1B8]">Checkpoint</div>
                  <div className="font-semibold">
                    {(m.checkpoint_size_bytes / 1024).toFixed(1)} KB
                  </div>
                </div>
                <div className="rounded bg-[#0D1420] p-2">
                  <div className="text-[10px] text-[#91A1B8]">Best Val PR-AUC</div>
                  <div className="font-semibold text-[#10B981]">
                    {hist ? hist.best_val_pr_auc : '—'}
                  </div>
                </div>
                <div className="rounded bg-[#0D1420] p-2">
                  <div className="text-[10px] text-[#91A1B8]">Best Epoch</div>
                  <div className="font-semibold">{hist ? hist.best_epoch : '—'}</div>
                </div>
              </div>

              <AccordionSection title="Architecture Overview" defaultOpen>
                <p className="text-xs leading-relaxed text-[#91A1B8]">
                  {ARCH_DESCRIPTIONS[m.name] || 'Graph/sequence vulnerability classifier.'}
                </p>
              </AccordionSection>

              <AccordionSection title="Training History" badge={hist ? `${hist.epochs?.length || 0} epochs` : 'None'}>
                {hist && hist.epochs?.length > 0 ? (
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={hist.epochs}>
                        <CartesianGrid stroke="#233248" strokeDasharray="3 3" />
                        <XAxis dataKey="epoch" stroke="#91A1B8" fontSize={10} />
                        <YAxis stroke="#91A1B8" fontSize={10} />
                        <Tooltip />
                        <Legend />
                        <Line
                          type="monotone"
                          dataKey="train_loss_total"
                          name="Train Loss"
                          stroke="#F43F5E"
                          strokeWidth={2}
                        />
                        <Line
                          type="monotone"
                          dataKey="val_pr_auc"
                          name="Val PR-AUC"
                          stroke="#10B981"
                          strokeWidth={2}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <EmptyState
                    title="No Training History"
                    description={m.error_message || 'Train this model to record epoch metrics.'}
                  />
                )}
              </AccordionSection>

              <AccordionSection title="Model Configuration & Checkpoint Info">
                <div className="space-y-1.5 font-mono text-[11px] text-[#91A1B8]">
                  <div>
                    SHA-256: <span className="text-[#E7EDF6] break-all">{m.checkpoint_sha256 || 'N/A'}</span>
                  </div>
                  <pre className="overflow-x-auto rounded bg-[#090D14] p-2 text-[10px] text-[#E7EDF6]">
                    {JSON.stringify(m.config || {}, null, 2)}
                  </pre>
                </div>
              </AccordionSection>

              <AccordionSection title="Evaluation Results & Known Limitations">
                <div className="space-y-2 text-xs">
                  {ev ? (
                    <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
                      <div className="rounded bg-[#090D14] p-2">
                        Seen PR-AUC: {ev.test_seen?.pr_auc ?? '—'}
                      </div>
                      <div className="rounded bg-[#090D14] p-2">
                        Unseen PR-AUC: {ev.test_unseen?.pr_auc ?? '—'}
                      </div>
                      <div className="rounded bg-[#090D14] p-2">
                        CFS: {ev.robustness?.cfs ?? '—'}
                      </div>
                    </div>
                  ) : (
                    <div className="text-[#91A1B8]">No held-out evaluation report yet.</div>
                  )}
                  <p className="text-[11px] text-[#F59E0B]">
                    {isDemo
                      ? 'DEMO checkpoint trained on a bounded CPU subset; not equivalent to multi-seed full GPU training.'
                      : 'Subject to intraprocedural CFG/DFG scope and project distribution shift.'}
                  </p>
                </div>
              </AccordionSection>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
