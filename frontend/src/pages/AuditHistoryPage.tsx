import React, { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ArrowUpDown, Download, Eye, Search, Trash2, X } from 'lucide-react';
import { api } from '../services/apiClient';
import { useWorkbenchStore } from '../stores/workbenchStore';
import { AuditHistoryRecord } from '../types/api';
import {
  BackendOfflineScreen,
  Button,
  Card,
  ConfirmDialog,
  EmptyState,
  LoadingSkeleton,
  OutcomeBadge,
} from '../components/shared/UI';

type SortField = 'timestamp' | 'probability' | 'processing_time_ms';

export function AuditHistoryPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { setSource, setLanguage, setModelName } = useWorkbenchStore();

  const [search, setSearch] = useState('');
  const [verdictFilter, setVerdictFilter] = useState('');
  const [modelFilter, setModelFilter] = useState('');
  const [cweFilter, setCweFilter] = useState('');
  const [dateFilter, setDateFilter] = useState<'all' | '24h' | '7d'>('all');
  const [sortField, setSortField] = useState<SortField>('timestamp');
  const [sortAsc, setSortAsc] = useState(false);
  const [page, setPage] = useState(1);
  const pageSize = 10;

  const [detailRecord, setDetailRecord] = useState<AuditHistoryRecord | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const historyQuery = useQuery({
    queryKey: ['history', search, verdictFilter, modelFilter],
    queryFn: () =>
      api.getHistory({
        search: search || undefined,
        verdict: verdictFilter || undefined,
        model: modelFilter || undefined,
      }),
    retry: 1,
  });

  const deleteMut = useMutation({
    mutationFn: (id: string) => api.deleteHistory(id),
    onSuccess: () => {
      setConfirmDeleteId(null);
      queryClient.invalidateQueries({ queryKey: ['history'] });
    },
  });

  const allRecords = historyQuery.data?.records || [];

  const filteredAndSorted = useMemo(() => {
    const now = Date.now();
    const filtered = allRecords.filter((r) => {
      if (cweFilter && !(r.cwe_hint || '').toLowerCase().includes(cweFilter.toLowerCase())) {
        return false;
      }
      if (dateFilter !== 'all') {
        const ts = new Date(r.timestamp).getTime();
        const maxAge = dateFilter === '24h' ? 86_400_000 : 7 * 86_400_000;
        if (now - ts > maxAge) return false;
      }
      return true;
    });

    filtered.sort((a, b) => {
      let cmp = 0;
      if (sortField === 'timestamp') {
        cmp = new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime();
      } else if (sortField === 'probability') {
        cmp = a.probability - b.probability;
      } else {
        cmp = a.processing_time_ms - b.processing_time_ms;
      }
      return sortAsc ? cmp : -cmp;
    });
    return filtered;
  }, [allRecords, cweFilter, dateFilter, sortField, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(filteredAndSorted.length / pageSize));
  const pagedRecords = filteredAndSorted.slice((page - 1) * pageSize, page * pageSize);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc((v) => !v);
    } else {
      setSortField(field);
      setSortAsc(false);
    }
  };

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(filteredAndSorted, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'causalgate_audit_history.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  if (historyQuery.isError) {
    return <BackendOfflineScreen onRetry={() => historyQuery.refetch()} />;
  }

  return (
    <div className="mx-auto max-w-6xl space-y-5 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold">Audit History</h1>
          <p className="text-xs text-[#91A1B8]">
            Persisted SQLite audit trail ({filteredAndSorted.length} matching records). Source
            snapshots are omitted by default unless retained explicitly.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="secondary" onClick={exportJson}>
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </Button>
          <a href="/api/history/export" download="causalgate_audit_history.csv">
            <Button size="sm" variant="secondary">
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </Button>
          </a>
        </div>
      </div>

      {/* Filters */}
      <Card className="grid grid-cols-1 gap-2.5 p-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="relative lg:col-span-2">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#91A1B8]" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search SHA-256 hash, audit ID, or CWE..."
            className="w-full rounded-lg border border-[#233248] bg-[#0D1420] py-1.5 pl-8 pr-3 text-xs text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
          />
        </div>

        <select
          aria-label="Filter by outcome"
          value={verdictFilter}
          onChange={(e) => {
            setVerdictFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 text-xs"
        >
          <option value="">All Outcomes</option>
          <option value="POTENTIALLY_VULNERABLE">Potential vulnerability</option>
          <option value="SAFE">No issue detected</option>
          <option value="ANALYSIS_INCONCLUSIVE">Review required</option>
        </select>

        <select
          aria-label="Filter by model"
          value={modelFilter}
          onChange={(e) => {
            setModelFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 font-mono text-xs"
        >
          <option value="">All Models</option>
          <option value="causalgate">causalgate</option>
          <option value="vulgnn_edge">vulgnn_edge</option>
          <option value="gcn">gcn</option>
          <option value="bow_mlp">bow_mlp</option>
        </select>

        <div className="flex gap-2">
          <input
            type="text"
            aria-label="Filter by CWE"
            value={cweFilter}
            onChange={(e) => {
              setCweFilter(e.target.value);
              setPage(1);
            }}
            placeholder="CWE (e.g. 787)"
            className="w-1/2 rounded-lg border border-[#233248] bg-[#0D1420] px-2 py-1.5 font-mono text-xs"
          />
          <select
            aria-label="Filter by date range"
            value={dateFilter}
            onChange={(e) => {
              setDateFilter(e.target.value as 'all' | '24h' | '7d');
              setPage(1);
            }}
            className="w-1/2 rounded-lg border border-[#233248] bg-[#0D1420] px-2 py-1.5 text-xs"
          >
            <option value="all">All Time</option>
            <option value="24h">Last 24h</option>
            <option value="7d">Last 7d</option>
          </select>
        </div>
      </Card>

      {historyQuery.isLoading ? (
        <LoadingSkeleton lines={6} />
      ) : pagedRecords.length === 0 ? (
        <EmptyState
          title="No Matching Audits"
          description="Run an audit in the Security Workbench or relax your filters to inspect persisted records."
        />
      ) : (
        <>
          <Card className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#233248] bg-[#0D1420] text-[#91A1B8]">
                <tr>
                  <th className="px-4 py-2.5">
                    <button
                      type="button"
                      onClick={() => toggleSort('timestamp')}
                      className="inline-flex items-center gap-1 hover:text-[#E7EDF6]"
                    >
                      Timestamp <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th>Lang</th>
                  <th>Model</th>
                  <th>Outcome</th>
                  <th>
                    <button
                      type="button"
                      onClick={() => toggleSort('probability')}
                      className="inline-flex items-center gap-1 hover:text-[#E7EDF6]"
                    >
                      Risk Score <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th>CWE Hint</th>
                  <th>
                    <button
                      type="button"
                      onClick={() => toggleSort('processing_time_ms')}
                      className="inline-flex items-center gap-1 hover:text-[#E7EDF6]"
                    >
                      Time (ms) <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th>Source Hash</th>
                  <th className="px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="font-mono">
                {pagedRecords.map((r) => (
                  <tr key={r.id} className="border-b border-[#233248]/50 hover:bg-[#172235]/40">
                    <td className="px-4 py-2 text-[#91A1B8]">
                      {new Date(r.timestamp).toLocaleString()}
                    </td>
                    <td>{r.language}</td>
                    <td>{r.model_mode}</td>
                    <td>
                      <OutcomeBadge outcome={r.verdict} />
                    </td>
                    <td>{(r.probability * 100).toFixed(2)}%</td>
                    <td>{r.cwe_hint || '—'}</td>
                    <td>{r.processing_time_ms.toFixed(1)}</td>
                    <td title={r.source_hash}>{r.source_hash.slice(0, 12)}…</td>
                    <td className="px-4 text-right space-x-1">
                      <Button
                        size="sm"
                        variant="ghost"
                        title="Inspect details"
                        onClick={() => setDetailRecord(r)}
                      >
                        <Eye className="h-3.5 w-3.5 text-[#38BDF8]" />
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        title="Delete audit record"
                        onClick={() => setConfirmDeleteId(r.id)}
                      >
                        <Trash2 className="h-3.5 w-3.5 text-[#F43F5E]" />
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>

          {/* Pagination */}
          <div className="flex items-center justify-between text-xs text-[#91A1B8]">
            <span>
              Page {page} of {totalPages}
            </span>
            <div className="flex gap-2">
              <Button
                size="sm"
                variant="secondary"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                Previous
              </Button>
              <Button
                size="sm"
                variant="secondary"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              >
                Next
              </Button>
            </div>
          </div>
        </>
      )}

      {/* Detail Modal */}
      {detailRecord && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4"
          onClick={() => setDetailRecord(null)}
        >
          <Card className="w-full max-w-xl p-5 shadow-2xl">
            <div onClick={(e) => e.stopPropagation()} className="space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold">Audit Record Details</h3>
                <button
                  type="button"
                  onClick={() => setDetailRecord(null)}
                  className="rounded p-1 text-[#91A1B8] hover:bg-[#172235]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                <div>ID: {detailRecord.id}</div>
                <div>Model: {detailRecord.model_mode}</div>
                <div>Risk Score: {(detailRecord.probability * 100).toFixed(2)}%</div>
                <div>CWE Hint: {detailRecord.cwe_hint || 'None'}</div>
                <div>Warnings: {detailRecord.parser_warning_count}</div>
                <div>Latency: {detailRecord.processing_time_ms.toFixed(2)} ms</div>
              </div>
              <div className="font-mono text-[11px] text-[#91A1B8] break-all">
                Source SHA-256: {detailRecord.source_hash}
              </div>
              {detailRecord.retained_source ? (
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-[#91A1B8]">
                    Retained Source Snapshot
                  </div>
                  <pre className="max-h-56 overflow-auto rounded-lg border border-[#233248] bg-[#090D14] p-3 font-mono text-[11px]">
                    {detailRecord.retained_source}
                  </pre>
                  <Button
                    size="sm"
                    onClick={() => {
                      setSource(detailRecord.retained_source!);
                      setLanguage(detailRecord.language === 'cpp' ? 'cpp' : 'c');
                      setModelName(detailRecord.model_mode);
                      setDetailRecord(null);
                      navigate('/workbench');
                    }}
                  >
                    Open in Workbench
                  </Button>
                </div>
              ) : (
                <div className="rounded border border-[#233248] bg-[#0D1420] p-3 text-xs text-[#91A1B8]">
                  Source snapshot was not retained (privacy default). Enable &quot;Retain source in
                  audit history&quot; in Workbench Settings to persist snapshots.
                </div>
              )}
            </div>
          </Card>
        </div>
      )}

      <ConfirmDialog
        open={confirmDeleteId !== null}
        title="Delete Audit Record"
        message="Are you sure you want to permanently remove this audit record from SQLite history?"
        confirmLabel="Delete"
        onCancel={() => setConfirmDeleteId(null)}
        onConfirm={() => confirmDeleteId && deleteMut.mutate(confirmDeleteId)}
      />
    </div>
  );
}
