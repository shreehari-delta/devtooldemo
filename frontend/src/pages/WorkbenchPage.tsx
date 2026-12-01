import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Play, Settings2 } from 'lucide-react';
import { api } from '../services/apiClient';
import { useWorkbenchStore } from '../stores/workbenchStore';
import { CodeEditorPane } from '../components/editor/CodeEditorPane';
import { GraphExplorerPane } from '../components/graph/GraphExplorerPane';
import { ProofDrawer } from '../components/audit/ProofDrawer';
import { SafeHandoffModal } from '../components/audit/SafeHandoffModal';
import { TrustBoundaryBar } from '../components/audit/TrustBoundaryBar';
import { Button, ErrorBanner, StatusBadge } from '../components/shared/UI';

type MobilePane = 'editor' | 'graph' | 'findings';

export function WorkbenchPage() {
  const queryClient = useQueryClient();
  const {
    source,
    language,
    modelName,
    alpha,
    explanationMethod,
    retainSource,
    selectedPresetId,
    setSource,
    setFixedSource,
    setLanguage,
    setModelName,
    setAlpha,
    setExplanationMethod,
    setRetainSource,
    setSelectedPresetId,
    setAuditResult,
    setStressResult,
    setPatchResult,
    setRedteamResult,
  } = useWorkbenchStore();

  const [showSettings, setShowSettings] = useState(false);
  const [showSafeHandoff, setShowSafeHandoff] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [isGraphMaximized, setIsGraphMaximized] = useState(false);
  const [mobilePane, setMobilePane] = useState<MobilePane>('editor');
  const auditResult = useWorkbenchStore((s) => s.auditResult);

  // Resizable desktop pane percentages (Left Editor %, Center Graph %, Right Findings = remainder)
  const [leftPct, setLeftPct] = useState(38);
  const [centerPct, setCenterPct] = useState(36);
  const workspaceRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef<'left' | 'right' | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 3200);
  };

  const presetsQuery = useQuery({
    queryKey: ['presets'],
    queryFn: api.getPresets,
  });

  const modelsQuery = useQuery({
    queryKey: ['models'],
    queryFn: api.getModels,
  });

  const auditMut = useMutation({
    mutationFn: () =>
      api.runAudit({
        source,
        language,
        model_name: modelName,
        alpha,
        include_explanation: true,
        explanation_method: explanationMethod,
        retain_source: retainSource,
      }),
    onSuccess: (data) => {
      setAuditResult(data);
      queryClient.invalidateQueries({ queryKey: ['history'] });
      showToast(`Audit complete: ${(data.probability * 100).toFixed(1)}% (${data.verdict})`);
    },
  });

  // Ctrl+Enter / Cmd+Enter shortcut to run audit
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && source.trim() && !auditMut.isPending) {
        e.preventDefault();
        auditMut.mutate();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [source, auditMut]);

  // Smooth drag-to-resize handlers
  useEffect(() => {
    const onMouseMove = (e: MouseEvent) => {
      if (!draggingRef.current || !workspaceRef.current) return;
      const rect = workspaceRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const xPct = ((e.clientX - rect.left) / rect.width) * 100;

      if (draggingRef.current === 'left') {
        const clamped = Math.max(24, Math.min(55, xPct));
        const maxCenter = 100 - clamped - 20;
        setLeftPct(clamped);
        if (centerPct > maxCenter) setCenterPct(Math.max(22, maxCenter));
      } else if (draggingRef.current === 'right') {
        const rightStart = Math.max(leftPct + 22, Math.min(80, xPct));
        setCenterPct(rightStart - leftPct);
      }
    };
    const onMouseUp = () => {
      draggingRef.current = null;
    };
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    };
  }, [leftPct, centerPct]);

  const handlePresetChange = useCallback(
    (presetId: string) => {
      setSelectedPresetId(presetId);
      const p = presetsQuery.data?.presets.find((item) => item.id === presetId);
      if (p) {
        setSource(p.source);
        setFixedSource(p.fixed_source || '');
        setLanguage(p.language);
        setAuditResult(null);
        setStressResult(null);
        setPatchResult(null);
        setRedteamResult(null);
        showToast(`Loaded preset: ${p.title}`);
      }
    },
    [
      presetsQuery.data,
      setSelectedPresetId,
      setSource,
      setFixedSource,
      setLanguage,
      setAuditResult,
      setStressResult,
      setPatchResult,
      setRedteamResult,
    ]
  );

  const handleReset = () => {
    if (selectedPresetId) {
      handlePresetChange(selectedPresetId);
    }
  };

  const modelsList = modelsQuery.data?.models || [];
  const rightPct = Math.max(20, 100 - leftPct - centerPct);

  return (
    <div className="flex h-[calc(100vh-80px)] flex-col">
      {/* Workbench Top Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[#233248] bg-[#111B2A] px-4 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select preset example"
            value={selectedPresetId || ''}
            onChange={(e) => handlePresetChange(e.target.value)}
            className="max-w-[240px] rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 text-xs text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
          >
            <option value="" disabled>
              Select Preset...
            </option>
            {(presetsQuery.data?.presets || []).map((p) => (
              <option key={p.id} value={p.id}>
                {p.title}
              </option>
            ))}
          </select>

          <select
            aria-label="Select model architecture"
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 font-mono text-xs text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
          >
            {(modelsList.length > 0
              ? modelsList
              : [{ name: 'causalgate', state: 'UNKNOWN', training_status: '' }]
            ).map((m) => (
              <option key={m.name} value={m.name}>
                {m.name} ({m.state})
              </option>
            ))}
          </select>

          <select
            aria-label="Select source language"
            value={language}
            onChange={(e) => setLanguage(e.target.value as 'c' | 'cpp')}
            className="rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 font-mono text-xs text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
          >
            <option value="c">C</option>
            <option value="cpp">C++</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden xl:inline font-mono text-[10px] text-[#91A1B8]">
            Ctrl+Enter to Audit
          </span>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => setShowSettings(!showSettings)}
            aria-expanded={showSettings}
          >
            <Settings2 className="h-3.5 w-3.5" />
            Settings
          </Button>
          <Button
            loading={auditMut.isPending}
            disabled={!source.trim()}
            onClick={() => auditMut.mutate()}
          >
            <Play className="h-3.5 w-3.5" />
            Run Audit
          </Button>
        </div>
      </div>

      {showSettings && (
        <div className="flex flex-wrap items-center gap-6 border-b border-[#233248] bg-[#172235] px-4 py-2 text-xs">
          <label className="flex items-center gap-2">
            <span className="text-[#91A1B8]">Explainer:</span>
            <select
              value={explanationMethod}
              onChange={(e) =>
                setExplanationMethod(
                  e.target.value as 'gradient' | 'gnn_explainer' | 'counterfactual'
                )
              }
              className="rounded border border-[#233248] bg-[#0D1420] px-2 py-1 font-mono text-xs"
            >
              <option value="gradient">Gradient x Input + alpha_c</option>
              <option value="counterfactual">CFExplainer Counterfactual + alpha_c</option>
              <option value="gnn_explainer">PyG GNNExplainer</option>
            </select>
          </label>
          <label className="flex items-center gap-2">
            <span className="text-[#91A1B8]">Target alpha:</span>
            <input
              type="number"
              min={0.01}
              max={0.5}
              step={0.01}
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              className="w-20 rounded border border-[#233248] bg-[#0D1420] px-2 py-1 font-mono text-xs"
            />
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={retainSource}
              onChange={(e) => setRetainSource(e.target.checked)}
              className="accent-[#38BDF8]"
            />
            <span className="text-[#91A1B8]">Retain source in audit history (off by default)</span>
          </label>
        </div>
      )}

      <TrustBoundaryBar
        auditResult={auditResult}
        onOpenSafeHandoff={() => setShowSafeHandoff(true)}
      />

      {/* Adaptive Segmented Switcher for Tablets / Smaller Screens (<1024px) */}
      <div className="flex items-center gap-1 border-b border-[#233248] bg-[#0D1420] px-3 py-1.5 lg:hidden">
        {(['editor', 'graph', 'findings'] as MobilePane[]).map((pane) => (
          <button
            key={pane}
            type="button"
            onClick={() => setMobilePane(pane)}
            className={`flex-1 rounded-md py-1 text-xs font-medium capitalize ${
              mobilePane === pane
                ? 'bg-[#172235] text-[#38BDF8] border border-[#233248]'
                : 'text-[#91A1B8]'
            }`}
          >
            {pane}
          </button>
        ))}
      </div>

      {auditMut.isError && (
        <div className="border-b border-[#233248] p-2">
          <ErrorBanner
            code={(auditMut.error as any)?.code}
            message={(auditMut.error as Error).message}
            onRetry={() => auditMut.mutate()}
          />
        </div>
      )}

      {/* Desktop Resizable 3-Pane Workspace */}
      <div
        ref={workspaceRef}
        className="hidden lg:flex flex-1 overflow-hidden"
      >
        {!isGraphMaximized && (
          <>
            <div style={{ width: `${leftPct}%` }} className="h-full overflow-hidden">
              <CodeEditorPane
                onToast={showToast}
                onReset={handleReset}
                isAuditing={auditMut.isPending}
              />
            </div>

            <div
              role="separator"
              aria-orientation="vertical"
              aria-label="Resize source editor and graph panels"
              tabIndex={0}
              onMouseDown={() => {
                draggingRef.current = 'left';
              }}
              onKeyDown={(e) => {
                if (e.key === 'ArrowLeft') setLeftPct((p) => Math.max(24, p - 2));
                if (e.key === 'ArrowRight') setLeftPct((p) => Math.min(55, p + 2));
              }}
              className="w-1.5 shrink-0 cursor-col-resize bg-[#233248]/60 hover:bg-[#38BDF8] transition-colors focus:bg-[#38BDF8] focus:outline-none"
            />
          </>
        )}

        <div
          style={{ width: isGraphMaximized ? '100%' : `${centerPct}%` }}
          className="h-full overflow-hidden"
        >
          <GraphExplorerPane
            isMaximized={isGraphMaximized}
            onToggleMaximize={() => setIsGraphMaximized((v) => !v)}
          />
        </div>

        {!isGraphMaximized && (
          <>
            <div
              role="separator"
              aria-orientation="vertical"
              aria-label="Resize graph and findings panels"
              tabIndex={0}
              onMouseDown={() => {
                draggingRef.current = 'right';
              }}
              onKeyDown={(e) => {
                if (e.key === 'ArrowLeft') setCenterPct((p) => Math.max(22, p - 2));
                if (e.key === 'ArrowRight') setCenterPct((p) => Math.min(52, p + 2));
              }}
              className="w-1.5 shrink-0 cursor-col-resize bg-[#233248]/60 hover:bg-[#38BDF8] transition-colors focus:bg-[#38BDF8] focus:outline-none"
            />

            <div style={{ width: `${rightPct}%` }} className="h-full overflow-hidden">
              <ProofDrawer onToast={showToast} />
            </div>
          </>
        )}
      </div>

      {/* Responsive Tablet/Mobile Active Pane */}
      <div className="flex-1 overflow-hidden lg:hidden">
        {mobilePane === 'editor' && (
          <CodeEditorPane
            onToast={showToast}
            onReset={handleReset}
            isAuditing={auditMut.isPending}
          />
        )}
        {mobilePane === 'graph' && <GraphExplorerPane />}
        {mobilePane === 'findings' && <ProofDrawer onToast={showToast} />}
      </div>

      <SafeHandoffModal
        open={showSafeHandoff}
        onClose={() => setShowSafeHandoff(false)}
        source={source}
        suspiciousLines={(auditResult?.explanation?.suspicious_lines || []).map((l) => l.line)}
        cweHints={(auditResult?.cwe_hints || []).map((c: any) => String(c.cwe_id || '')).filter(Boolean)}
      />

      {toast && (
        <div
          role="status"
          className="fixed bottom-4 right-4 z-50 rounded-lg border border-[#38BDF8]/40 bg-[#172235] px-4 py-2 text-xs text-[#E7EDF6] shadow-lg"
        >
          <StatusBadge tone="info" label={toast} />
        </div>
      )}
    </div>
  );
}
