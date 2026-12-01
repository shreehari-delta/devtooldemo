import React, { useEffect, useMemo, useRef, useState } from 'react';
import Editor, { DiffEditor } from '@monaco-editor/react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clipboard,
  Code2,
  Cpu,
  FileCode2,
  FolderOpen,
  FolderPlus,
  GitCompare,
  Lock,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Upload,
  Wrench,
  XCircle,
} from 'lucide-react';
import { api } from '../services/apiClient';
import { ErrorBanner, LoadingSkeleton } from '../components/shared/UI';

const SUPPORTED_FORMATS = '.py, .c, .h, .cpp, .cc, .java, .js, .jsx, .ts, .tsx, .go, .rs';

const SCOPE_OPTIONS = [
  { id: 'entire_file', label: 'Entire file' },
  { id: 'function', label: 'Specific function' },
  { id: 'method', label: 'Specific method' },
  { id: 'class', label: 'Specific class' },
  { id: 'selected_lines', label: 'Selected lines' },
  { id: 'custom', label: 'Custom selection' },
  { id: 'multiple_functions', label: 'Multiple functions' },
  { id: 'auto_detect', label: 'Let agent identify problematic sections' },
] as const;

const OBJECTIVE_OPTIONS = [
  { id: 'all', label: 'All relevant improvements' },
  { id: 'error_correction', label: 'Error correction' },
  { id: 'security', label: 'Security hardening' },
  { id: 'ml_compatibility', label: 'ML / model compatibility' },
  { id: 'performance', label: 'Performance optimization' },
  { id: 'memory', label: 'Memory optimization' },
  { id: 'algorithm', label: 'Algorithm optimization' },
  { id: 'readability', label: 'Readability' },
  { id: 'maintainability', label: 'Maintainability' },
] as const;

function mapMonacoLanguage(lang?: string): string {
  const l = (lang || '').toLowerCase();
  if (l === 'c' || l === 'cpp' || l === 'c++') return 'cpp';
  if (l === 'js' || l === 'javascript') return 'javascript';
  if (l === 'ts' || l === 'typescript') return 'typescript';
  if (l === 'java') return 'java';
  if (l === 'go') return 'go';
  if (l === 'rust' || l === 'rs') return 'rust';
  return 'python';
}

function LightBadge({
  tone,
  label,
}: {
  tone: 'safe' | 'warn' | 'vuln' | 'info' | 'neutral';
  label: string;
}) {
  const cls = {
    safe: 'border-emerald-200 bg-emerald-50 text-emerald-700',
    warn: 'border-amber-200 bg-amber-50 text-amber-700',
    vuln: 'border-rose-200 bg-rose-50 text-rose-700',
    info: 'border-blue-200 bg-blue-50 text-blue-700',
    neutral: 'border-slate-200 bg-slate-100 text-slate-700',
  }[tone];
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${cls}`}>
      {label}
    </span>
  );
}

function gateTone(status: string): 'safe' | 'warn' | 'vuln' | 'info' | 'neutral' {
  const s = status.toUpperCase();
  if (s === 'VERIFIED' || s === 'PASS' || s === 'PASSED' || s === 'APPROVED') return 'safe';
  if (s === 'PARTIALLY VERIFIED' || s === 'PARTIAL' || s === 'BLOCKED' || s === 'UNVERIFIED' || s === 'SKIPPED') return 'warn';
  if (s === 'FAILED' || s === 'REJECTED' || s === 'REJECTED_BY_USER') return 'vuln';
  return 'info';
}

export function AdaptiveEngineerPage() {
  const queryClient = useQueryClient();

  // Target & Import state
  const [importOpen, setImportOpen] = useState(true);
  const [importTab, setImportTab] = useState<'file' | 'paste' | 'project'>('file');
  const [draftFilename, setDraftFilename] = useState('snippet.py');
  const [draftLanguage, setDraftLanguage] = useState('python');
  const [draftCode, setDraftCode] = useState('');
  const [selectedFileMeta, setSelectedFileMeta] = useState<{ name: string; size: number } | null>(null);
  const [projectFilesDraft, setProjectFilesDraft] = useState<{ path: string; content: string }[]>([]);
  const [loadedImportInfo, setLoadedImportInfo] = useState<Record<string, any> | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  // Active target workspace & task state
  const [projectPath, setProjectPath] = useState('');
  const [taskId, setTaskId] = useState<string | null>(() => {
    try {
      return localStorage.getItem('cg_engineer_task_id');
    } catch {
      return null;
    }
  });
  const [maxAttempts, setMaxAttempts] = useState(4);
  const [useLlmRepair, setUseLlmRepair] = useState(true);

  // Scope & Objective state
  const [scope, setScope] = useState<string>('entire_file');
  const [scopeTarget, setScopeTarget] = useState<string>('');
  const [objective, setObjective] = useState<string>('all');

  // Context continuation drawer state
  const [contextOpen, setContextOpen] = useState(false);
  const [extraFileName, setExtraFileName] = useState('');
  const [extraFileCode, setExtraFileCode] = useState('');
  const [extraNote, setExtraNote] = useState('');

  // Code panels state
  const [activeFile, setActiveFile] = useState<string>('');
  const [originalSource, setOriginalSource] = useState<string>('');
  const [originalLanguage, setOriginalLanguage] = useState<string>('python');
  const [candidateSource, setCandidateSource] = useState<string>('');
  const [showDiffView, setShowDiffView] = useState<boolean>(false);

  // Results state
  const [analysis, setAnalysis] = useState<Record<string, any> | null>(null);
  const [session, setSession] = useState<Record<string, any> | null>(null);

  // Bottom Terminal state
  const [terminalOpen, setTerminalOpen] = useState(true);
  const [terminalTab, setTerminalTab] = useState<'terminal' | 'tests' | 'repairs' | 'evidence'>('terminal');
  const [toast, setToast] = useState<string | null>(null);

  const notify = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 4000);
  };

  const samplesQuery = useQuery({
    queryKey: ['engineer-samples'],
    queryFn: api.listEngineerSamples,
  });

  const sessionsQuery = useQuery({
    queryKey: ['engineer-sessions'],
    queryFn: api.listRepairSessions,
  });

  const aiRegistryQuery = useQuery({
    queryKey: ['ai-registry'],
    queryFn: api.getAIRegistry,
  });

  // Recover task state on refresh if a task_id is saved
  useEffect(() => {
    if (!taskId) return;
    api.getEngineerTask(taskId)
      .then((t) => {
        const st = t.state_data || {};
        if (st.project_path && !projectPath) {
          setProjectPath(st.project_path);
        }
        if (st.scope) setScope(st.scope);
        if (st.scope_target) setScopeTarget(st.scope_target);
        if (st.objective) setObjective(st.objective);
      })
      .catch(() => {
        try {
          localStorage.removeItem('cg_engineer_task_id');
        } catch {
          // ignore storage errors
        }
      });
  }, []);

  useEffect(() => {
    if (!projectPath && samplesQuery.data?.samples?.length) {
      setProjectPath(samplesQuery.data.samples[0].path);
    }
  }, [samplesQuery.data, projectPath]);

  // Fetch original file content whenever projectPath changes cleanly
  useEffect(() => {
    if (!projectPath.trim()) return;
    api.readEngineerFile(projectPath, activeFile || undefined)
      .then((res) => {
        setOriginalSource(res.content || '');
        setOriginalLanguage(res.language || 'python');
        if (!activeFile && res.file) setActiveFile(res.file);
      })
      .catch(() => {
        // Sample/custom path might not have a readable default file until analyzed
      });
  }, [projectPath, activeFile]);

  // Mutations
  const importCodeMut = useMutation({
    mutationFn: () =>
      api.importEngineerCode({
        filename: draftFilename.trim() || 'snippet.py',
        code: draftCode,
        language: draftLanguage,
      }),
    onSuccess: (res) => {
      setLoadedImportInfo(res);
      setProjectPath(res.project_path);
      setTaskId(res.task_id);
      try {
        localStorage.setItem('cg_engineer_task_id', res.task_id);
      } catch {
        // ignore
      }
      setActiveFile(res.filename);
      setOriginalSource(res.source || draftCode);
      setOriginalLanguage(res.language || draftLanguage);
      setCandidateSource('');
      setAnalysis({ project_context: res.project_context, root_causes: [] });
      setSession(null);
      notify(`Loaded ${res.filename} (${res.size_bytes} bytes, ${res.language}) into isolated workspace.`);
    },
  });

  const importProjectMut = useMutation({
    mutationFn: () =>
      api.importEngineerProject({
        project_name: 'uploaded-project',
        files: projectFilesDraft,
      }),
    onSuccess: (res) => {
      setLoadedImportInfo(res);
      setProjectPath(res.project_path);
      setTaskId(res.task_id);
      try {
        localStorage.setItem('cg_engineer_task_id', res.task_id);
      } catch {
        // ignore
      }
      const firstFile = res.files?.[0] || '';
      setActiveFile(firstFile);
      setCandidateSource('');
      setAnalysis({ project_context: res.project_context, root_causes: [] });
      setSession(null);
      notify(`Imported ${res.files?.length || 0} project files.`);
    },
  });

  const analyzeMut = useMutation({
    mutationFn: () =>
      api.analyzeProject({
        project_path: projectPath,
        scope,
        scope_target: scopeTarget || undefined,
        objective,
        task_id: taskId || undefined,
      }),
    onSuccess: (data) => {
      setAnalysis(data);
      if (data.task_id) setTaskId(data.task_id);
      const firstCauseFile = data.root_causes?.[0]?.affected_file;
      if (firstCauseFile) setActiveFile(firstCauseFile);
      notify(`Analysis complete: ${data.root_causes?.length ?? 0} issue(s) identified.`);
    },
  });

  const repairMut = useMutation({
    mutationFn: (overrideMap?: Record<string, string>) =>
      api.runEngineerRepair({
        project_path: projectPath,
        max_attempts: maxAttempts,
        candidate_overrides: overrideMap,
        scope,
        scope_target: scopeTarget || undefined,
        objective,
        task_id: taskId || undefined,
        use_llm: useLlmRepair,
      }),
    onSuccess: (data, variables) => {
      setSession(data);
      if (data.task_id) setTaskId(data.task_id);
      const firstDiff = (data.code_diffs || [])[0];
      const hasSemanticChange = Boolean(firstDiff && !firstDiff.semantic_diff?.is_noop);
      if (firstDiff) {
        setActiveFile(firstDiff.file);
        setOriginalSource(firstDiff.original_source ?? originalSource);
        if (hasSemanticChange || variables) {
          setCandidateSource(firstDiff.modified_source ?? '');
        } else {
          setCandidateSource('');
        }
      } else if (!variables) {
        setCandidateSource('');
      }
      queryClient.invalidateQueries({ queryKey: ['engineer-sessions'] });
      if (firstDiff?.semantic_diff?.is_noop) {
        notify(`Rejected no-op candidate: ${firstDiff.semantic_diff.rejection_reason || 'whitespace/blank-line only'}`);
      } else {
        notify(`Pipeline completed: ${data.final_status}`);
      }
    },
  });

  const contextMut = useMutation({
    mutationFn: () =>
      api.appendEngineerContext(taskId!, {
        files: extraFileName.trim() && extraFileCode.trim() ? [{ path: extraFileName.trim(), content: extraFileCode }] : [],
        note: extraNote,
      }),
    onSuccess: (res) => {
      setAnalysis(res.analysis);
      setExtraFileName('');
      setExtraFileCode('');
      setExtraNote('');
      setContextOpen(false);
      notify(`Context updated (+${res.added_files?.length || 0} file(s)).`);
    },
  });

  const approveMut = useMutation({
    mutationFn: () => api.approveRepairSession(session!.session_id),
    onSuccess: (res) => {
      setSession((prev) => (prev ? { ...prev, applied: true, applied_files: res.applied_files } : prev));
      queryClient.invalidateQueries({ queryKey: ['engineer-sessions'] });
      notify(`Approved patch applied to ${(res.applied_files || []).join(', ')}`);
    },
  });

  const rollbackMut = useMutation({
    mutationFn: () => api.rollbackRepairSession(session!.session_id),
    onSuccess: () => {
      setSession((prev) => (prev ? { ...prev, applied: false } : prev));
      queryClient.invalidateQueries({ queryKey: ['engineer-sessions'] });
      notify('Original files restored from backup.');
    },
  });

  const rejectMut = useMutation({
    mutationFn: () => api.rejectRepairSession(session!.session_id),
    onSuccess: () => {
      setSession((prev) =>
        prev ? { ...prev, final_status: 'REJECTED_BY_USER', can_apply: false, applied: false } : prev
      );
      queryClient.invalidateQueries({ queryKey: ['engineer-sessions'] });
      notify('Candidate discarded; original project untouched.');
    },
  });

  const handleBrowseFile = (file: File) => {
    setDraftFilename(file.name);
    setSelectedFileMeta({ name: file.name, size: file.size });
    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    const extLangMap: Record<string, string> = {
      py: 'python', c: 'c', h: 'c', cpp: 'cpp', cc: 'cpp', js: 'javascript', jsx: 'javascript', ts: 'typescript', tsx: 'typescript', java: 'java', go: 'go', rs: 'rust',
    };
    if (extLangMap[ext]) setDraftLanguage(extLangMap[ext]);
    const reader = new FileReader();
    reader.onload = (ev) => {
      setDraftCode(String(ev.target?.result || ''));
    };
    reader.readAsText(file);
  };

  const handleFolderSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    const loaded: { path: string; content: string }[] = [];
    for (const f of Array.from(fileList).slice(0, 40)) {
      if (f.size > 150_000) continue;
      const rel = (f as any).webkitRelativePath || f.name;
      const text = await f.text();
      loaded.push({ path: rel, content: text });
    }
    setProjectFilesDraft(loaded);
  };

  const ctx = session?.project_context || analysis?.project_context;
  const causes: any[] = session?.error_analysis || analysis?.root_causes || [];
  const symbols: any[] = ctx?.symbols || loadedImportInfo?.symbols || [];
  const validation = session?.validation;
  const regression = session?.regression;
  const review = session?.independent_review;
  const gate = session?.acceptance_gate;
  const diffs: any[] = session?.code_diffs || [];

  const activeDiff = useMemo(() => {
    if (!diffs.length) return null;
    return diffs.find((d) => d.file === activeFile) || diffs[0];
  }, [diffs, activeFile]);

  const effectiveOriginal = activeDiff?.original_source ?? originalSource;
  const activeDiffIsNoop = Boolean(activeDiff?.semantic_diff?.is_noop);
  const effectiveCandidate = candidateSource || (!activeDiffIsNoop ? activeDiff?.modified_source : '') || '';
  const llmCalls: any[] = session?.llm_telemetry || [];
  const primaryLlmCall = llmCalls.find((c) => c.stage === 'adaptive_repair') || llmCalls[0];
  const anyNoopDiff = (session?.semantic_diff_summary || []).find((s: any) => s.is_noop);

  const issueCount = causes.length;
  const riskLevel =
    issueCount === 0
      ? ctx
        ? 'LOW'
        : 'UNKNOWN'
      : causes.some((c) => ['SYNTAX_ERROR', 'SECURITY_VULNERABILITY', 'MEMORY_OR_SECURITY', 'TENSOR_SHAPE_MISMATCH'].includes(c.category))
      ? 'HIGH'
      : 'MEDIUM';

  const frameworkName = useMemo(() => {
    const avail = ctx?.frameworks_available || {};
    const activeFws = Object.entries(avail)
      .filter(([, ok]) => Boolean(ok))
      .map(([k]) => k);
    return activeFws.length > 0 ? activeFws.slice(0, 4).join(', ') : 'Standard Runtime';
  }, [ctx]);

  // Workflow stages driven strictly by real backend state
  const workflowStages = useMemo(() => {
    const analyzeDone = Boolean(ctx) || analyzeMut.isSuccess || Boolean(session);
    const repairDone = Boolean(session?.attempts?.length);
    const validateDone = Boolean(validation?.check_records?.length || validation?.parse);
    const verifyDone = session?.final_status === 'VERIFIED';
    return [
      { key: 'ANALYZE', label: 'ANALYZE', active: analyzeMut.isPending, done: analyzeDone },
      { key: 'REPAIR', label: 'REPAIR', active: repairMut.isPending, done: repairDone },
      { key: 'VALIDATE', label: 'VALIDATE', active: repairMut.isPending, done: validateDone },
      { key: 'VERIFY', label: 'VERIFY', active: false, done: verifyDone, status: session?.final_status },
    ];
  }, [ctx, analyzeMut.isPending, analyzeMut.isSuccess, repairMut.isPending, session, validation]);

  const monacoLang = mapMonacoLanguage(originalLanguage || (ctx?.languages?.[0]));

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900">
      <div className="mx-auto max-w-7xl space-y-5 px-5 py-5">

        {/* 1. NEW: INPUT CODE TO TEST */}
        <section className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
          <div className="flex items-center justify-between border-b border-slate-200 bg-white px-5 py-3">
            <div className="flex items-center gap-2.5">
              <span className="rounded bg-blue-600 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white">
                NEW
              </span>
              <h2 className="text-sm font-semibold text-slate-900">
                NEW: Input Code to Test
              </h2>
              {loadedImportInfo?.filename && (
                <LightBadge tone="safe" label={`Loaded: ${loadedImportInfo.filename}`} />
              )}
            </div>
            <button
              type="button"
              onClick={() => setImportOpen((v) => !v)}
              className="flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-900"
            >
              {importOpen ? 'Collapse' : 'Expand'}
              {importOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>
          </div>

          {importOpen && (
            <div className="p-5 space-y-4">
              {/* 3 Input Option Tabs */}
              <div className="flex flex-wrap items-center gap-2">
                {([
                  { id: 'file', label: 'Import File', icon: FileCode2 },
                  { id: 'paste', label: 'Paste Code', icon: Clipboard },
                  { id: 'project', label: 'Import Project', icon: FolderOpen },
                ] as const).map(({ id, label, icon: Icon }) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setImportTab(id)}
                    className={`flex items-center gap-1.5 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors ${
                      importTab === id
                        ? 'border-blue-600 bg-blue-600 text-white shadow-sm'
                        : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {label}
                  </button>
                ))}
              </div>

              {/* IMPORT FILE TAB */}
              {importTab === 'file' && (
                <div className="space-y-3">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={SUPPORTED_FORMATS}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleBrowseFile(f);
                    }}
                    className="hidden"
                  />
                  <div
                    role="button"
                    tabIndex={0}
                    onClick={() => fileInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
                    }}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      const f = e.dataTransfer.files?.[0];
                      if (f) handleBrowseFile(f);
                    }}
                    className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-blue-300 bg-blue-50/40 px-6 py-8 text-center transition-colors hover:border-blue-500 hover:bg-blue-50/80"
                  >
                    <Upload className="mb-2 h-8 w-8 text-blue-600" />
                    <div className="text-sm font-semibold text-slate-800">
                      Choose file or drag and drop
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      Supported formats: Python, C, C++, Java, JavaScript, TypeScript, Go, Rust ({SUPPORTED_FORMATS})
                    </div>
                    {selectedFileMeta && (
                      <div className="mt-3 flex items-center gap-2 rounded-lg border border-blue-200 bg-white px-3 py-1.5 text-xs text-slate-700 shadow-sm">
                        <FileCode2 className="h-4 w-4 text-blue-600" />
                        <span className="font-mono font-semibold">{selectedFileMeta.name}</span>
                        <span className="text-slate-400">({selectedFileMeta.size} bytes · {draftLanguage})</span>
                        <span className="ml-2 text-blue-600 underline">Replace</span>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* PASTE CODE TAB */}
              {importTab === 'paste' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <label className="sm:col-span-2 block text-xs font-medium text-slate-600">
                      Target Filename
                      <input
                        type="text"
                        value={draftFilename}
                        onChange={(e) => setDraftFilename(e.target.value)}
                        placeholder="e.g. model_pipeline.py or handler.c"
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-blue-500 focus:outline-none"
                      />
                    </label>
                    <label className="block text-xs font-medium text-slate-600">
                      Programming Language
                      <select
                        value={draftLanguage}
                        onChange={(e) => setDraftLanguage(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-500 focus:outline-none"
                      >
                        <option value="python">Python</option>
                        <option value="c">C</option>
                        <option value="cpp">C++</option>
                        <option value="java">Java</option>
                        <option value="javascript">JavaScript</option>
                        <option value="typescript">TypeScript</option>
                        <option value="go">Go</option>
                        <option value="rust">Rust</option>
                      </select>
                    </label>
                  </div>
                  <div className="overflow-hidden rounded-lg border border-slate-300">
                    <Editor
                      height="190px"
                      theme="vs"
                      language={mapMonacoLanguage(draftLanguage)}
                      value={draftCode}
                      onChange={(val) => setDraftCode(val ?? '')}
                      options={{
                        minimap: { enabled: false },
                        fontSize: 12,
                        lineNumbers: 'on',
                        scrollBeyondLastLine: false,
                        automaticLayout: true,
                      }}
                    />
                  </div>
                </div>
              )}

              {/* IMPORT PROJECT TAB */}
              {importTab === 'project' && (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-4">
                    <div className="text-xs font-semibold text-slate-800">Option A: Select Benchmark or Local Workspace Path</div>
                    <select
                      aria-label="Select fault-injection sample project"
                      value={projectPath}
                      onChange={(e) => {
                        setProjectPath(e.target.value);
                        setActiveFile('');
                        setAnalysis(null);
                        setSession(null);
                      }}
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                    >
                      {(samplesQuery.data?.samples || []).map((s: any) => (
                        <option key={s.id} value={s.path}>
                          {s.title} ({s.category})
                        </option>
                      ))}
                    </select>
                    <input
                      type="text"
                      value={projectPath}
                      onChange={(e) => setProjectPath(e.target.value)}
                      placeholder="Workspace directory path..."
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900"
                    />
                  </div>

                  <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-4">
                    <div className="text-xs font-semibold text-slate-800">Option B: Upload Multiple Project Files</div>
                    <input
                      ref={folderInputRef}
                      type="file"
                      multiple
                      onChange={handleFolderSelect}
                      className="block w-full text-xs text-slate-600 file:mr-3 file:rounded-md file:border-0 file:bg-blue-600 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-blue-700"
                    />
                    {projectFilesDraft.length > 0 && (
                      <div className="space-y-1.5">
                        <div className="text-xs text-slate-600">{projectFilesDraft.length} file(s) staged</div>
                        <button
                          type="button"
                          disabled={importProjectMut.isPending}
                          onClick={() => importProjectMut.mutate()}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
                        >
                          <Upload className="h-3.5 w-3.5" />
                          {importProjectMut.isPending ? 'Importing...' : 'Import Staged Project'}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Action bar for Load Code for Analysis */}
              {importTab !== 'project' && (
                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <div className="text-xs text-slate-500">
                    {draftCode.trim()
                      ? `${draftFilename || 'snippet.py'} · ${draftCode.split('\n').length} line(s) ready`
                      : 'Select a file or paste source code, then confirm upload with backend.'}
                  </div>
                  <button
                    type="button"
                    disabled={!draftCode.trim() || importCodeMut.isPending}
                    onClick={() => importCodeMut.mutate()}
                    className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    {importCodeMut.isPending ? 'Loading Code...' : 'Load Code for Analysis'}
                  </button>
                </div>
              )}

              {(importCodeMut.isError || importProjectMut.isError) && (
                <ErrorBanner
                  message={((importCodeMut.error || importProjectMut.error) as Error)?.message || 'Code import failed'}
                />
              )}
            </div>
          )}
        </section>

        {/* 2. PROJECT INFORMATION, SCOPE PROMPT & ANALYZE -> REPAIR -> VALIDATE -> VERIFY WORKFLOW */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="rounded-lg bg-blue-50 p-2 text-blue-600">
                <Wrench className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-base font-semibold text-slate-900">CausalGate Adaptive Engineer</h1>
                <p className="text-xs text-slate-500">
                  Analyze, debug, repair, and verify code sections safely inside isolated sandboxes.
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {primaryLlmCall ? (
                <LightBadge
                  tone={primaryLlmCall.ok ? 'safe' : 'vuln'}
                  label={
                    primaryLlmCall.ok
                      ? `LLM: ${primaryLlmCall.provider}:${primaryLlmCall.model_id}`
                      : `LLM: ${primaryLlmCall.error || 'Unavailable'}`
                  }
                />
              ) : aiRegistryQuery.data?.host_memory ? (
                <LightBadge
                  tone="neutral"
                  label={`RAM Advisor: ${aiRegistryQuery.data.host_memory.recommended_model} (${aiRegistryQuery.data.host_memory.available_ram_gb}GB free)`}
                />
              ) : null}
              {session?.final_status && (
                <LightBadge tone={gateTone(String(session.final_status))} label={`FINAL STATUS: ${session.final_status}`} />
              )}
              <button
                type="button"
                disabled={!projectPath.trim() || analyzeMut.isPending}
                onClick={() => analyzeMut.mutate()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                <Code2 className="h-3.5 w-3.5 text-blue-600" />
                {analyzeMut.isPending ? 'Analyzing...' : 'Analyze Context'}
              </button>
              <button
                type="button"
                disabled={!projectPath.trim() || repairMut.isPending}
                onClick={() => repairMut.mutate(undefined)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {repairMut.isPending ? 'Running Pipeline...' : 'Run Repair & Verify'}
              </button>
            </div>
          </div>

          {/* Workflow Stepper: ANALYZE -> REPAIR -> VALIDATE -> VERIFY */}
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-4 py-2.5">
            {workflowStages.map((st, idx) => (
              <React.Fragment key={st.key}>
                <div
                  className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                    st.done
                      ? 'bg-emerald-100 text-emerald-800 border border-emerald-200'
                      : st.active
                      ? 'bg-blue-100 text-blue-800 border border-blue-200'
                      : 'bg-white text-slate-500 border border-slate-200'
                  }`}
                >
                  {st.done ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> : <span className="h-2 w-2 rounded-full bg-current" />}
                  {st.label}
                </div>
                {idx < workflowStages.length - 1 && <ArrowRight className="h-3.5 w-3.5 text-slate-400" />}
              </React.Fragment>
            ))}
          </div>

          {/* Project Info Summary Grid */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] font-medium text-slate-500">Project Name</div>
              <div className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900">
                {loadedImportInfo?.filename || projectPath.split(/[\\/]/).pop() || 'None'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] font-medium text-slate-500">Language</div>
              <div className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                {(ctx?.languages || []).join(', ') || originalLanguage || '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] font-medium text-slate-500">Framework</div>
              <div className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900">
                {ctx ? frameworkName : '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] font-medium text-slate-500">Detected Issues</div>
              <div className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                {ctx ? issueCount : '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] font-medium text-slate-500">Risk Level</div>
              <div className="mt-0.5">
                <LightBadge
                  tone={riskLevel === 'HIGH' ? 'vuln' : riskLevel === 'MEDIUM' ? 'warn' : riskLevel === 'LOW' ? 'safe' : 'neutral'}
                  label={riskLevel}
                />
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] font-medium text-slate-500">Files / Symbols</div>
              <div className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                {ctx ? `${ctx.file_count} files · ${symbols.length} syms` : '—'}
              </div>
            </div>
          </div>

          {/* Root Cause Summary List */}
          {causes.length > 0 && (
            <div className="rounded-lg border border-rose-200 bg-rose-50/50 p-3 space-y-1.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-800">
                <AlertTriangle className="h-3.5 w-3.5" />
                Root Cause Summary ({causes.length})
              </div>
              {causes.slice(0, 4).map((c: any) => (
                <div key={c.error_id} className="text-xs text-slate-700">
                  <span className="font-mono font-semibold text-rose-700">{c.category}</span> at{' '}
                  <span className="font-mono">{c.affected_file}:{c.line}</span> — {c.root_cause}
                </div>
              ))}
            </div>
          )}

          {/* No-op / Blank-Line Rejection & AI Telemetry Summary */}
          {anyNoopDiff && (
            <ErrorBanner
              message={`NO-OP / BLANK-LINE DIFF REJECTED (${anyNoopDiff.file}): ${anyNoopDiff.rejection_reason || 'Only formatting or whitespace changed without semantic improvement.'}`}
            />
          )}

          {(session?.analysis_before_repair || llmCalls.length > 0) && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50/40 p-3 space-y-1.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-emerald-900">
                <span>AI Pipeline Telemetry &amp; Analysis-Before-Generation</span>
                <div className="flex flex-wrap gap-1.5 font-mono text-[11px]">
                  {llmCalls.map((c: any, idx: number) => (
                    <span
                      key={`${c.stage}-${idx}`}
                      className={`rounded px-2 py-0.5 ${
                        c.ok ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
                      }`}
                    >
                      {c.stage}: {c.provider}:{c.model_id}
                      {c.ok ? ` · ${c.usage?.total_tokens ?? 0} tok · ${Math.round(c.latency_ms || 0)}ms` : ` · ${c.error || 'FAILED'}`}
                    </span>
                  ))}
                </div>
              </div>
              {session?.analysis_before_repair?.expected_behavior && (
                <div className="text-slate-700">
                  <span className="font-semibold">Expected Behavior:</span> {session.analysis_before_repair.expected_behavior}
                </div>
              )}
              {session?.execution_isolation?.warning && (
                <div className="text-amber-800 font-medium">
                  Sandbox Notice: {session.execution_isolation.warning}
                </div>
              )}
            </div>
          )}

          {/* Scope Selection & Context Continuation */}
          <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-blue-900">
                Which part of this code would you like me to analyse and improve?
              </span>
              {taskId && (
                <button
                  type="button"
                  onClick={() => setContextOpen((v) => !v)}
                  className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:underline"
                >
                  <FolderPlus className="h-3.5 w-3.5" />
                  Add Missing Context / File
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <label className="block text-xs font-medium text-slate-700">
                Target Scope
                <select
                  value={scope}
                  onChange={(e) => setScope(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900"
                >
                  {SCOPE_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>{opt.label}</option>
                  ))}
                </select>
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Target Symbol / Line Range
                {symbols.length > 0 && ['function', 'method', 'class', 'multiple_functions'].includes(scope) ? (
                  <select
                    value={scopeTarget}
                    onChange={(e) => setScopeTarget(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900"
                  >
                    <option value="">Auto / All matching symbols</option>
                    {symbols.map((s: any, idx: number) => (
                      <option key={`${s.file}-${s.name}-${idx}`} value={s.name}>
                        {s.kind} {s.name} ({s.file}:{s.line}-{s.end_line})
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={scopeTarget}
                    onChange={(e) => setScopeTarget(e.target.value)}
                    placeholder={scope === 'selected_lines' ? 'e.g. L10-L35' : 'Optional function, class, or lines'}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900"
                  />
                )}
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Optimization Objective
                <select
                  value={objective}
                  onChange={(e) => setObjective(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900"
                >
                  {OBJECTIVE_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>{opt.label}</option>
                  ))}
                </select>
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useLlmRepair}
                  onChange={(e) => setUseLlmRepair(e.target.checked)}
                  className="accent-blue-600"
                />
                Use Configured Hybrid LLM (Analysis -&gt; Semantic Fix -&gt; Test &amp; Critic); uncheck for offline deterministic AST rules only
              </label>
              <label className="flex items-center gap-1.5">
                Retries:
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={maxAttempts}
                  onChange={(e) => setMaxAttempts(Number(e.target.value))}
                  className="w-14 rounded border border-slate-300 bg-white px-2 py-0.5 text-xs text-slate-900"
                />
              </label>
            </div>

            {contextOpen && taskId && (
              <div className="mt-2 rounded-lg border border-blue-200 bg-white p-3 space-y-2">
                <div className="text-xs font-semibold text-slate-800">Context Continuation (Preserves Current Task & Findings)</div>
                <input
                  type="text"
                  value={extraFileName}
                  onChange={(e) => setExtraFileName(e.target.value)}
                  placeholder="Missing file relative path (e.g. config.py)"
                  className="w-full rounded border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
                <textarea
                  rows={3}
                  value={extraFileCode}
                  onChange={(e) => setExtraFileCode(e.target.value)}
                  placeholder="Paste missing dependency / function source..."
                  className="w-full rounded border border-slate-300 p-2 font-mono text-xs"
                />
                <input
                  type="text"
                  value={extraNote}
                  onChange={(e) => setExtraNote(e.target.value)}
                  placeholder="Optional note or clarification..."
                  className="w-full rounded border border-slate-300 px-2.5 py-1.5 text-xs"
                />
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setContextOpen(false)}
                    className="rounded border border-slate-300 px-3 py-1 text-xs text-slate-600"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={contextMut.isPending}
                    onClick={() => contextMut.mutate()}
                    className="rounded bg-blue-600 px-3 py-1 text-xs font-semibold text-white"
                  >
                    {contextMut.isPending ? 'Updating...' : 'Attach & Re-Analyze'}
                  </button>
                </div>
              </div>
            )}
          </div>

          {(analyzeMut.isError || repairMut.isError || approveMut.isError) && (
            <ErrorBanner
              message={((analyzeMut.error || repairMut.error || approveMut.error) as Error)?.message || 'Execution error'}
            />
          )}
        </section>

        {(analyzeMut.isPending || repairMut.isPending) && (
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <LoadingSkeleton lines={5} />
          </div>
        )}

        {/* 3. TWO EQUAL-WIDTH CODE PANELS SIDE BY SIDE */}
        <section className="space-y-3">
          {/* File selector bar when multiple files exist */}
          {(ctx?.files?.length > 1 || diffs.length > 1) && (
            <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs">
              <span className="font-semibold text-slate-600">Inspect File:</span>
              {(ctx?.files || diffs.map((d) => ({ path: d.file }))).map((f: any) => {
                const p = f.path;
                const isChanged = diffs.some((d) => d.file === p);
                return (
                  <button
                    key={p}
                    type="button"
                    onClick={() => {
                      setActiveFile(p);
                      const matched = diffs.find((d) => d.file === p);
                      if (matched) setCandidateSource(matched.modified_source || '');
                    }}
                    className={`rounded-md border px-2.5 py-1 font-mono text-[11px] ${
                      activeFile === p
                        ? 'border-blue-500 bg-blue-50 text-blue-700 font-semibold'
                        : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    {p} {isChanged ? '●' : ''}
                  </button>
                );
              })}
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* LEFT PANEL: Original Code (Read-Only) */}
            <div className="flex flex-col overflow-hidden rounded-xl border border-rose-200 bg-white shadow-sm">
              <div className="flex items-center justify-between border-b border-rose-100 bg-rose-50/70 px-4 py-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
                    <h3 className="text-sm font-semibold text-slate-900">Original Code</h3>
                    <LightBadge tone="vuln" label="Client's Code" />
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Read-only original editor{activeFile ? ` · ${activeFile}` : ''}. Protected until approval.
                  </p>
                </div>
                <Lock className="h-4 w-4 text-rose-500" />
              </div>
              <div className="h-[380px]">
                <Editor
                  height="380px"
                  theme="vs"
                  language={monacoLang}
                  value={effectiveOriginal || '# Load a file, paste code, or select a project to inspect original source.'}
                  options={{
                    readOnly: true,
                    minimap: { enabled: false },
                    fontSize: 12,
                    lineNumbers: 'on',
                    scrollBeyondLastLine: false,
                    automaticLayout: true,
                  }}
                />
              </div>
            </div>

            {/* RIGHT PANEL: Optimized Code (Editable Candidate) */}
            <div className="flex flex-col overflow-hidden rounded-xl border border-emerald-200 bg-white shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-emerald-100 bg-emerald-50/70 px-4 py-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
                    <h3 className="text-sm font-semibold text-slate-900">Optimized Code</h3>
                    <LightBadge
                      tone={anyNoopDiff ? 'vuln' : effectiveCandidate ? 'safe' : 'neutral'}
                      label={
                        anyNoopDiff
                          ? 'No-op Rejected'
                          : primaryLlmCall?.ok
                          ? `AI: ${primaryLlmCall.model_id}`
                          : effectiveCandidate
                          ? 'Verified Candidate'
                          : 'Awaiting Repair'
                      }
                    />
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Editable candidate editor. Only applied after validation & explicit approval.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowDiffView((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md border border-emerald-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-emerald-700 hover:bg-emerald-50"
                >
                  <GitCompare className="h-3.5 w-3.5" />
                  {showDiffView ? 'Edit Candidate' : 'Highlight Diff'}
                </button>
              </div>
              <div className="h-[380px]">
                {showDiffView ? (
                  <DiffEditor
                    height="380px"
                    theme="vs"
                    language={monacoLang}
                    original={effectiveOriginal || ''}
                    modified={effectiveCandidate || effectiveOriginal || ''}
                    options={{
                      readOnly: true,
                      renderSideBySide: false,
                      minimap: { enabled: false },
                      fontSize: 12,
                      scrollBeyondLastLine: false,
                      automaticLayout: true,
                    }}
                  />
                ) : (
                  <Editor
                    height="380px"
                    theme="vs"
                    language={monacoLang}
                    value={effectiveCandidate || '# Candidate repair will appear here after running the repair gate.'}
                    onChange={(val) => setCandidateSource(val ?? '')}
                    options={{
                      readOnly: false,
                      minimap: { enabled: false },
                      fontSize: 12,
                      lineNumbers: 'on',
                      scrollBeyondLastLine: false,
                      automaticLayout: true,
                    }}
                  />
                )}
              </div>
            </div>
          </div>

          {/* Candidate Review & Approval Bar */}
          {(session || effectiveCandidate) && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                {review && (
                  <LightBadge tone={gateTone(review.decision)} label={`Review: ${review.decision}`} />
                )}
                {gate && (
                  <LightBadge tone={gateTone(session?.final_status || 'UNVERIFIED')} label={`Gate: ${session?.final_status}`} />
                )}
                {regression && (
                  <span>
                    Baseline Passed: {regression.baseline_passed ?? 0} → After: {regression.after_passed ?? 0}
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {activeFile && effectiveCandidate && (
                  <button
                    type="button"
                    disabled={repairMut.isPending}
                    onClick={() => repairMut.mutate({ [activeFile]: effectiveCandidate })}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-blue-300 bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-100 disabled:opacity-50"
                  >
                    <Cpu className="h-3.5 w-3.5" />
                    Re-Validate Edited Candidate
                  </button>
                )}

                {session && (
                  <>
                    <button
                      type="button"
                      disabled={!session.can_apply || session.applied || approveMut.isPending}
                      onClick={() => approveMut.mutate()}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <ShieldCheck className="h-3.5 w-3.5" />
                      {session.applied ? 'Applied to Original Project' : 'Approve & Apply Patch'}
                    </button>

                    {session.applied && (
                      <button
                        type="button"
                        disabled={rollbackMut.isPending}
                        onClick={() => rollbackMut.mutate()}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        Rollback Original
                      </button>
                    )}

                    {!session.applied && (
                      <button
                        type="button"
                        disabled={rejectMut.isPending}
                        onClick={() => rejectMut.mutate()}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-rose-300 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100"
                      >
                        <XCircle className="h-3.5 w-3.5" />
                        Reject &amp; Discard
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </section>

        {/* 4. FULL-WIDTH DARK NAVY TERMINAL AT THE BOTTOM */}
        <section className="overflow-hidden rounded-xl border border-slate-800 bg-[#0F172A] text-slate-200 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-[#0D1420] px-4 py-2.5">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setTerminalOpen((o) => !o)}
                className="flex items-center gap-2 text-sm font-semibold text-white"
              >
                <Terminal className="h-4 w-4 text-sky-400" />
                Terminal
                {!terminalOpen && (
                  <span className="ml-2 text-[11px] font-normal text-slate-400">
                    (Click to view live execution output, test results, repair logs &amp; verification evidence)
                  </span>
                )}
              </button>
            </div>

            <div className="flex items-center gap-2">
              {terminalOpen && (
                <div className="flex items-center gap-1 rounded-lg bg-[#090D14] p-1">
                  {([
                    { id: 'terminal', label: 'Terminal' },
                    { id: 'tests', label: 'Test Results' },
                    { id: 'repairs', label: 'Repair Logs' },
                    { id: 'evidence', label: 'Validation Evidence' },
                  ] as const).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setTerminalTab(tab.id)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                        terminalTab === tab.id
                          ? 'bg-sky-500 text-slate-950 font-semibold'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              )}
              <button
                type="button"
                aria-label="Toggle terminal"
                onClick={() => setTerminalOpen((o) => !o)}
                className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                {terminalOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {terminalOpen && (
            <div className="max-h-80 overflow-auto bg-[#090D14] p-4 font-mono text-xs leading-relaxed">
              {terminalTab === 'terminal' && (
                <pre className="whitespace-pre-wrap text-slate-200">
                  {(validation?.check_records || []).length > 0
                    ? (validation.check_records as any[])
                        .map(
                          (chk) =>
                            `$ ${chk.command_or_method || chk.check_id}\n${chk.output_evidence || ''}\n[status=${chk.status}${chk.exit_code != null ? ` exit_code=${chk.exit_code}` : ''} duration=${chk.duration_ms}ms]\n`
                        )
                        .join('\n')
                    : analysis?.baseline_pytest?.stdout
                    ? `$ pytest -v\n${analysis.baseline_pytest.stdout}\nexit_code=${analysis.baseline_pytest.exit_code}`
                    : 'No real command execution output recorded yet. Run Analyze Context or Run Repair & Verify.'}
                </pre>
              )}

              {terminalTab === 'tests' && (
                <div className="space-y-1.5">
                  {(regression?.after_results || analysis?.baseline_pytest?.test_results || []).length > 0 ? (
                    (regression?.after_results || analysis?.baseline_pytest?.test_results).map((tr: any) => (
                      <div key={tr.nodeid} className="flex items-center justify-between rounded bg-[#111B2A] px-3 py-1.5">
                        <span className="text-slate-300">{tr.nodeid}</span>
                        <span className={tr.status === 'PASSED' ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                          {tr.status}
                        </span>
                      </div>
                    ))
                  ) : (
                    <div className="text-slate-400">
                      {validation?.targeted_tests?.detail || 'No test execution records available yet.'}
                    </div>
                  )}
                </div>
              )}

              {terminalTab === 'repairs' && (
                <div className="space-y-2">
                  {(session?.attempts || []).length > 0 ? (
                    ((session?.attempts || []) as any[]).map((a) => (
                      <div key={a.attempt} className="rounded border border-slate-800 bg-[#111B2A] p-2.5">
                        <div className="flex items-center justify-between text-sky-400">
                          <span>Attempt #{a.attempt} · {a.strategy}</span>
                          <span>{a.gate_status} (Review: {a.review_decision})</span>
                        </div>
                        <div className="mt-1 text-slate-300">{a.note}</div>
                        {a.review_concerns?.length > 0 && (
                          <div className="mt-1 text-rose-400">Concerns: {a.review_concerns.join(' | ')}</div>
                        )}
                      </div>
                    ))
                  ) : (
                    <div className="text-slate-400">No repair attempts executed yet.</div>
                  )}
                </div>
              )}

              {terminalTab === 'evidence' && (
                <div className="space-y-2">
                  {gate?.checklist ? (
                    Object.entries(gate.checklist).map(([key, item]: [string, any]) => (
                      <div key={key} className="flex items-center justify-between rounded bg-[#111B2A] px-3 py-1.5">
                        <span className="text-slate-300">{key}: {item.detail}</span>
                        <span className={item.passed ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                          {item.status}
                        </span>
                      </div>
                    ))
                  ) : (
                    <div className="text-slate-400">Run Repair &amp; Verify to inspect verification gate evidence.</div>
                  )}
                  {review?.independent_assertions?.length > 0 && (
                    <div className="mt-2 rounded border border-emerald-800/50 bg-emerald-950/30 p-2 text-emerald-300">
                      {review.independent_assertions.join(' · ')}
                    </div>
                  )}
                  {session?.execution_isolation && (
                    <div className="mt-2 rounded border border-slate-700 bg-[#111B2A] p-2 text-slate-300">
                      Isolation: {session.execution_isolation.isolation_mode}
                      {session.execution_isolation.warning ? ` · ${session.execution_isolation.warning}` : ''}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Session History */}
        {sessionsQuery.data?.sessions && sessionsQuery.data.sessions.length > 0 && (
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Recent Verification Sessions
            </div>
            <div className="space-y-1.5">
              {sessionsQuery.data.sessions.slice(0, 5).map((s: any) => (
                <div
                  key={s.session_id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs"
                >
                  <span className="truncate text-slate-700">{s.project_dir}</span>
                  <div className="flex items-center gap-2">
                    <LightBadge tone={gateTone(s.final_status)} label={s.final_status} />
                    {s.applied && <LightBadge tone="safe" label="APPLIED" />}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {toast && (
          <div
            role="status"
            className="fixed bottom-4 right-4 z-50 rounded-lg border border-blue-300 bg-white px-4 py-2 text-xs font-medium text-slate-800 shadow-lg"
          >
            {toast}
          </div>
        )}
      </div>
    </div>
  );
}
