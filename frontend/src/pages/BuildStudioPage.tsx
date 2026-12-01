import React, { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  Boxes,
  CheckCircle2,
  Cpu,
  FileCode2,
  Hammer,
  HelpCircle,
  KeyRound,
  RefreshCw,
  Settings,
  ShieldCheck,
  Terminal,
  XCircle,
} from 'lucide-react';
import { api } from '../services/apiClient';
import { Button, Card, ErrorBanner, StatusBadge } from '../components/shared/UI';

function statusTone(st?: string): 'safe' | 'warn' | 'vuln' | 'info' {
  const s = (st || '').toUpperCase();
  if (s === 'VERIFIED' || s === 'PASS' || s === 'APPROVED' || s === 'DONE' || s === 'COMPLETED') return 'safe';
  if (s === 'BLOCKED' || s === 'NEEDS_CLARIFICATION' || s === 'PENDING') return 'warn';
  if (s === 'FAILED' || s === 'REJECTED') return 'vuln';
  return 'info';
}

export function BuildStudioPage() {
  const queryClient = useQueryClient();

  const [requirement, setRequirement] = useState('');
  const [projectName, setProjectName] = useState('causalgate-generated-project');
  const [skipClarification, setSkipClarification] = useState(false);
  const [installDeps, setInstallDeps] = useState(false);
  const [activeProject, setActiveProject] = useState<Record<string, any> | null>(null);
  const [selectedFilePath, setSelectedFilePath] = useState<string>('');
  const [selectedFileContent, setSelectedFileContent] = useState<string>('');
  const [clarifyAnswers, setClarifyAnswers] = useState<Record<string, string>>({});
  const [liveEvents, setLiveEvents] = useState<Record<string, any>[]>([]);

  // Provider configuration drawer
  const [showSettings, setShowSettings] = useState(false);
  const [routingMode, setRoutingMode] = useState('auto');
  const [preference, setPreference] = useState('local_first');
  const [privacyMode, setPrivacyMode] = useState('redacted_cloud');
  const [manualProvider, setManualProvider] = useState('');
  const [ollamaUrl, setOllamaUrl] = useState('http://localhost:11434');
  const [ollamaModel, setOllamaModel] = useState('qwen2.5-coder:7b');
  const [openaiModel, setOpenaiModel] = useState('gpt-4o-mini');
  const [geminiModel, setGeminiModel] = useState('gemini-2.5-flash');
  const [anthropicModel, setAnthropicModel] = useState('claude-3-5-sonnet-latest');
  const [openaiKeyInput, setOpenaiKeyInput] = useState('');
  const [geminiKeyInput, setGeminiKeyInput] = useState('');
  const [anthropicKeyInput, setAnthropicKeyInput] = useState('');
  const [providerTestResult, setProviderTestResult] = useState<Record<string, any> | null>(null);
  const [verifyInferenceResult, setVerifyInferenceResult] = useState<Record<string, any> | null>(null);

  const aiSettingsQuery = useQuery({
    queryKey: ['ai-settings'],
    queryFn: api.getAISettings,
  });

  const aiRegistryQuery = useQuery({
    queryKey: ['ai-registry'],
    queryFn: api.getAIRegistry,
  });

  const projectsListQuery = useQuery({
    queryKey: ['build-studio-projects'],
    queryFn: api.listBuildProjects,
  });

  useEffect(() => {
    const d = aiSettingsQuery.data;
    if (!d) return;
    setRoutingMode(d.routing_mode || 'auto');
    setPreference(d.preference || 'local_first');
    setPrivacyMode(d.privacy_mode || 'redacted_cloud');
    setManualProvider(d.manual_provider || '');
    setOllamaUrl(d.ollama_url || 'http://localhost:11434');
    setOllamaModel(d.ollama_model || 'qwen2.5-coder:7b');
    setOpenaiModel(d.openai_model || 'gpt-4o-mini');
    setGeminiModel(d.gemini_model || 'gemini-2.5-flash');
    setAnthropicModel(d.anthropic_model || 'claude-3-5-sonnet-latest');
  }, [aiSettingsQuery.data]);

  // Recover last active project on refresh
  useEffect(() => {
    const savedId = (() => {
      try {
        return localStorage.getItem('cg_build_studio_project_id');
      } catch {
        return null;
      }
    })();
    if (savedId && !activeProject) {
      api.getBuildProject(savedId)
        .then((res) => {
          if (res.found !== false && res.project_id) {
            setActiveProject(res);
          }
        })
        .catch(() => {});
    }
  }, []);

  // Subscribe to SSE live events for active project
  useEffect(() => {
    const pid = activeProject?.project_id;
    if (!pid || typeof EventSource === 'undefined') return;
    setLiveEvents([]);
    const es = new EventSource(api.getBuildProjectEventsUrl(pid));
    const handle = (ev: MessageEvent) => {
      try {
        const parsed = JSON.parse(ev.data);
        setLiveEvents((prev) => [...prev.slice(-60), parsed]);
      } catch {
        // ignore keepalive parse
      }
    };
    es.onmessage = handle;
    for (const typeName of ['init', 'stage', 'log', 'clarification', 'done', 'error']) {
      es.addEventListener(typeName, handle as EventListener);
    }
    return () => {
      es.close();
    };
  }, [activeProject?.project_id]);

  // Load selected file content from disk
  useEffect(() => {
    const pid = activeProject?.project_id;
    const files: any[] = activeProject?.files || [];
    if (!pid || files.length === 0) return;
    const target = selectedFilePath && files.some((f) => f.path === selectedFilePath)
      ? selectedFilePath
      : files[0].path;
    if (target !== selectedFilePath) setSelectedFilePath(target);
    api.getBuildProjectFile(pid, target)
      .then((res) => setSelectedFileContent(res.content || ''))
      .catch(() => setSelectedFileContent(files[0]?.preview || ''));
  }, [activeProject?.project_id, selectedFilePath]);

  const saveSettingsMut = useMutation({
    mutationFn: () => {
      const payload: Record<string, any> = {
        routing_mode: routingMode,
        preference,
        privacy_mode: privacyMode,
        manual_provider: manualProvider || null,
        ollama_url: ollamaUrl,
        ollama_model: ollamaModel,
        openai_model: openaiModel,
        gemini_model: geminiModel,
        anthropic_model: anthropicModel,
      };
      if (openaiKeyInput.trim()) payload.openai_api_key = openaiKeyInput.trim();
      if (geminiKeyInput.trim()) payload.gemini_api_key = geminiKeyInput.trim();
      if (anthropicKeyInput.trim()) payload.anthropic_api_key = anthropicKeyInput.trim();
      return api.updateAISettings(payload);
    },
    onSuccess: () => {
      setOpenaiKeyInput('');
      setGeminiKeyInput('');
      setAnthropicKeyInput('');
      queryClient.invalidateQueries({ queryKey: ['ai-settings'] });
      queryClient.invalidateQueries({ queryKey: ['ai-registry'] });
    },
  });

  const testProvidersMut = useMutation({
    mutationFn: () => api.testAIProvider(),
    onSuccess: (data) => {
      setProviderTestResult(data.providers || data);
      queryClient.invalidateQueries({ queryKey: ['ai-registry'] });
    },
  });

  const verifyInferenceMut = useMutation({
    mutationFn: ({ provider, modelId }: { provider: string; modelId?: string }) =>
      api.verifyAIInference({ provider, model_id: modelId }),
    onSuccess: (data) => {
      setVerifyInferenceResult(data);
      queryClient.invalidateQueries({ queryKey: ['ai-registry'] });
    },
  });

  const discoverOllamaMut = useMutation({
    mutationFn: () => api.discoverOllamaModels(),
    onSuccess: (data) => {
      if (data.models?.length && !data.models.includes(ollamaModel)) {
        setOllamaModel(data.models[0]);
      }
      setProviderTestResult((prev) => ({ ...(prev || {}), ollama: data }));
    },
  });

  const createMut = useMutation({
    mutationFn: () =>
      api.createBuildProject({
        requirement,
        project_name: projectName,
        skip_clarification: skipClarification,
        install_deps: installDeps,
      }),
    onSuccess: (data) => {
      setActiveProject(data);
      setClarifyAnswers({});
      try {
        localStorage.setItem('cg_build_studio_project_id', data.project_id);
      } catch {
        // ignore
      }
      queryClient.invalidateQueries({ queryKey: ['build-studio-projects'] });
    },
  });

  const clarifyMut = useMutation({
    mutationFn: () => api.clarifyBuildProject(activeProject!.project_id, clarifyAnswers),
    onSuccess: (data) => {
      setActiveProject(data);
      queryClient.invalidateQueries({ queryKey: ['build-studio-projects'] });
    },
  });

  const providersMeta = aiSettingsQuery.data?.providers || {};

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-5">
      {/* Studio Header & Requirement Form */}
      <Card className="p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="rounded-lg border border-[#38BDF8]/30 bg-[#38BDF8]/10 p-2 text-[#38BDF8]">
              <Boxes className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold text-[#E7EDF6]">CausalGate Autonomous Build Studio</h1>
              <p className="mt-0.5 text-xs text-[#91A1B8]">
                Hybrid-AI Requirement Intelligence, Tailored Architecture, Dependency-Aware Synthesis, Isolated Build &amp; Independent Review
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {aiRegistryQuery.data?.host_memory && (
              <StatusBadge
                tone="info"
                label={`Host RAM Advisor: ${aiRegistryQuery.data.host_memory.recommended_model} (${aiRegistryQuery.data.host_memory.available_ram_gb}GB avail)`}
              />
            )}
            <button
              type="button"
              onClick={() => setShowSettings((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#233248] bg-[#172235] px-3 py-1.5 text-xs font-medium text-[#E7EDF6] hover:border-[#38BDF8]/50"
            >
              <Settings className="h-3.5 w-3.5 text-[#38BDF8]" />
              AI Providers &amp; Router Settings
            </button>
          </div>
        </div>

        {/* AI Provider Settings Panel (keys masked server-side) */}
        {showSettings && (
          <div className="rounded-xl border border-[#233248] bg-[#090D14] p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#38BDF8]">
                <KeyRound className="h-3.5 w-3.5" />
                Shared Hybrid AI Infrastructure Settings (Keys AES-256-GCM Encrypted Server-Side)
              </span>
              <div className="flex items-center gap-2">
                <Button variant="secondary" loading={discoverOllamaMut.isPending} onClick={() => discoverOllamaMut.mutate()}>
                  <RefreshCw className="h-3.5 w-3.5" />
                  Discover Ollama Models
                </Button>
                <Button variant="secondary" loading={testProvidersMut.isPending} onClick={() => testProvidersMut.mutate()}>
                  <Activity className="h-3.5 w-3.5" />
                  Test Connectivity
                </Button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
              <label className="text-xs text-[#91A1B8]">
                Routing Mode
                <select value={routingMode} onChange={(e) => setRoutingMode(e.target.value)} className="mt-1 w-full rounded border border-[#233248] bg-[#111B2A] px-2.5 py-1.5 text-xs text-[#E7EDF6]">
                  <option value="auto">Automatic Intelligent Router</option>
                  <option value="manual">Manual Provider Pinning</option>
                </select>
              </label>
              <label className="text-xs text-[#91A1B8]">
                Locality Preference
                <select value={preference} onChange={(e) => setPreference(e.target.value)} className="mt-1 w-full rounded border border-[#233248] bg-[#111B2A] px-2.5 py-1.5 text-xs text-[#E7EDF6]">
                  <option value="local_first">Local-First (Ollama → Cloud Fallback)</option>
                  <option value="cloud_first">Cloud-First (Cloud → Ollama Fallback)</option>
                  <option value="local_only">Local-Only (Never Cloud)</option>
                </select>
              </label>
              <label className="text-xs text-[#91A1B8]">
                Privacy Policy
                <select value={privacyMode} onChange={(e) => setPrivacyMode(e.target.value)} className="mt-1 w-full rounded border border-[#233248] bg-[#111B2A] px-2.5 py-1.5 text-xs text-[#E7EDF6]">
                  <option value="redacted_cloud">Zero-Secret Redacted Cloud</option>
                  <option value="strict_local">Strict Local Only</option>
                  <option value="allow_cloud">Allow Cloud</option>
                </select>
              </label>
              <label className="text-xs text-[#91A1B8]">
                Manual Provider
                <select value={manualProvider} onChange={(e) => setManualProvider(e.target.value)} className="mt-1 w-full rounded border border-[#233248] bg-[#111B2A] px-2.5 py-1.5 text-xs text-[#E7EDF6]">
                  <option value="">Auto Select</option>
                  <option value="ollama">Ollama (Local)</option>
                  <option value="openai">OpenAI</option>
                  <option value="gemini">Google Gemini</option>
                  <option value="anthropic">Anthropic Claude</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 space-y-1.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#E7EDF6]">Ollama (Local)</span>
                  <button
                    type="button"
                    onClick={() => verifyInferenceMut.mutate({ provider: 'ollama', modelId: ollamaModel })}
                    disabled={verifyInferenceMut.isPending}
                    className="rounded border border-[#38BDF8]/40 bg-[#090D14] px-2 py-0.5 text-[10px] font-semibold text-[#38BDF8] hover:bg-[#172235]"
                  >
                    Verify Inference
                  </button>
                </div>
                <input value={ollamaUrl} onChange={(e) => setOllamaUrl(e.target.value)} placeholder="http://localhost:11434" className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
                <input value={ollamaModel} onChange={(e) => setOllamaModel(e.target.value)} placeholder="qwen2.5-coder:7b" className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
              </div>

              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 space-y-1.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#E7EDF6]">OpenAI</span>
                  <div className="flex items-center gap-1">
                    <StatusBadge tone={providersMeta.openai?.configured ? 'safe' : 'warn'} label={providersMeta.openai?.configured ? providersMeta.openai.masked_key : 'No Key'} />
                    <button
                      type="button"
                      onClick={() => verifyInferenceMut.mutate({ provider: 'openai', modelId: openaiModel })}
                      disabled={verifyInferenceMut.isPending}
                      className="rounded border border-[#38BDF8]/40 bg-[#090D14] px-1.5 py-0.5 text-[10px] font-semibold text-[#38BDF8]"
                    >
                      Verify
                    </button>
                  </div>
                </div>
                <input value={openaiModel} onChange={(e) => setOpenaiModel(e.target.value)} placeholder="gpt-4o-mini" className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
                <input type="password" value={openaiKeyInput} onChange={(e) => setOpenaiKeyInput(e.target.value)} placeholder="Update OpenAI API key..." className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
              </div>

              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 space-y-1.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#E7EDF6]">Google Gemini</span>
                  <div className="flex items-center gap-1">
                    <StatusBadge tone={providersMeta.gemini?.configured ? 'safe' : 'warn'} label={providersMeta.gemini?.configured ? providersMeta.gemini.masked_key : 'No Key'} />
                    <button
                      type="button"
                      onClick={() => verifyInferenceMut.mutate({ provider: 'gemini', modelId: geminiModel })}
                      disabled={verifyInferenceMut.isPending}
                      className="rounded border border-[#38BDF8]/40 bg-[#090D14] px-1.5 py-0.5 text-[10px] font-semibold text-[#38BDF8]"
                    >
                      Verify
                    </button>
                  </div>
                </div>
                <input value={geminiModel} onChange={(e) => setGeminiModel(e.target.value)} placeholder="gemini-2.5-flash" className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
                <input type="password" value={geminiKeyInput} onChange={(e) => setGeminiKeyInput(e.target.value)} placeholder="Update Gemini API key..." className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
              </div>

              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 space-y-1.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#E7EDF6]">Anthropic</span>
                  <div className="flex items-center gap-1">
                    <StatusBadge tone={providersMeta.anthropic?.configured ? 'safe' : 'warn'} label={providersMeta.anthropic?.configured ? providersMeta.anthropic.masked_key : 'No Key'} />
                    <button
                      type="button"
                      onClick={() => verifyInferenceMut.mutate({ provider: 'anthropic', modelId: anthropicModel })}
                      disabled={verifyInferenceMut.isPending}
                      className="rounded border border-[#38BDF8]/40 bg-[#090D14] px-1.5 py-0.5 text-[10px] font-semibold text-[#38BDF8]"
                    >
                      Verify
                    </button>
                  </div>
                </div>
                <input value={anthropicModel} onChange={(e) => setAnthropicModel(e.target.value)} placeholder="claude-3-5-sonnet-latest" className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
                <input type="password" value={anthropicKeyInput} onChange={(e) => setAnthropicKeyInput(e.target.value)} placeholder="Update Anthropic API key..." className="w-full rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6]" />
              </div>
            </div>

            {aiRegistryQuery.data?.host_memory && (
              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 text-xs text-[#91A1B8]">
                <span className="font-semibold text-[#38BDF8]">Local Model Memory Advisor:</span>{' '}
                {aiRegistryQuery.data.host_memory.note}
              </div>
            )}

            {verifyInferenceResult && (
              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 font-mono text-[11px] flex flex-wrap items-center justify-between gap-2">
                <span className="text-[#E7EDF6]">
                  Live Inference Check ({verifyInferenceResult.provider}:{verifyInferenceResult.model_id}):{' '}
                  {verifyInferenceResult.ok
                    ? `${verifyInferenceResult.state} · ${Math.round(verifyInferenceResult.latency_ms || 0)}ms · ${verifyInferenceResult.usage?.total_tokens ?? 0} tokens`
                    : `${verifyInferenceResult.state} · ${verifyInferenceResult.error}`}
                </span>
                <StatusBadge
                  tone={verifyInferenceResult.ok ? 'safe' : 'vuln'}
                  label={String(verifyInferenceResult.state || (verifyInferenceResult.ok ? 'Inference successful' : 'Inference failed'))}
                />
              </div>
            )}

            {providerTestResult && (
              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 font-mono text-[11px] space-y-1">
                {Object.entries(providerTestResult).map(([prov, info]: [string, any]) => (
                  <div key={prov} className="flex items-center justify-between gap-2">
                    <span className="text-[#E7EDF6]">{prov}: {info.detail || info.error || (info.available ? 'Connected' : 'Offline')}</span>
                    <StatusBadge tone={info.available ? 'safe' : 'warn'} label={info.available ? 'CONNECTED' : (info.error_code || 'UNAVAILABLE')} />
                  </div>
                ))}
              </div>
            )}

            {aiRegistryQuery.data?.models && (
              <div className="rounded border border-[#233248] bg-[#111B2A] p-2.5 space-y-1.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#91A1B8]">
                  Central LLM Registry (Connectivity &ne; Inference Verified)
                </div>
                <div className="max-h-40 overflow-y-auto space-y-1 font-mono text-[11px]">
                  {(aiRegistryQuery.data.models as any[]).slice(0, 12).map((m) => (
                    <div key={`${m.provider}:${m.model_id}`} className="flex items-center justify-between gap-2 rounded bg-[#090D14] px-2 py-1">
                      <span className="text-[#E7EDF6] truncate">
                        {m.provider}:{m.model_id} {m.is_local ? '(Local)' : '(Cloud)'}
                      </span>
                      <StatusBadge
                        tone={
                          m.verification_state === 'Inference successful' || m.verification_state === 'Connected'
                            ? 'safe'
                            : m.verification_state === 'Inference failed' || m.verification_state === 'Provider unavailable'
                            ? 'vuln'
                            : 'warn'
                        }
                        label={String(m.verification_state || 'Not configured')}
                      />
                    </div>
                  ))}
                  {(aiRegistryQuery.data.non_llm_security_models || []).map((c: any) => (
                    <div key={c.name} className="flex items-center justify-between gap-2 rounded bg-[#090D14] px-2 py-1 opacity-80">
                      <span className="text-[#91A1B8] truncate">{c.name} — {c.role}</span>
                      <StatusBadge tone="info" label="NON-LLM CLASSIFIER" />
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="flex justify-end">
              <Button loading={saveSettingsMut.isPending} onClick={() => saveSettingsMut.mutate()}>
                Save Provider Configuration
              </Button>
            </div>
          </div>
        )}

        <div className="grid gap-3 md:grid-cols-[240px_1fr]">
          <label className="text-xs font-medium text-[#91A1B8]">
            Project Name
            <input
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="mt-1 w-full rounded-lg border border-[#233248] bg-[#090D14] px-3 py-2 text-sm text-[#E7EDF6]"
            />
          </label>
          <label className="text-xs font-medium text-[#91A1B8]">
            Natural-Language Requirement
            <textarea
              rows={5}
              value={requirement}
              onChange={(e) => setRequirement(e.target.value)}
              placeholder="Build an advanced network security monitoring system that detects suspicious traffic, records security events in SQLite, and displays them on a live dashboard..."
              className="mt-1 w-full resize-y rounded-lg border border-[#233248] bg-[#090D14] px-3 py-2 text-sm text-[#E7EDF6]"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4 text-xs text-[#91A1B8]">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={skipClarification} onChange={(e) => setSkipClarification(e.target.checked)} className="accent-[#38BDF8]" />
              Skip clarification prompts
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={installDeps} onChange={(e) => setInstallDeps(e.target.checked)} className="accent-[#38BDF8]" />
              Install generated dependencies in isolated workspace
            </label>
          </div>

          <Button
            loading={createMut.isPending}
            disabled={requirement.trim().length < 10}
            onClick={() => createMut.mutate()}
          >
            <Hammer className="h-4 w-4" />
            Generate &amp; Verify Project
          </Button>
        </div>

        {createMut.isError && <ErrorBanner message={(createMut.error as Error)?.message || 'Build request failed'} />}
      </Card>

      {/* Clarification Pause Card */}
      {activeProject?.build_status === 'NEEDS_CLARIFICATION' && (
        <Card className="border border-[#F59E0B]/40 p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F59E0B]">
            <HelpCircle className="h-4 w-4" />
            Clarification Required Before Architecture Design
          </div>
          <div className="space-y-3">
            {(activeProject.clarification_questions || []).map((q: string, idx: number) => (
              <label key={idx} className="block text-xs text-[#E7EDF6]">
                {idx + 1}. {q}
                <input
                  type="text"
                  value={clarifyAnswers[q] || ''}
                  onChange={(e) => setClarifyAnswers((prev) => ({ ...prev, [q]: e.target.value }))}
                  placeholder="Provide answer..."
                  className="mt-1 w-full rounded-lg border border-[#233248] bg-[#090D14] px-3 py-2 text-xs text-[#E7EDF6]"
                />
              </label>
            ))}
          </div>
          <div className="flex justify-end">
            <Button loading={clarifyMut.isPending} onClick={() => clarifyMut.mutate()}>
              Resume Synthesis With Answers
            </Button>
          </div>
        </Card>
      )}

      {/* Active Build Result */}
      {activeProject && (
        <>
          {activeProject.error && (
            <ErrorBanner message={`${activeProject.build_status}: ${activeProject.error}`} />
          )}

          <div className="grid gap-4 lg:grid-cols-3">
            {/* Architecture & Routing */}
            <Card className="p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[#38BDF8]">
                  <Cpu className="h-3.5 w-3.5" />
                  Architecture &amp; Route
                </span>
                <StatusBadge tone={statusTone(activeProject.build_status)} label={String(activeProject.build_status)} />
              </div>
              {activeProject.route && (
                <div className="rounded bg-[#090D14] p-2 font-mono text-[11px] text-[#91A1B8] space-y-1">
                  <div>
                    Provider: <span className="text-[#E7EDF6]">{activeProject.route.provider}:{activeProject.route.model}</span>
                    {activeProject.route.redactions_applied > 0 && ` · Firewall redacted ${activeProject.route.redactions_applied} item(s)`}
                  </div>
                  {(activeProject.model_calls || []).length > 0 && (
                    <div className="text-[10px] text-[#91A1B8]">
                      Pipeline LLM calls ({activeProject.model_calls.length}):{' '}
                      {(activeProject.model_calls as any[]).map((c) => `${c.stage}[${c.model_id}:${c.total_tokens || 0}tok]`).join(', ')}
                    </div>
                  )}
                  {activeProject.execution_isolation?.warning && (
                    <div className="text-[10px] text-[#F59E0B]">
                      {activeProject.execution_isolation.warning}
                    </div>
                  )}
                </div>
              )}
              <dl className="space-y-2 text-xs">
                {Object.entries(activeProject.architecture || {}).slice(0, 6).map(([key, value]) => (
                  <div key={key}>
                    <dt className="text-[11px] text-[#91A1B8]">{key}</dt>
                    <dd className="text-[#E7EDF6] break-words">
                      {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                    </dd>
                  </div>
                ))}
              </dl>
            </Card>

            {/* Dependency-Aware Task Plan */}
            <Card className="p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wide text-[#38BDF8]">Dependency Task DAG</span>
                <StatusBadge tone="info" label={`${(activeProject.task_plan || []).length} tasks`} />
              </div>
              <div className="max-h-72 overflow-y-auto space-y-2">
                {(activeProject.task_plan || []).map((task: any) => (
                  <div key={task.id} className="rounded border border-[#233248] bg-[#090D14] p-2 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex items-center gap-1.5 text-[#E7EDF6] font-medium">
                        {task.status === 'DONE' ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-[#10B981]" />
                        ) : task.status === 'FAILED' ? (
                          <XCircle className="h-3.5 w-3.5 text-[#F43F5E]" />
                        ) : (
                          <Hammer className="h-3.5 w-3.5 text-[#F59E0B]" />
                        )}
                        {task.title}
                      </span>
                      <span className="font-mono text-[10px] text-[#91A1B8]">{task.role}</span>
                    </div>
                    {task.target_files?.length > 0 && (
                      <div className="font-mono text-[10px] text-[#38BDF8] truncate">
                        owns: {task.target_files.join(', ')}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Card>

            {/* Independent Review */}
            <Card className="p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[#10B981]">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Independent Review
                </span>
                <StatusBadge tone={statusTone(activeProject.review?.status)} label={String(activeProject.review?.status || 'PENDING')} />
              </div>
              <div className="space-y-1.5 text-xs">
                {(activeProject.review?.assertions || []).map((a: string, i: number) => (
                  <div key={i} className="text-[#10B981]">✓ {a}</div>
                ))}
                {(activeProject.review?.findings || []).map((f: string, i: number) => (
                  <div key={i} className="text-[#F43F5E]">• {f}</div>
                ))}
                {activeProject.review?.llm_review_note && (
                  <div className="rounded bg-[#090D14] p-2 text-[11px] text-[#91A1B8]">
                    {activeProject.review.llm_review_note}
                  </div>
                )}
              </div>
            </Card>
          </div>

          {/* Generated Files Explorer + Viewer */}
          {(activeProject.files || []).length > 0 && (
            <Card className="grid grid-cols-1 lg:grid-cols-[260px_1fr] overflow-hidden">
              <div className="border-b border-[#233248] lg:border-b-0 lg:border-r bg-[#090D14] p-3 space-y-1.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#91A1B8]">
                  Generated Files ({activeProject.files.length})
                </div>
                {activeProject.files.map((f: any) => (
                  <button
                    key={f.path}
                    type="button"
                    onClick={() => setSelectedFilePath(f.path)}
                    className={`flex w-full items-center justify-between rounded px-2.5 py-1.5 text-left font-mono text-xs ${
                      selectedFilePath === f.path
                        ? 'bg-[#172235] text-[#38BDF8]'
                        : 'text-[#91A1B8] hover:bg-[#111B2A] hover:text-[#E7EDF6]'
                    }`}
                  >
                    <span className="flex items-center gap-1.5 truncate">
                      <FileCode2 className="h-3.5 w-3.5 shrink-0" />
                      {f.path}
                    </span>
                    <span className="text-[10px] opacity-60">{f.size_bytes}B</span>
                  </button>
                ))}
              </div>
              <pre className="max-h-96 overflow-auto bg-[#0D1420] p-4 font-mono text-xs text-[#E7EDF6]">
                {selectedFileContent || 'Select a file to inspect generated code.'}
              </pre>
            </Card>
          )}

          {/* Real Build / Test / SSE Terminal */}
          <Card className="overflow-hidden">
            <div className="flex items-center justify-between border-b border-[#233248] bg-[#0D1420] px-4 py-3">
              <span className="flex items-center gap-2 text-sm font-medium text-[#E7EDF6]">
                <Terminal className="h-4 w-4 text-[#38BDF8]" />
                Isolated Build, Test &amp; Verification Output
              </span>
              <StatusBadge tone={statusTone(activeProject.build_status)} label={`STATUS: ${activeProject.build_status}`} />
            </div>
            <pre className="max-h-80 overflow-auto bg-[#090D14] p-4 font-mono text-xs text-slate-200">
              {(activeProject.terminal || []).join('\n')}
              {liveEvents.length > 0 && `\n\n--- SSE Events (${liveEvents.length}) ---\n` + liveEvents.map((e) => `[${e.stage}] ${e.message}`).join('\n')}
            </pre>
          </Card>
        </>
      )}

      {/* Persisted Build Studio History */}
      {projectsListQuery.data?.projects && projectsListQuery.data.projects.length > 0 && (
        <Card className="p-4 space-y-2">
          <div className="text-xs font-semibold uppercase tracking-wider text-[#91A1B8]">
            Persisted Build Studio Projects (Recoverable Across Refresh)
          </div>
          <div className="space-y-1.5">
            {projectsListQuery.data.projects.slice(0, 6).map((p: any) => (
              <button
                key={p.project_id}
                type="button"
                onClick={() =>
                  api.getBuildProject(p.project_id).then((full) => {
                    if (full.found !== false) setActiveProject(full);
                  })
                }
                className="flex w-full items-center justify-between rounded-lg border border-[#233248] bg-[#090D14] px-3 py-2 text-left font-mono text-xs hover:border-[#38BDF8]/40"
              >
                <span className="truncate text-[#E7EDF6]">{p.project_name} — {p.requirement.slice(0, 60)}</span>
                <StatusBadge tone={statusTone(p.build_status)} label={p.build_status} />
              </button>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
