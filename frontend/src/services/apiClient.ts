import { z } from 'zod';
import {
  ApiErrorSchema,
  AuditHistoryRecord,
  AuditResponse,
  AuditResponseSchema,
  FirewallPreviewResponse,
  HealthResponse,
  HealthResponseSchema,
  ModelSummary,
  PatchFlipResponse,
  PatchFlipResponseSchema,
  PresetItem,
  RedTeamResponse,
  RedTeamResponseSchema,
  StressTestResponse,
  StressTestResponseSchema,
  ThresholdResponse,
  VerifyPatchResponse,
} from '../types/api';

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';

let _lastApiLatencyMs: number | null = null;
export function getLastApiLatencyMs(): number | null {
  return _lastApiLatencyMs;
}

export class ApiClientError extends Error {
  code: string;
  status: number;
  requestId?: string | null;
  stage?: string;
  isOffline: boolean;

  constructor(
    message: string,
    opts: { code?: string; status?: number; requestId?: string | null; stage?: string; isOffline?: boolean } = {}
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.code = opts.code || 'API_ERROR';
    this.status = opts.status || 0;
    this.requestId = opts.requestId;
    this.stage = opts.stage;
    this.isOffline = Boolean(opts.isOffline);
  }
}

function makeRequestId(): string {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `cg-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
}

async function requestJson<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number; schema?: z.ZodType<T> } = {}
): Promise<T> {
  const { timeoutMs = 20000, schema, headers, ...rest } = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const reqId = makeRequestId();
  const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();

  try {
    const resp = await fetch(`${BASE_URL}${path}`, {
      ...rest,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        'X-Request-ID': reqId,
        ...(headers || {}),
      },
    });
    const endedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
    _lastApiLatencyMs = Math.round((endedAt - startedAt) * 10) / 10;

    const text = await resp.text();
    let parsed: unknown = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = null;
    }

    if (!resp.ok) {
      const errObj = ApiErrorSchema.safeParse(parsed);
      if (errObj.success) {
        throw new ApiClientError(errObj.data.message, {
          code: errObj.data.error_code,
          status: resp.status,
          requestId: errObj.data.request_id || reqId,
          stage: errObj.data.stage,
        });
      }
      throw new ApiClientError(`HTTP ${resp.status}: ${text || resp.statusText}`, {
        status: resp.status,
        requestId: reqId,
      });
    }

    if (schema) {
      const validated = schema.safeParse(parsed);
      if (!validated.success) {
        throw new ApiClientError(
          `Response schema mismatch on ${path}: ${validated.error.issues[0]?.message}`,
          { code: 'SCHEMA_MISMATCH', status: resp.status, requestId: reqId }
        );
      }
      return validated.data;
    }
    return parsed as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiClientError(`Request to ${path} timed out after ${timeoutMs}ms.`, {
        code: 'TIMEOUT',
        requestId: reqId,
      });
    }
    throw new ApiClientError('Backend unreachable. Verify FastAPI server is running on port 8000.', {
      code: 'BACKEND_OFFLINE',
      isOffline: true,
      requestId: reqId,
    });
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  getHealth: (): Promise<HealthResponse> =>
    requestJson('/api/health', { schema: HealthResponseSchema, timeoutMs: 5000 }),

  getSystemStatus: (): Promise<Record<string, any>> =>
    requestJson('/api/system/status', { timeoutMs: 8000 }),

  getModels: (): Promise<{
    active_model: string | null;
    tokenizer: { source_name: string | null; vocab_size: number };
    models: ModelSummary[];
    training_histories: Record<string, any>;
  }> => requestJson('/api/models', { timeoutMs: 8000 }),

  getDatasetStatus: (): Promise<Record<string, any>> =>
    requestJson('/api/dataset/status', { timeoutMs: 8000 }),

  getMetrics: (): Promise<Record<string, any>> =>
    requestJson('/api/metrics', { timeoutMs: 10000 }),

  getPresets: (): Promise<{ presets: PresetItem[]; disclaimer: string }> =>
    requestJson('/api/presets', { timeoutMs: 5000 }),

  getTransforms: (): Promise<{ transforms: string[] }> =>
    requestJson('/api/transforms', { timeoutMs: 5000 }),

  getThreshold: (modelName: string, alpha: number): Promise<ThresholdResponse> =>
    requestJson(`/api/threshold?model_name=${encodeURIComponent(modelName)}&alpha=${alpha}`, {
      timeoutMs: 5000,
    }),

  runAudit: (payload: {
    source: string;
    language: string;
    model_name: string;
    alpha: number;
    include_explanation?: boolean;
    explanation_method?: 'gradient' | 'gnn_explainer' | 'counterfactual';
    retain_source?: boolean;
  }): Promise<AuditResponse> =>
    requestJson('/api/audit', {
      method: 'POST',
      body: JSON.stringify(payload),
      schema: AuditResponseSchema,
      timeoutMs: 30000,
    }),

  previewFirewall: (payload: {
    source: string;
    suspicious_lines?: number[];
    cwe_hints?: string[];
    include_full_source?: boolean;
  }): Promise<FirewallPreviewResponse> =>
    requestJson('/api/firewall/preview', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 10000,
    }),

  lookupRag: (payload: {
    code_slice: string;
    is_flagged?: boolean;
    cwe_hints?: string[];
    use_ollama?: boolean;
  }): Promise<Record<string, any>> =>
    requestJson('/api/rag/lookup', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 15000,
    }),

  verifyPatch: (payload: {
    vulnerable_source: string;
    patched_source: string;
    language: string;
    model_name: string;
    alpha: number;
  }): Promise<VerifyPatchResponse> =>
    requestJson('/api/verify-patch', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 25000,
    }),

  runStressTest: (payload: {
    source: string;
    transform_name: string;
    language: string;
    model_name: string;
    alpha: number;
    variant?: number;
  }): Promise<StressTestResponse> =>
    requestJson('/api/stress-test', {
      method: 'POST',
      body: JSON.stringify(payload),
      schema: StressTestResponseSchema,
      timeoutMs: 25000,
    }),

  runPatchFlip: (payload: {
    vulnerable_source: string;
    fixed_source: string;
    language: string;
    model_name: string;
    alpha: number;
  }): Promise<PatchFlipResponse> =>
    requestJson('/api/patchflip', {
      method: 'POST',
      body: JSON.stringify(payload),
      schema: PatchFlipResponseSchema,
      timeoutMs: 25000,
    }),

  runRedTeam: (payload: {
    source: string;
    language: string;
    model_name: string;
    alpha: number;
    max_depth?: number;
    max_attempts?: number;
  }): Promise<RedTeamResponse> =>
    requestJson('/api/redteam', {
      method: 'POST',
      body: JSON.stringify(payload),
      schema: RedTeamResponseSchema,
      timeoutMs: 30000,
    }),

  runExperiment: (payload: {
    experiment_type: 'cpu_benchmark' | 'calibrate';
    model_name: string;
    target_functions?: number;
    warmup_runs?: number;
  }): Promise<Record<string, any>> =>
    requestJson('/api/experiments/run', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 60000,
    }),

  getHistory: (params: { search?: string; verdict?: string; model?: string } = {}): Promise<{
    count: number;
    records: AuditHistoryRecord[];
  }> => {
    const qs = new URLSearchParams();
    if (params.search) qs.set('search', params.search);
    if (params.verdict) qs.set('verdict', params.verdict);
    if (params.model) qs.set('model', params.model);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson(`/api/history${suffix}`, { timeoutMs: 8000 });
  },

  deleteHistory: (auditId: string): Promise<{ deleted: boolean; audit_id: string }> =>
    requestJson(`/api/history/${encodeURIComponent(auditId)}`, {
      method: 'DELETE',
      timeoutMs: 8000,
    }),

  listCheckpoints: (): Promise<{ count: number; checkpoints: Record<string, any>[] }> =>
    requestJson('/api/checkpoints', { timeoutMs: 8000 }),

  createCheckpoint: (payload: {
    source: string;
    language: string;
    label?: string;
    model_name: string;
    alpha: number;
  }): Promise<Record<string, any>> =>
    requestJson('/api/checkpoints', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 15000,
    }),

  restoreCheckpoint: (checkpointId: string): Promise<Record<string, any>> =>
    requestJson(`/api/checkpoints/${encodeURIComponent(checkpointId)}/restore`, {
      method: 'POST',
      timeoutMs: 8000,
    }),

  proposePatchReview: (payload: {
    source: string;
    patched_source_override?: string;
    strategy?: 'defensive' | 'minimal';
    language: string;
    model_name: string;
    alpha: number;
    target_file?: string;
    use_ollama?: boolean;
  }): Promise<Record<string, any>> =>
    requestJson('/api/review/propose', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 30000,
    }),

  getApproval: (approvalId: string): Promise<Record<string, any>> =>
    requestJson(`/api/approvals/${encodeURIComponent(approvalId)}`, { timeoutMs: 8000 }),

  commitApproval: (
    approvalId: string,
    payload: {
      decision: 'approve' | 'reject';
      approval_token?: string;
      manual_override?: boolean;
      apply_to_disk?: boolean;
      target_file?: string;
    }
  ): Promise<Record<string, any>> =>
    requestJson(`/api/approvals/${encodeURIComponent(approvalId)}/commit`, {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 15000,
    }),

  getReplayCard: (
    approvalId: string,
    encrypt = false
  ): Promise<{ approval_id: string; markdown: string; html: string; encrypted_bundle: any }> =>
    requestJson(
      `/api/approvals/${encodeURIComponent(approvalId)}/replay-card?encrypt=${encrypt ? 'true' : 'false'}`,
      { timeoutMs: 10000 }
    ),

  listEngineerSamples: (): Promise<{ samples: Record<string, any>[] }> =>
    requestJson('/api/engineer/samples', { timeoutMs: 10000 }),

  importEngineerCode: (payload: {
    filename: string;
    code: string;
    language?: string;
  }): Promise<Record<string, any>> =>
    requestJson('/api/engineer/import-code', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 20000,
    }),

  importEngineerProject: (payload: {
    project_name?: string;
    files: { path: string; content: string }[];
  }): Promise<Record<string, any>> =>
    requestJson('/api/engineer/import-project', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 30000,
    }),

  readEngineerFile: (projectPath: string, file?: string): Promise<Record<string, any>> => {
    const qs = new URLSearchParams({ project_path: projectPath });
    if (file) qs.set('file', file);
    return requestJson(`/api/engineer/file?${qs.toString()}`, { timeoutMs: 10000 });
  },

  appendEngineerContext: (
    taskId: string,
    payload: { files?: { path: string; content: string }[]; note?: string }
  ): Promise<Record<string, any>> =>
    requestJson(`/api/engineer/tasks/${encodeURIComponent(taskId)}/context`, {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 30000,
    }),

  getEngineerTask: (taskId: string): Promise<Record<string, any>> =>
    requestJson(`/api/engineer/tasks/${encodeURIComponent(taskId)}`, { timeoutMs: 10000 }),

  getAISettings: (): Promise<Record<string, any>> =>
    requestJson('/api/ai/settings', { timeoutMs: 8000 }),

  updateAISettings: (payload: Record<string, any>): Promise<Record<string, any>> =>
    requestJson('/api/ai/settings', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 10000,
    }),

  testAIProvider: (provider?: string): Promise<Record<string, any>> =>
    requestJson('/api/ai/test-connection', {
      method: 'POST',
      body: JSON.stringify({ provider: provider || null }),
      timeoutMs: 15000,
    }),

  getAIRegistry: (): Promise<Record<string, any>> =>
    requestJson('/api/ai/registry', { timeoutMs: 12000 }),

  verifyAIInference: (payload: {
    provider: string;
    model_id?: string;
  }): Promise<Record<string, any>> =>
    requestJson('/api/ai/verify-inference', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 45000,
    }),

  discoverOllamaModels: (): Promise<Record<string, any>> =>
    requestJson('/api/ai/ollama/models', { timeoutMs: 8000 }),

  createBuildProject: (payload: {
    requirement: string;
    project_name?: string;
    skip_clarification?: boolean;
    preferred_provider?: string;
    install_deps?: boolean;
  }): Promise<Record<string, any>> =>
    requestJson('/api/build-studio/create', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 180000,
    }),

  clarifyBuildProject: (
    projectId: string,
    answers: Record<string, string>
  ): Promise<Record<string, any>> =>
    requestJson(`/api/build-studio/projects/${encodeURIComponent(projectId)}/clarify`, {
      method: 'POST',
      body: JSON.stringify({ answers }),
      timeoutMs: 180000,
    }),

  listBuildProjects: (): Promise<{ projects: Record<string, any>[] }> =>
    requestJson('/api/build-studio/projects', { timeoutMs: 10000 }),

  getBuildProject: (projectId: string): Promise<Record<string, any>> =>
    requestJson(`/api/build-studio/projects/${encodeURIComponent(projectId)}`, { timeoutMs: 10000 }),

  getBuildProjectFile: (projectId: string, path: string): Promise<Record<string, any>> =>
    requestJson(
      `/api/build-studio/projects/${encodeURIComponent(projectId)}/file?path=${encodeURIComponent(path)}`,
      { timeoutMs: 10000 }
    ),

  getBuildProjectEventsUrl: (projectId: string): string =>
    `${BASE_URL}/api/build-studio/projects/${encodeURIComponent(projectId)}/events`,

  analyzeProject: (payload: {
    project_path: string;
    scope?: string;
    scope_target?: string;
    objective?: string;
    task_id?: string;
  }): Promise<Record<string, any>> =>
    requestJson('/api/engineer/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 60000,
    }),

  runEngineerRepair: (payload: {
    project_path: string;
    max_attempts?: number;
    candidate_overrides?: Record<string, string>;
    scope?: string;
    scope_target?: string;
    objective?: string;
    task_id?: string;
    use_llm?: boolean;
  }): Promise<Record<string, any>> =>
    requestJson('/api/engineer/repair', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 120000,
    }),

  listRepairSessions: (): Promise<{ sessions: Record<string, any>[] }> =>
    requestJson('/api/engineer/sessions', { timeoutMs: 10000 }),

  getRepairSession: (sessionId: string): Promise<Record<string, any>> =>
    requestJson(`/api/engineer/sessions/${encodeURIComponent(sessionId)}`, { timeoutMs: 10000 }),

  approveRepairSession: (sessionId: string): Promise<Record<string, any>> =>
    requestJson(`/api/engineer/sessions/${encodeURIComponent(sessionId)}/approve`, {
      method: 'POST',
      timeoutMs: 15000,
    }),

  rollbackRepairSession: (sessionId: string): Promise<Record<string, any>> =>
    requestJson(`/api/engineer/sessions/${encodeURIComponent(sessionId)}/rollback`, {
      method: 'POST',
      timeoutMs: 15000,
    }),

  rejectRepairSession: (sessionId: string): Promise<Record<string, any>> =>
    requestJson(`/api/engineer/sessions/${encodeURIComponent(sessionId)}/reject`, {
      method: 'POST',
      timeoutMs: 15000,
    }),
};
