import { create } from 'zustand';
import {
  AuditResponse,
  PatchFlipResponse,
  RedTeamResponse,
  StressTestResponse,
} from '../types/api';

export type ProofDrawerTab =
  | 'verdict'
  | 'explanation'
  | 'robustness'
  | 'patchflip'
  | 'redteam'
  | 'riskdial'
  | 'efficiency'
  | 'honesty';

export type EdgeFilterGroup = 'AST' | 'CFG' | 'DFG' | 'CALL';

interface WorkbenchState {
  source: string;
  fixedSource: string;
  language: 'c' | 'cpp';
  modelName: string;
  alpha: number;
  explanationMethod: 'gradient' | 'gnn_explainer' | 'counterfactual';
  retainSource: boolean;
  selectedPresetId: string | null;
  selectedLine: number | null;
  selectedNodeId: number | null;
  activeTab: ProofDrawerTab;
  subgraphOnly: boolean;
  blastRadiusOnly: boolean;
  edgeFilters: Record<EdgeFilterGroup, boolean>;
  pinnedNotes: Record<number, string[]>;
  trustBoundaryMode: 'on_device' | 'selective_handoff';

  auditResult: AuditResponse | null;
  stressResult: StressTestResponse | null;
  patchResult: PatchFlipResponse | null;
  redteamResult: RedTeamResponse | null;

  setSource: (source: string) => void;
  setFixedSource: (source: string) => void;
  setLanguage: (lang: 'c' | 'cpp') => void;
  setModelName: (modelName: string) => void;
  setAlpha: (alpha: number) => void;
  setExplanationMethod: (method: 'gradient' | 'gnn_explainer' | 'counterfactual') => void;
  setRetainSource: (retain: boolean) => void;
  setSelectedPresetId: (id: string | null) => void;
  setSelectedLine: (line: number | null) => void;
  setSelectedNodeId: (nodeId: number | null) => void;
  setActiveTab: (tab: ProofDrawerTab) => void;
  setSubgraphOnly: (v: boolean) => void;
  setBlastRadiusOnly: (v: boolean) => void;
  toggleEdgeFilter: (group: EdgeFilterGroup) => void;
  addPinnedNote: (line: number, note: string) => void;
  removePinnedNote: (line: number, index: number) => void;
  setTrustBoundaryMode: (mode: 'on_device' | 'selective_handoff') => void;

  setAuditResult: (res: AuditResponse | null) => void;
  setStressResult: (res: StressTestResponse | null) => void;
  setPatchResult: (res: PatchFlipResponse | null) => void;
  setRedteamResult: (res: RedTeamResponse | null) => void;
}

const DEFAULT_CODE = `#include <string.h>

void process_username(const char *user_input) {
    char username_buf[32];
    if (user_input == NULL) {
        return;
    }
    strcpy(username_buf, user_input);
}
`;

const DEFAULT_FIXED = `#include <string.h>
#include <stdio.h>

void process_username(const char *user_input) {
    char username_buf[32];
    if (user_input == NULL) {
        return;
    }
    snprintf(username_buf, sizeof(username_buf), "%s", user_input);
}
`;

export const useWorkbenchStore = create<WorkbenchState>((set) => ({
  source: DEFAULT_CODE,
  fixedSource: DEFAULT_FIXED,
  language: 'c',
  modelName: 'causalgate',
  alpha: 0.05,
  explanationMethod: 'gradient',
  retainSource: false,
  selectedPresetId: 'cwe-787-oob-write',
  selectedLine: null,
  selectedNodeId: null,
  activeTab: 'verdict',
  subgraphOnly: false,
  blastRadiusOnly: false,
  edgeFilters: { AST: true, CFG: true, DFG: true, CALL: true },
  pinnedNotes: {},
  trustBoundaryMode: 'on_device',

  auditResult: null,
  stressResult: null,
  patchResult: null,
  redteamResult: null,

  setSource: (source) => set({ source }),
  setFixedSource: (fixedSource) => set({ fixedSource }),
  setLanguage: (language) => set({ language }),
  setModelName: (modelName) => set({ modelName }),
  setAlpha: (alpha) => set({ alpha }),
  setExplanationMethod: (explanationMethod) => set({ explanationMethod }),
  setRetainSource: (retainSource) => set({ retainSource }),
  setSelectedPresetId: (selectedPresetId) => set({ selectedPresetId }),
  setSelectedLine: (selectedLine) => set({ selectedLine }),
  setSelectedNodeId: (selectedNodeId) => set({ selectedNodeId }),
  setActiveTab: (activeTab) => set({ activeTab }),
  setSubgraphOnly: (subgraphOnly) => set({ subgraphOnly }),
  setBlastRadiusOnly: (blastRadiusOnly) => set({ blastRadiusOnly }),
  toggleEdgeFilter: (group) =>
    set((s) => ({ edgeFilters: { ...s.edgeFilters, [group]: !s.edgeFilters[group] } })),
  addPinnedNote: (line, note) =>
    set((s) => {
      const cleaned = note.trim();
      if (!cleaned) return s;
      const prev = s.pinnedNotes[line] || [];
      if (prev.length >= 5) return s;
      return { pinnedNotes: { ...s.pinnedNotes, [line]: [...prev, cleaned] } };
    }),
  removePinnedNote: (line, index) =>
    set((s) => {
      const prev = s.pinnedNotes[line] || [];
      const next = prev.filter((_, idx) => idx !== index);
      const copy = { ...s.pinnedNotes };
      if (next.length === 0) delete copy[line];
      else copy[line] = next;
      return { pinnedNotes: copy };
    }),
  setTrustBoundaryMode: (trustBoundaryMode) => set({ trustBoundaryMode }),

  setAuditResult: (auditResult) => set({ auditResult }),
  setStressResult: (stressResult) => set({ stressResult }),
  setPatchResult: (patchResult) => set({ patchResult }),
  setRedteamResult: (redteamResult) => set({ redteamResult }),
}));
