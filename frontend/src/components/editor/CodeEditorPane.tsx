import React, { useEffect, useRef, useState } from 'react';
import Editor, { OnMount } from '@monaco-editor/react';
import { Copy, Eraser, FileCode2, Pin, RotateCcw, Search, Upload, X } from 'lucide-react';
import { useWorkbenchStore } from '../../stores/workbenchStore';
import { Button, StatusBadge } from '../shared/UI';
import { CheckpointTimeline } from './CheckpointTimeline';

export function CodeEditorPane({
  onToast,
  onReset,
  isAuditing,
}: {
  onToast: (msg: string) => void;
  onReset: () => void;
  isAuditing?: boolean;
}) {
  const {
    source,
    language,
    setSource,
    selectedLine,
    setSelectedLine,
    auditResult,
    pinnedNotes,
    addPinnedNote,
    removePinnedNote,
  } = useWorkbenchStore();

  const editorRef = useRef<any>(null);
  const monacoRef = useRef<any>(null);
  const decorationsRef = useRef<string[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [noteDraft, setNoteDraft] = useState('');

  const handleMount: OnMount = (editor, monaco) => {
    editorRef.current = editor;
    monacoRef.current = monaco;
    editor.onMouseDown((e: any) => {
      if (e?.target?.position?.lineNumber) {
        setSelectedLine(e.target.position.lineNumber);
      }
    });
  };

  useEffect(() => {
    const editor = editorRef.current;
    const monaco = monacoRef.current;
    if (!editor || !monaco) return;

    const newDecos: any[] = [];
    const lineScores = auditResult?.explanation?.line_scores || {};

    for (const [lnStr, score] of Object.entries(lineScores)) {
      const ln = Number(lnStr);
      if (!Number.isFinite(ln) || ln < 1 || score < 0.25) continue;
      newDecos.push({
        range: new monaco.Range(ln, 1, ln, 1),
        options: {
          isWholeLine: true,
          className: score >= 0.55 ? 'cg-line-highlight-high' : 'cg-line-highlight-med',
          hoverMessage: {
            value: `**CausalGate Attribution**: ${score.toFixed(3)} (interpretation signal, not proof)`,
          },
        },
      });
    }

    if (selectedLine && selectedLine >= 1) {
      newDecos.push({
        range: new monaco.Range(selectedLine, 1, selectedLine, 1),
        options: {
          isWholeLine: true,
          className: 'cg-line-selected',
        },
      });
    }

    for (const [lnStr, notes] of Object.entries(pinnedNotes)) {
      const ln = Number(lnStr);
      if (!Number.isFinite(ln) || ln < 1 || notes.length === 0) continue;
      newDecos.push({
        range: new monaco.Range(ln, 1, ln, 1),
        options: {
          isWholeLine: false,
          glyphMarginClassName: 'cg-pinned-glyph',
          hoverMessage: {
            value: `**Pinned Remediation Notes (L${ln}, ${notes.length}/5)**:\n${notes
              .map((n, i) => `${i + 1}. ${n}`)
              .join('\n')}`,
          },
        },
      });
    }

    decorationsRef.current = editor.deltaDecorations(decorationsRef.current, newDecos);
  }, [auditResult, selectedLine, pinnedNotes]);

  useEffect(() => {
    const editor = editorRef.current;
    if (editor && selectedLine && selectedLine >= 1) {
      editor.revealLineInCenter(selectedLine);
    }
  }, [selectedLine]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(source);
      onToast('Source copied to clipboard');
    } catch {
      onToast('Clipboard unavailable');
    }
  };

  const handleFindReplace = () => {
    const editor = editorRef.current;
    if (!editor) return;
    editor.focus();
    const action = editor.getAction('editor.action.startFindReplaceAction');
    if (action) {
      action.run();
    } else {
      editor.trigger('keyboard', 'actions.find', null);
    }
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setSource(reader.result);
        onToast(`Loaded ${file.name}`);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const suspiciousLines = auditResult?.explanation?.suspicious_lines || [];
  const lineCount = source ? source.split('\n').length : 0;

  return (
    <div className="flex h-full flex-col bg-[#0D1420]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#233248] px-3 py-2">
        <div className="flex items-center gap-2">
          <FileCode2 className="h-4 w-4 text-[#38BDF8]" />
          <span className="text-xs font-semibold text-[#E7EDF6]">Source Editor</span>
          <StatusBadge tone="muted" label={`${language.toUpperCase()} · ${lineCount}L`} />
          {isAuditing && <StatusBadge tone="info" label="PARSING..." />}
        </div>
        <div className="flex items-center gap-1">
          <input
            ref={fileInputRef}
            type="file"
            accept=".c,.cpp,.cc,.cxx,.h,.hpp"
            className="hidden"
            onChange={handleUpload}
          />
          <Button
            size="sm"
            variant="ghost"
            title="Find & Replace"
            aria-label="Find and replace"
            onClick={handleFindReplace}
          >
            <Search className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            title="Upload C/C++ source file"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Upload</span>
          </Button>
          <Button size="sm" variant="ghost" title="Copy source" aria-label="Copy source" onClick={handleCopy}>
            <Copy className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            title="Reset to active preset"
            aria-label="Reset source"
            onClick={onReset}
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            title="Clear editor"
            aria-label="Clear editor"
            onClick={() => setSource('')}
          >
            <Eraser className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      <div className="min-h-[300px] flex-1">
        <Editor
          height="100%"
          language={language === 'cpp' ? 'cpp' : 'c'}
          theme="vs-dark"
          value={source}
          onChange={(val) => setSource(val || '')}
          onMount={handleMount}
          options={{
            minimap: { enabled: false },
            fontSize: 13,
            fontFamily: "'JetBrains Mono', monospace",
            lineNumbers: 'on',
            scrollBeyondLastLine: false,
            automaticLayout: true,
            padding: { top: 10 },
          }}
        />
      </div>

      {(suspiciousLines.length > 0 || selectedLine != null) && (
        <div className="max-h-48 overflow-y-auto border-t border-[#233248] bg-[#111B2A] px-3 py-2 space-y-2">
          {suspiciousLines.length > 0 && (
            <div>
              <div className="mb-1 flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[#91A1B8]">
                <span>Line Attribution Sync</span>
                <span>Click line to sync graph</span>
              </div>
              <div className="space-y-1">
                {suspiciousLines.slice(0, 5).map((item) => (
                  <button
                    key={item.line}
                    type="button"
                    onClick={() => setSelectedLine(item.line)}
                    className={`flex w-full items-center justify-between rounded px-2 py-1 text-left font-mono text-[11px] transition ${
                      selectedLine === item.line
                        ? 'bg-[#38BDF8]/15 border border-[#38BDF8]/40'
                        : 'hover:bg-[#172235]'
                    }`}
                  >
                    <span className="truncate text-[#E7EDF6]">
                      <span className="text-[#F43F5E]">L{item.line}</span> {item.snippet}
                    </span>
                    <span className="ml-2 shrink-0 text-[#91A1B8]">{item.score.toFixed(3)}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {selectedLine != null && (
            <div className="border-t border-[#233248]/70 pt-2 space-y-1.5">
              <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[#91A1B8]">
                <span className="flex items-center gap-1">
                  <Pin className="h-3 w-3 text-[#38BDF8]" />
                  Pinned Remediation Notes · L{selectedLine}
                </span>
                <span className="font-mono">
                  {(pinnedNotes[selectedLine] || []).length}/5
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={noteDraft}
                  onChange={(e) => setNoteDraft(e.target.value)}
                  placeholder="Pin remediation note for this line (max 5)..."
                  disabled={(pinnedNotes[selectedLine] || []).length >= 5}
                  className="flex-1 rounded border border-[#233248] bg-[#090D14] px-2 py-1 font-mono text-[11px] text-[#E7EDF6] focus:border-[#38BDF8] focus:outline-none"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!noteDraft.trim() || (pinnedNotes[selectedLine] || []).length >= 5}
                  onClick={() => {
                    addPinnedNote(selectedLine, noteDraft);
                    setNoteDraft('');
                    onToast(`Pinned note on L${selectedLine}`);
                  }}
                >
                  Pin
                </Button>
              </div>
              {(pinnedNotes[selectedLine] || []).map((n, idx) => (
                <div
                  key={idx}
                  className="flex items-center justify-between rounded bg-[#0D1420] px-2 py-1 font-mono text-[11px] text-[#10B981]"
                >
                  <span className="truncate">{n}</span>
                  <button
                    type="button"
                    aria-label={`Remove note ${idx + 1}`}
                    onClick={() => removePinnedNote(selectedLine, idx)}
                    className="ml-2 text-[#91A1B8] hover:text-[#F43F5E]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
      <CheckpointTimeline onToast={onToast} />
    </div>
  );
}
