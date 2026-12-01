import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  HelpCircle,
  Info,
  Loader2,
  RefreshCw,
  ShieldAlert,
  WifiOff,
  X,
} from 'lucide-react';
import { clsx } from 'clsx';
import { mapPersistedVerdictOutcome } from '../../utils/verdict';

export function Card({
  children,
  className = '',
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={clsx(
        'rounded-xl border border-[#233248] bg-[#111B2A] text-[#E7EDF6] shadow-[0_2px_10px_rgba(0,0,0,0.22)]',
        className
      )}
    >
      {children}
    </div>
  );
}

export function Button({
  children,
  variant = 'primary',
  size = 'md',
  className = '',
  disabled,
  loading,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';
  size?: 'sm' | 'md';
  loading?: boolean;
}) {
  const base =
    'inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition-colors duration-150 focus:outline-none focus:ring-2 focus:ring-[#38BDF8]/60 disabled:cursor-not-allowed disabled:opacity-50';
  const sizes = size === 'sm' ? 'px-2.5 py-1.5 text-xs' : 'px-3.5 py-2 text-xs sm:text-sm';
  const variants = {
    primary: 'bg-[#38BDF8] text-[#090D14] hover:bg-[#57CAFA]',
    secondary: 'border border-[#233248] bg-[#172235] text-[#E7EDF6] hover:bg-[#1E2C45]',
    danger: 'bg-[#F43F5E]/15 border border-[#F43F5E]/40 text-[#F43F5E] hover:bg-[#F43F5E]/25',
    ghost: 'text-[#91A1B8] hover:bg-[#172235] hover:text-[#E7EDF6]',
  };
  return (
    <button
      disabled={disabled || loading}
      className={clsx(base, sizes, variants[variant], className)}
      {...rest}
    >
      {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
      {children}
    </button>
  );
}

export function StatusBadge({
  tone,
  label,
}: {
  tone: 'safe' | 'vuln' | 'warn' | 'info' | 'muted';
  label: string;
}) {
  const styles = {
    safe: 'border-[#10B981]/35 bg-[#10B981]/12 text-[#10B981]',
    vuln: 'border-[#F43F5E]/35 bg-[#F43F5E]/12 text-[#F43F5E]',
    warn: 'border-[#F59E0B]/35 bg-[#F59E0B]/12 text-[#F59E0B]',
    info: 'border-[#38BDF8]/35 bg-[#38BDF8]/12 text-[#38BDF8]',
    muted: 'border-[#233248] bg-[#172235] text-[#91A1B8]',
  };
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium leading-tight',
        styles[tone]
      )}
    >
      {label}
    </span>
  );
}

export function OutcomeBadge({
  outcome,
  tone,
}: {
  outcome: string;
  tone?: 'vuln' | 'safe' | 'warn';
}) {
  if (tone) {
    return <StatusBadge tone={tone} label={outcome} />;
  }
  const mapped = mapPersistedVerdictOutcome(outcome);
  return <StatusBadge tone={mapped.tone} label={mapped.label} />;
}

export function VerdictBadge({ verdict }: { verdict: string }) {
  return <OutcomeBadge outcome={verdict} />;
}

export function Tooltip({
  content,
  children,
}: {
  content: string;
  children?: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <span
      className="relative inline-flex items-center"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={content}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="inline-flex items-center text-[#91A1B8] hover:text-[#38BDF8] focus:outline-none focus:ring-1 focus:ring-[#38BDF8] rounded"
      >
        {children || <HelpCircle className="h-3.5 w-3.5" />}
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-50 mb-1.5 w-56 -translate-x-1/2 rounded-lg border border-[#233248] bg-[#0D1420] px-2.5 py-1.5 text-[11px] leading-snug text-[#E7EDF6] shadow-lg pointer-events-none"
        >
          {content}
        </span>
      )}
    </span>
  );
}

export function MetricTile({
  label,
  value,
  sub,
  tone = 'default',
  tooltip,
}: {
  label: string;
  value: string | number;
  sub?: string;
  tone?: 'default' | 'info' | 'safe' | 'vuln' | 'warn';
  tooltip?: string;
}) {
  const valColors = {
    default: 'text-[#E7EDF6]',
    info: 'text-[#38BDF8]',
    safe: 'text-[#10B981]',
    vuln: 'text-[#F43F5E]',
    warn: 'text-[#F59E0B]',
  };
  return (
    <Card className="px-4 py-3">
      <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[#91A1B8]">
        <span>{label}</span>
        {tooltip && <Tooltip content={tooltip} />}
      </div>
      <div className={clsx('mt-1 font-mono text-xl font-bold tracking-tight', valColors[tone])}>
        {value}
      </div>
      {sub && <div className="mt-0.5 truncate text-[11px] text-[#91A1B8]">{sub}</div>}
    </Card>
  );
}

export function AccordionSection({
  title,
  badge,
  defaultOpen = false,
  children,
}: {
  title: string;
  badge?: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="rounded-lg border border-[#233248] bg-[#0D1420]/80">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-[#E7EDF6] hover:bg-[#172235]/60 focus:outline-none focus:ring-1 focus:ring-[#38BDF8]"
      >
        <span className="flex items-center gap-2">
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 text-[#38BDF8]" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-[#91A1B8]" />
          )}
          {title}
        </span>
        {badge && <span className="font-mono text-[10px] text-[#91A1B8]">{badge}</span>}
      </button>
      {open && <div className="border-t border-[#233248]/70 p-3">{children}</div>}
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = 'Confirm',
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onCancel]);

  if (!open) return null;
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-dialog-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4"
      onClick={onCancel}
    >
      <Card
        className="w-full max-w-md border-[#233248] bg-[#111B2A] p-5 shadow-2xl"
      >
        <div onClick={(e) => e.stopPropagation()}>
          <div className="flex items-center justify-between">
            <h3 id="confirm-dialog-title" className="text-sm font-semibold text-[#E7EDF6]">
              {title}
            </h3>
            <button
              type="button"
              onClick={onCancel}
              aria-label="Close dialog"
              className="rounded p-1 text-[#91A1B8] hover:bg-[#172235]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <p className="mt-2 text-xs text-[#91A1B8]">{message}</p>
          <div className="mt-4 flex justify-end gap-2">
            <Button size="sm" variant="secondary" onClick={onCancel}>
              Cancel
            </Button>
            <Button size="sm" variant="danger" onClick={onConfirm}>
              {confirmLabel}
            </Button>
          </div>
        </div>
      </Card>
    </div>
  );
}

export function Breadcrumbs({ items }: { items: { label: string; to?: string }[] }) {
  return (
    <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-[11px] text-[#91A1B8]">
      {items.map((item, idx) => (
        <React.Fragment key={item.label}>
          {idx > 0 && <span className="text-[#233248]">/</span>}
          {item.to ? (
            <Link to={item.to} className="hover:text-[#38BDF8] transition-colors">
              {item.label}
            </Link>
          ) : (
            <span className="font-medium text-[#E7EDF6]">{item.label}</span>
          )}
        </React.Fragment>
      ))}
    </nav>
  );
}

export function MandatoryWarningBanner({ text }: { text?: string }) {
  return (
    <div
      role="note"
      className="flex items-center justify-between gap-2 border-b border-[#F59E0B]/25 bg-[#F59E0B]/8 px-4 py-1 text-[11px] text-[#F59E0B]"
    >
      <div className="flex items-center gap-1.5 truncate">
        <AlertTriangle className="h-3 w-3 shrink-0" />
        <span className="truncate">
          {text ||
            'Research prototype. Triage aid, not a replacement for security review. Expect false positives.'}
        </span>
      </div>
      <span className="hidden shrink-0 font-mono text-[10px] text-[#91A1B8] sm:inline">
        CPU-FIRST · NON-LLM
      </span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#233248] bg-[#0D1420]/60 p-7 text-center">
      <Info className="mb-2 h-5 w-5 text-[#91A1B8]" />
      <h3 className="text-sm font-semibold text-[#E7EDF6]">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[#91A1B8]">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  code,
  onRetry,
}: {
  message: string;
  code?: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-3 rounded-lg border border-[#F43F5E]/40 bg-[#F43F5E]/10 p-3 text-xs text-[#E7EDF6]"
    >
      <div className="flex items-start gap-2">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#F43F5E]" />
        <div>
          {code && <div className="font-mono text-[11px] font-semibold text-[#F43F5E]">{code}</div>}
          <div className="text-[#E7EDF6]">{message}</div>
        </div>
      </div>
      {onRetry && (
        <Button size="sm" variant="secondary" onClick={onRetry}>
          <RefreshCw className="h-3 w-3" />
          Retry
        </Button>
      )}
    </div>
  );
}

export function LoadingSkeleton({ lines = 4 }: { lines?: number }) {
  return (
    <div className="space-y-2.5 animate-pulse">
      {Array.from({ length: lines }).map((_, idx) => (
        <div
          key={idx}
          className="h-4 rounded bg-[#172235]"
          style={{ width: `${Math.max(45, 95 - idx * 12)}%` }}
        />
      ))}
    </div>
  );
}

export function BackendOfflineScreen({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center p-8 text-center">
      <div className="mb-4 rounded-full border border-[#F43F5E]/40 bg-[#F43F5E]/10 p-4">
        <WifiOff className="h-8 w-8 text-[#F43F5E]" />
      </div>
      <h2 className="text-lg font-semibold text-[#E7EDF6]">CausalGate Backend Offline</h2>
      <p className="mt-2 max-w-md text-sm text-[#91A1B8]">
        Cannot reach the FastAPI inference server. CausalGate never computes fake predictions in
        JavaScript — start the backend server and retry.
      </p>
      <pre className="mt-4 rounded-lg border border-[#233248] bg-[#0D1420] px-4 py-2 font-mono text-xs text-[#38BDF8]">
        uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
      </pre>
      <Button className="mt-5" onClick={onRetry}>
        <RefreshCw className="h-4 w-4" />
        Reconnect
      </Button>
    </div>
  );
}

export function CheckRow({ ok, label, detail }: { ok: boolean; label: string; detail?: string }) {
  return (
    <div className="flex items-center justify-between border-b border-[#233248]/60 py-2 last:border-b-0">
      <div className="flex items-center gap-2">
        {ok ? (
          <CheckCircle2 className="h-4 w-4 shrink-0 text-[#10B981]" />
        ) : (
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#F43F5E]" />
        )}
        <span className="text-xs font-medium text-[#E7EDF6]">{label}</span>
      </div>
      <span className="font-mono text-xs text-[#91A1B8] truncate max-w-[55%]">{detail}</span>
    </div>
  );
}
