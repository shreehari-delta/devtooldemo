import React, { useEffect, useState } from 'react';
import { NavLink, useLocation, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  Boxes,
  Cpu,
  FlaskConical,
  History,
  LayoutDashboard,
  Menu,
  ShieldCheck,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import { clsx } from 'clsx';
import { api, getLastApiLatencyMs } from '../../services/apiClient';
import { Breadcrumbs, MandatoryWarningBanner, StatusBadge } from '../shared/UI';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, shortcut: 'Alt+1' },
  { to: '/workbench', label: 'Workbench', icon: Terminal, shortcut: 'Alt+2' },
  { to: '/engineer', label: 'Adaptive Engineer', icon: Wrench, shortcut: 'Alt+3' },
  { to: '/build-studio', label: 'Build Studio', icon: Boxes, shortcut: 'Alt+8' },
  { to: '/experiments', label: 'Experiments Lab', icon: FlaskConical, shortcut: 'Alt+4' },
  { to: '/models', label: 'Model Lab', icon: Cpu, shortcut: 'Alt+5' },
  { to: '/history', label: 'Audit History', icon: History, shortcut: 'Alt+6' },
  { to: '/health', label: 'System Health', icon: Activity, shortcut: 'Alt+7' },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const navigate = useNavigate();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: api.getHealth,
    refetchInterval: 15000,
    retry: 1,
  });

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.altKey || e.ctrlKey || e.metaKey) return;
      const num = Number(e.key);
      if (num >= 1 && num <= NAV_ITEMS.length) {
        e.preventDefault();
        navigate(NAV_ITEMS[num - 1].to);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [navigate]);

  const isOnline = healthQuery.isSuccess;
  const health = healthQuery.data;
  const latencyMs = getLastApiLatencyMs();
  const currentNav = NAV_ITEMS.find((n) => n.to === location.pathname) || NAV_ITEMS[0];

  return (
    <div className="flex min-h-screen flex-col bg-[#090D14] text-[#E7EDF6]">
      <MandatoryWarningBanner text={health?.mandatory_warning} />

      <header className="border-b border-[#233248] bg-[#0D1420] px-4 py-2">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-5">
            <NavLink to="/" className="flex items-center gap-2.5 focus:outline-none">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#38BDF8]/40 bg-[#38BDF8]/12 text-[#38BDF8]">
                <ShieldCheck className="h-4 w-4" />
              </div>
              <div>
                <div className="text-sm font-semibold tracking-tight text-[#E7EDF6]">
                  CausalGate
                </div>
                <div className="font-mono text-[10px] text-[#91A1B8]">
                  Security-Semantic Graph Auditor
                </div>
              </div>
            </NavLink>

            <nav
              aria-label="Primary Navigation"
              className="hidden lg:flex items-center gap-1"
            >
              {NAV_ITEMS.map(({ to, label, icon: Icon, shortcut }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === '/'}
                  title={`${label} (${shortcut})`}
                  className={({ isActive }) =>
                    clsx(
                      'relative flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-[#38BDF8]/60',
                      isActive
                        ? 'bg-[#172235] text-[#38BDF8] border border-[#233248] shadow-inner'
                        : 'text-[#91A1B8] hover:bg-[#111B2A] hover:text-[#E7EDF6] border border-transparent'
                    )
                  }
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2">
            {isOnline ? (
              <>
                <StatusBadge
                  tone={health?.models_ready ? 'safe' : 'warn'}
                  label={
                    health?.models_ready ? `MODEL: ${health.active_model}` : 'MODELS: NOT LOADED'
                  }
                />
                {latencyMs !== null && (
                  <span className="hidden sm:inline font-mono text-[10px] text-[#91A1B8]">
                    {latencyMs}ms
                  </span>
                )}
                <StatusBadge tone="info" label={`v${health?.version}`} />
              </>
            ) : (
              <StatusBadge tone="vuln" label="BACKEND OFFLINE" />
            )}

            <button
              type="button"
              aria-label="Toggle navigation menu"
              onClick={() => setMobileMenuOpen((v) => !v)}
              className="rounded-lg border border-[#233248] bg-[#172235] p-1.5 text-[#E7EDF6] lg:hidden"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {mobileMenuOpen && (
          <nav
            aria-label="Mobile Navigation"
            className="mt-2 grid grid-cols-2 gap-1.5 border-t border-[#233248] pt-2 lg:hidden sm:grid-cols-3"
          >
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                onClick={() => setMobileMenuOpen(false)}
                className={({ isActive }) =>
                  clsx(
                    'flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-medium',
                    isActive
                      ? 'bg-[#172235] text-[#38BDF8] border border-[#233248]'
                      : 'text-[#91A1B8] hover:bg-[#111B2A]'
                  )
                }
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        )}
      </header>

      {location.pathname !== '/workbench' && (
        <div className="border-b border-[#233248]/60 bg-[#090D14] px-5 py-1.5">
          <Breadcrumbs
            items={
              currentNav.to === '/'
                ? [{ label: 'CausalGate' }, { label: 'Overview' }]
                : [{ label: 'CausalGate', to: '/' }, { label: currentNav.label }]
            }
          />
        </div>
      )}

      <main className="flex-1">{children}</main>
    </div>
  );
}
