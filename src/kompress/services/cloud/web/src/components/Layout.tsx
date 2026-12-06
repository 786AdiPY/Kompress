import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  ExternalLink,
  HelpCircle,
  Layers,
  Moon,
  Plus,
  Rocket,
  Sun,
  Terminal,
} from 'lucide-react';
import { listRuns } from '../api/client';
import KompressMark from './KompressMark';
import ProductTour, { startProductTour } from './ProductTour';

const THEME_KEY = 'kompress_theme';
type Theme = 'light' | 'dark';

function getSystemTheme(): Theme {
  if (typeof window === 'undefined') return 'dark';
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light';
}

function getInitialTheme(): Theme {
  if (typeof window === 'undefined') return 'dark';
  const saved = localStorage.getItem(THEME_KEY);
  if (saved === 'light' || saved === 'dark') return saved;
  return getSystemTheme();
}

const sideNavClass = ({ isActive }: { isActive: boolean }) =>
  isActive ? 'side-link side-link--active' : 'side-link';

const ROUTE_TITLES: Record<string, string> = {
  '/dashboard': 'Compression Runs',
  '/submit': 'Submit Job',
  '/deployments': 'Deployments',
};

/** Enterprise console shell: fixed left rail + breadcrumb topbar + full-width workspace. */
export default function Layout({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  const [theme, setTheme] = useState<Theme>(getInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)');
    if (!mq) return;
    const onChange = (e: MediaQueryListEvent) => {
      if (!localStorage.getItem(THEME_KEY)) {
        setTheme(e.matches ? 'dark' : 'light');
      }
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const toggleTheme = () =>
    setTheme((prev) => {
      const next = prev === 'dark' ? 'light' : 'dark';
      localStorage.setItem(THEME_KEY, next);
      return next;
    });

  const { data: runs } = useQuery({
    queryKey: ['runs'],
    queryFn: () => listRuns(undefined),
    refetchInterval: 4000,
  });

  const routeLabel = pathname.startsWith('/runs/')
    ? `Run ${pathname.split('/')[2]?.slice(0, 10) ?? ''}`
    : (ROUTE_TITLES[pathname] ?? 'Console');

  return (
    <div className="app-shell">
      <aside className="app-sidebar" aria-label="Console navigation">
        <div className="sidebar-brand">
          <Link
            to="/"
            className="app-header__brand"
            data-tour="brand"
            aria-label="Kompress home"
          >
            <span className="brand-mark" aria-hidden="true">
              <KompressMark size={18} />
            </span>
            <div>
              <span className="brand-name">Kompress</span>
              <span className="brand-sub">Model Optimization</span>
            </div>
          </Link>
        </div>

        <nav className="sidebar-nav" aria-label="Primary">
          <div className="sidebar-group-label">WORKSPACE</div>
          <NavLink to="/dashboard" className={sideNavClass} data-tour="nav-dashboard">
            <Activity size={15} aria-hidden="true" />
            <span>Compression Runs</span>
            {runs && runs.length > 0 && (
              <span className="sidebar-badge">{runs.length}</span>
            )}
          </NavLink>
          <NavLink to="/submit" className={sideNavClass} data-tour="nav-submit">
            <Plus size={15} aria-hidden="true" />
            <span>Submit Job</span>
          </NavLink>
          <NavLink
            to="/deployments"
            className={sideNavClass}
            data-tour="nav-deployments"
          >
            <Rocket size={15} aria-hidden="true" />
            <span>Deployments</span>
          </NavLink>

          <div className="sidebar-group-label">PLATFORM</div>
          <Link to="/#pipeline" className="side-link">
            <Layers size={15} aria-hidden="true" />
            <span>Pipeline Spec</span>
          </Link>
          <a
            href="/api/docs"
            target="_blank"
            rel="noreferrer"
            className="side-link"
          >
            <Terminal size={15} aria-hidden="true" />
            <span>REST API</span>
            <ExternalLink size={12} className="side-link__ext" aria-hidden="true" />
          </a>
        </nav>

        <div className="sidebar-footer">
          <button
            type="button"
            className="side-link side-link--btn"
            data-tour="take-tour"
            onClick={() => startProductTour()}
          >
            <HelpCircle size={15} aria-hidden="true" />
            <span>Take a tour</span>
          </button>
        </div>
      </aside>

      <div className="app-workspace">
        <header className="app-topbar">
          <div className="topbar-crumbs">
            <Link to="/" className="crumb-root">Projects</Link>
            <span className="crumb-sep">/</span>
            <span className="crumb-proj">kompress-console</span>
            <span className="crumb-sep">/</span>
            <span className="crumb-curr">{routeLabel}</span>
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="icon-btn"
              onClick={toggleTheme}
              title={`Switch to ${theme === 'dark' ? 'white' : 'dark'} theme`}
              aria-label={`Switch to ${theme === 'dark' ? 'white' : 'dark'} theme`}
            >
              {theme === 'dark' ? (
                <Sun aria-hidden="true" />
              ) : (
                <Moon aria-hidden="true" />
              )}
              <span>{theme === 'dark' ? 'Light' : 'Dark'}</span>
            </button>
          </div>
        </header>

        <main className="app-main">{children}</main>
      </div>
      <ProductTour />
    </div>
  );
}
