import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import { Link, NavLink } from 'react-router-dom';
import {
  Activity,
  HelpCircle,
  Moon,
  Rocket,
  Sun,
  UploadCloud,
} from 'lucide-react';
import KompressMark from './KompressMark';
import ProductTour, { startProductTour } from './ProductTour';

const THEME_KEY = 'kompress_theme';

type Theme = 'light' | 'dark';

function getInitialTheme(): Theme {
  if (typeof window === 'undefined') return 'light';
  const saved = localStorage.getItem(THEME_KEY);
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light';
}

const navClass = ({ isActive }: { isActive: boolean }) =>
  isActive ? 'nav-link nav-link--active' : 'nav-link';

/** App chrome: product header + primary nav + theme switcher, with page content
 * rendered as children. Shared by every product page. Clicking the brand
 * returns to the marketing home. Also mounts the first-visit product tour. */
export default function Layout({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(getInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  const toggleTheme = () =>
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));

  return (
    <div className="app-shell">
      <header className="app-header">
        <Link
          to="/"
          className="app-header__brand"
          data-tour="brand"
          aria-label="Kompress home"
        >
          <span className="brand-mark" aria-hidden="true">
            <KompressMark size={20} />
          </span>
          <span>
            <span className="brand-name">Kompress</span>
            <span className="brand-sub">Compression Console</span>
          </span>
        </Link>

        <nav className="app-nav" aria-label="Primary">
          <NavLink
            to="/dashboard"
            className={navClass}
            data-tour="nav-dashboard"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <Activity size={14} aria-hidden="true" />
            <span>Dashboard</span>
          </NavLink>
          <NavLink
            to="/submit"
            className={navClass}
            data-tour="nav-submit"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <UploadCloud size={14} aria-hidden="true" />
            <span>Submit</span>
          </NavLink>
          <NavLink
            to="/deployments"
            className={navClass}
            data-tour="nav-deployments"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <Rocket size={14} aria-hidden="true" />
            <span>Deployments</span>
          </NavLink>
        </nav>

        <div className="app-header__actions">
          <button
            type="button"
            className="icon-btn"
            onClick={toggleTheme}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
          >
            {theme === 'dark' ? (
              <Sun aria-hidden="true" />
            ) : (
              <Moon aria-hidden="true" />
            )}
          </button>
          <button
            type="button"
            className="icon-btn"
            data-tour="take-tour"
            title="Take a tour"
            aria-label="Take a tour"
            onClick={() => startProductTour()}
          >
            <HelpCircle aria-hidden="true" />
            <span>Take a tour</span>
          </button>
        </div>
      </header>

      <main className="app-main">{children}</main>
      <ProductTour />
    </div>
  );
}
