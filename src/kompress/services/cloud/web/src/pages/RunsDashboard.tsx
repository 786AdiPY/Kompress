// RunsDashboard — the review queue (route '/dashboard').
//
// Live-updating table of self-serve compression runs, filterable by status
// and searchable by model, framework, hardware, or run id. Every row deep-links
// to /runs/{run_id}.
import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronRight,
  Clock,
  Copy,
  Layers,
  Plus,
  Search,
  Sparkles,
  TrendingDown,
  X,
} from 'lucide-react';

import { listRuns } from '../api/client';
import type { RunStatus, RunSummary } from '../api/types';
import StatusChip from '../components/StatusChip';
import Loading from '../components/Loading';
import ErrorState from '../components/ErrorState';
import { useToast } from '../components/Toast';
import './RunsDashboard.css';

// Filter tabs. `undefined` value => the "All" tab.
const TABS: { label: string; value?: RunStatus }[] = [
  { label: 'All' },
  { label: 'Approved', value: 'approved' },
  { label: 'Pending Approval', value: 'pending_approval' },
  { label: 'In Progress', value: 'pending_gate' },
  { label: 'Failed', value: 'failed' },
];

export default function RunsDashboard() {
  const [status, setStatus] = useState<RunStatus | undefined>(undefined);
  const [search, setSearch] = useState('');
  const navigate = useNavigate();

  const { data, isLoading, isError, error } = useQuery({
    queryKey: ['runs'],
    queryFn: () => listRuns(undefined),
    refetchInterval: 4000, // live-update the review queue
  });

  const allRuns = data ?? [];

  const counts = useMemo(() => {
    const map: Record<string, number> = { all: allRuns.length };
    for (const r of allRuns) {
      map[r.status] = (map[r.status] ?? 0) + 1;
    }
    return map;
  }, [allRuns]);

  const avgSizeSavings = useMemo(() => {
    const vals = allRuns
      .map((r) => r.size_delta_pct)
      .filter((v): v is number => v != null && !Number.isNaN(v) && v < 0);
    if (vals.length === 0) return null;
    const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
    return Math.round(avg * 10) / 10;
  }, [allRuns]);

  const filteredRuns = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allRuns.filter((r) => {
      if (status && r.status !== status) return false;
      if (!q) return true;
      return (
        (r.model ?? '').toLowerCase().includes(q) ||
        (r.framework ?? '').toLowerCase().includes(q) ||
        (r.target_hardware ?? '').toLowerCase().includes(q) ||
        (r.best_variant ?? '').toLowerCase().includes(q) ||
        r.run_id.toLowerCase().includes(q)
      );
    });
  }, [allRuns, status, search]);

  return (
    <div>
      <header className="dashboard-header">
        <div className="dashboard-header__title">
          <h1>Compression Runs</h1>
          <span className="muted">
            Live review queue for self-serve compression, benchmarking, and gate approvals.
          </span>
        </div>
        <Link to="/submit" className="btn btn--primary" data-tour="submit-job">
          <Plus size={15} aria-hidden="true" />
          <span>Submit new job</span>
        </Link>
      </header>

      {/* ── KPI summary strip ─────────────────────────────────────────────── */}
      <section className="kpi-grid" aria-label="Queue summary">
        <div className="kpi-card">
          <div className="kpi-card__head">
            <span>Total Runs</span>
            <span className="kpi-card__icon" aria-hidden="true">
              <Layers size={15} />
            </span>
          </div>
          <div className="kpi-card__value">{allRuns.length}</div>
          <div className="kpi-card__sub">
            {counts.pending_gate ?? 0} currently running
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-card__head">
            <span>In Progress</span>
            <span className="kpi-card__icon kpi-card__icon--warn" aria-hidden="true">
              <Clock size={15} />
            </span>
          </div>
          <div className="kpi-card__value">{counts.pending_gate ?? 0}</div>
          <div className="kpi-card__sub">Compressing &amp; benchmarking</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-card__head">
            <span>Completed</span>
            <span className="kpi-card__icon kpi-card__icon--good" aria-hidden="true">
              <CheckCircle2 size={15} />
            </span>
          </div>
          <div className="kpi-card__value">
            {(counts.pending_approval ?? 0) + (counts.approved ?? 0)}
          </div>
          <div className="kpi-card__sub">Ready to inspect &amp; export</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-card__head">
            <span>Avg Size Delta</span>
            <span className="kpi-card__icon kpi-card__icon--primary" aria-hidden="true">
              <TrendingDown size={15} />
            </span>
          </div>
          <div
            className="kpi-card__value"
            style={{ color: avgSizeSavings != null ? 'var(--color-good)' : undefined }}
          >
            {avgSizeSavings != null ? `${avgSizeSavings}%` : '—'}
          </div>
          <div className="kpi-card__sub">Across compressed runs</div>
        </div>
      </section>

      {/* ── telemetry charts strip (observability style) ──────────────────── */}
      <TelemetryStrip runs={allRuns} counts={counts} />

      {/* ── filter tabs + search ──────────────────────────────────────────── */}
      <div className="dashboard-toolbar">
        <nav className="tabs" aria-label="Filter runs by status" data-tour="status-tabs">
          {TABS.map((tab) => {
            const active = tab.value === status;
            const count = tab.value ? (counts[tab.value] ?? 0) : counts.all;
            return (
              <button
                key={tab.label}
                type="button"
                className={active ? 'tab tab--active' : 'tab'}
                aria-pressed={active}
                onClick={() => setStatus(tab.value)}
              >
                <span>{tab.label}</span>
                <span className="tab__count">{count}</span>
              </button>
            );
          })}
        </nav>

        <div className="dashboard-toolbar__right">
          <div className="search-box">
            <Search className="search-box__icon" aria-hidden="true" />
            <input
              type="search"
              className="search-box__input"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search model, framework, ID…"
              aria-label="Search compression runs"
            />
            {search && (
              <button
                type="button"
                className="search-box__clear"
                onClick={() => setSearch('')}
                aria-label="Clear search"
              >
                <X size={12} aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </div>

      <div className="card" data-tour="runs-table" style={{ padding: 0, overflow: 'hidden' }}>
        {isLoading ? (
          <Loading label="Loading runs…" />
        ) : isError ? (
          <div style={{ padding: 'var(--space-5)' }}>
            <ErrorState error={error} title="Could not load runs" />
          </div>
        ) : filteredRuns.length === 0 ? (
          <EmptyState
            hasFilter={Boolean(status || search.trim())}
            onReset={() => {
              setStatus(undefined);
              setSearch('');
            }}
          />
        ) : (
          <RunsTable runs={filteredRuns} onOpen={(id) => navigate(`/runs/${id}`)} />
        )}
      </div>
    </div>
  );
}

// ── telemetry strip ──────────────────────────────────────────────────────────
function TelemetryStrip({
  runs,
  counts,
}: {
  runs: RunSummary[];
  counts: Record<string, number>;
}) {
  const recent = runs.slice(0, 6);
  const approved = counts.approved ?? 0;
  const pending = counts.pending_approval ?? 0;
  const running = counts.pending_gate ?? 0;
  const failed = counts.failed ?? 0;
  const total = Math.max(runs.length, 1);

  return (
    <section className="telemetry-grid" aria-label="Compression telemetry">
      <div className="telemetry-card">
        <div className="telemetry-card__head">
          <span>Size Reduction</span>
          <span className="telemetry-card__sub">Artifact Δ (%)</span>
        </div>
        {recent.length === 0 ? (
          <div className="telemetry-empty">No runs recorded yet</div>
        ) : (
          <div className="telemetry-bars">
            {recent.map((r) => {
              const pct = Math.min(100, Math.abs(r.size_delta_pct ?? 0));
              return (
                <div key={r.run_id} className="telemetry-bar-row">
                  <span className="telemetry-bar-lbl">{r.model ?? r.run_id.slice(0, 6)}</span>
                  <div className="telemetry-bar-track">
                    <div className="telemetry-bar-fill" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="telemetry-bar-val">
                    {r.size_delta_pct != null ? `${r.size_delta_pct}%` : '—'}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="telemetry-card">
        <div className="telemetry-card__head">
          <span>Latency Delta</span>
          <span className="telemetry-card__sub">Inference Δ (ms)</span>
        </div>
        {recent.length === 0 ? (
          <div className="telemetry-empty">No latency samples yet</div>
        ) : (
          <div className="telemetry-bars">
            {recent.map((r) => {
              const ms = r.latency_ms_delta;
              const isFaster = ms != null && ms < 0;
              const width = ms != null ? Math.min(100, Math.max(10, Math.abs(ms))) : 0;
              return (
                <div key={r.run_id} className="telemetry-bar-row">
                  <span className="telemetry-bar-lbl">{r.model ?? r.run_id.slice(0, 6)}</span>
                  <div className="telemetry-bar-track">
                    <div
                      className={`telemetry-bar-fill ${isFaster ? 'is-good' : 'is-warn'}`}
                      style={{ width: `${width}%` }}
                    />
                  </div>
                  <span className="telemetry-bar-val">
                    {ms != null ? `${ms > 0 ? '+' : ''}${ms.toFixed(1)}ms` : '—'}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="telemetry-card">
        <div className="telemetry-card__head">
          <span>Gate &amp; Approval</span>
          <span className="telemetry-card__sub">{runs.length} total runs</span>
        </div>
        <div className="telemetry-status-stack">
          <div className="telemetry-stack-bar" aria-hidden="true">
            <span className="stack-good" style={{ width: `${(approved / total) * 100}%` }} />
            <span className="stack-info" style={{ width: `${(pending / total) * 100}%` }} />
            <span className="stack-warn" style={{ width: `${(running / total) * 100}%` }} />
            <span className="stack-bad" style={{ width: `${(failed / total) * 100}%` }} />
          </div>
          <div className="telemetry-legend">
            <span><i className="dot-good" /> Approved ({approved})</span>
            <span><i className="dot-info" /> Pending ({pending})</span>
            <span><i className="dot-warn" /> Running ({running})</span>
            <span><i className="dot-bad" /> Failed ({failed})</span>
          </div>
        </div>
      </div>
    </section>
  );
}

// ── table ────────────────────────────────────────────────────────────────────
function RunsTable({
  runs,
  onOpen,
}: {
  runs: RunSummary[];
  onOpen: (runId: string) => void;
}) {
  const { notify } = useToast();

  function copyId(e: React.MouseEvent, runId: string) {
    e.stopPropagation();
    navigator.clipboard?.writeText(runId).then(() => {
      notify({
        title: 'Run ID copied',
        description: runId,
        tone: 'info',
      });
    });
  }

  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Framework</th>
            <th>Hardware</th>
            <th>Best Variant</th>
            <th>Size Δ</th>
            <th>Latency Δ</th>
            <th>Status</th>
            <th aria-label="Open" />
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr
              key={run.run_id}
              className="run-row"
              onClick={() => onOpen(run.run_id)}
            >
              <td>
                <div className="run-row__model">
                  <Link
                    to={`/runs/${run.run_id}`}
                    className="run-row__name"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {run.model ?? 'Untitled model'}
                  </Link>
                  <div className="run-row__id-row">
                    <span className="run-row__id mono" title={run.run_id}>
                      {shortId(run.run_id)}
                    </span>
                    <button
                      type="button"
                      className="run-row__copy"
                      onClick={(e) => copyId(e, run.run_id)}
                      title="Copy full run ID"
                      aria-label={`Copy run ID ${run.run_id}`}
                    >
                      <Copy size={12} aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </td>
              <td>
                {run.framework ? (
                  <span className="badge badge--accent">{run.framework}</span>
                ) : (
                  <span className="muted">—</span>
                )}
              </td>
              <td>
                {run.target_hardware ? (
                  <span className="badge">{run.target_hardware}</span>
                ) : (
                  <span className="muted">—</span>
                )}
              </td>
              <td>
                {run.best_variant ? (
                  <span className="badge badge--violet">{run.best_variant}</span>
                ) : (
                  <span className="muted">—</span>
                )}
              </td>
              <td>
                <DeltaCell value={run.size_delta_pct} unit="%" />
              </td>
              <td>
                <DeltaCell value={run.latency_ms_delta} unit="ms" />
              </td>
              <td>
                <StatusChip status={run.status} />
              </td>
              <td style={{ textAlign: 'right', color: 'var(--color-faint)' }}>
                <ChevronRight size={16} aria-hidden="true" />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ── empty state ───────────────────────────────────────────────────────────────
function EmptyState({
  hasFilter,
  onReset,
}: {
  hasFilter: boolean;
  onReset: () => void;
}) {
  return (
    <div className="empty-state">
      <div className="empty-state__icon" aria-hidden="true">
        <Sparkles size={20} />
      </div>
      <div className="empty-state__title">
        {hasFilter ? 'No matching runs' : 'No compression runs yet'}
      </div>
      <p style={{ maxWidth: 380 }}>
        {hasFilter
          ? 'Try clearing your search query or switching to another status tab.'
          : 'Submit a trained model and test dataset to benchmark compression variants and review the Plan.'}
      </p>
      <div style={{ marginTop: 'var(--space-2)' }}>
        {hasFilter ? (
          <button type="button" className="btn" onClick={onReset}>
            Reset filters
          </button>
        ) : (
          <Link to="/submit" className="btn btn--primary">
            <Plus size={15} aria-hidden="true" />
            <span>Submit your first job</span>
          </Link>
        )}
      </div>
    </div>
  );
}

// ── delta cell ────────────────────────────────────────────────────────────────
// Sign convention: for size % and latency ms, negative = good (smaller/faster).
function DeltaCell({ value, unit }: { value: number | null; unit: string }) {
  if (value == null || Number.isNaN(value)) {
    return <span className="delta-cell stat__value--neutral">—</span>;
  }
  const tone: 'good' | 'bad' | 'neutral' =
    value === 0 ? 'neutral' : value < 0 ? 'good' : 'bad';
  const rounded =
    Math.abs(value) >= 100 ? Math.round(value) : Math.round(value * 100) / 100;
  const sign = rounded > 0 ? '+' : '';
  return (
    <span className={`delta-cell stat__value--${tone}`}>
      {tone === 'good' && <ArrowDownRight size={14} aria-hidden="true" />}
      {tone === 'bad' && <ArrowUpRight size={14} aria-hidden="true" />}
      <span>
        {sign}
        {rounded}
        {unit}
      </span>
    </span>
  );
}

function shortId(runId: string): string {
  return runId.length > 12 ? `${runId.slice(0, 12)}…` : runId;
}
