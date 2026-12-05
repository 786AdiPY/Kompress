// Deployments — the model catalog and rollback controls.
// Route '/deployments'. Lists registered models (GET /models); each row expands
// to its version history (GET /models/{name}/versions), where any non-Production
// version can be re-promoted to Production via rollback.
import { useMemo, useState } from 'react';
import {
  useMutation,
  useQuery,
  useQueryClient,
} from '@tanstack/react-query';
import {
  ChevronDown,
  ChevronRight,
  Copy,
  RefreshCw,
  Rocket,
  RotateCcw,
  Search,
  X,
} from 'lucide-react';
import { listModelVersions, listModels, rollbackRun } from '../api/client';
import type { ModelVersion, RegisteredModel } from '../api/types';
import ConfirmDialog from '../components/ConfirmDialog';
import Loading from '../components/Loading';
import ErrorState from '../components/ErrorState';
import StatusChip from '../components/StatusChip';
import { useToast } from '../components/Toast';

const MODEL_COLS = 5;

function shortId(id: string | null | undefined): string {
  if (!id) return '—';
  return id.length > 10 ? `${id.slice(0, 10)}…` : id;
}

function ModelRows({
  model,
  expanded,
  onToggle,
}: {
  model: RegisteredModel;
  expanded: boolean;
  onToggle: () => void;
}) {
  const { notify } = useToast();

  function copyRunId(id: string) {
    navigator.clipboard?.writeText(id).then(() => {
      notify({ title: 'Run ID copied', description: id, tone: 'info' });
    });
  }

  return (
    <>
      <tr>
        <td style={{ fontWeight: 600 }}>{model.name}</td>
        <td>
          {model.production_version ? (
            <span className="badge badge--accent">v{model.production_version}</span>
          ) : (
            <span className="muted">—</span>
          )}
        </td>
        <td>
          {model.production_run_id ? (
            <button
              type="button"
              className="copy-pill"
              onClick={() => copyRunId(model.production_run_id as string)}
              title={model.production_run_id}
            >
              <span>{shortId(model.production_run_id)}</span>
              <Copy aria-hidden="true" />
            </button>
          ) : (
            <span className="muted">—</span>
          )}
        </td>
        <td>
          {model.latest_version ? (
            <span className="badge">v{model.latest_version}</span>
          ) : (
            <span className="muted">—</span>
          )}
        </td>
        <td style={{ textAlign: 'right' }}>
          <button
            type="button"
            className="btn btn--sm"
            onClick={onToggle}
            aria-expanded={expanded}
          >
            {expanded ? (
              <ChevronDown size={14} aria-hidden="true" />
            ) : (
              <ChevronRight size={14} aria-hidden="true" />
            )}
            <span>{expanded ? 'Hide history' : 'History'}</span>
          </button>
        </td>
      </tr>
      {expanded && (
        <tr>
          <td
            colSpan={MODEL_COLS}
            style={{
              whiteSpace: 'normal',
              background: 'var(--color-surface-2)',
              padding: 'var(--space-4)',
            }}
          >
            <ModelVersions model={model} />
          </td>
        </tr>
      )}
    </>
  );
}

/** The version history for one model, with per-version rollback. */
function ModelVersions({ model }: { model: RegisteredModel }) {
  const queryClient = useQueryClient();
  const { notify } = useToast();
  const [pendingRollback, setPendingRollback] = useState<ModelVersion | null>(null);

  const {
    data: versions,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['modelVersions', model.name],
    queryFn: () => listModelVersions(model.name),
  });

  const rollback = useMutation({
    mutationFn: (runId: string) => rollbackRun(runId, runId),
    onSuccess: (res) => {
      setPendingRollback(null);
      queryClient.invalidateQueries({ queryKey: ['models'] });
      queryClient.invalidateQueries({ queryKey: ['modelVersions', model.name] });
      notify({
        title: 'Rollback complete',
        description: `${res.model} v${res.version} is now in Production.`,
        tone: 'good',
      });
    },
    onError: (err) => {
      setPendingRollback(null);
      notify({
        title: 'Rollback failed',
        description: (err as Error).message,
        tone: 'bad',
      });
    },
  });

  if (isLoading) return <Loading label="Loading versions…" />;
  if (isError)
    return <ErrorState error={error} title="Failed to load versions" />;
  if (!versions || versions.length === 0)
    return (
      <div className="muted" style={{ padding: 'var(--space-2)' }}>
        No versions registered for this model.
      </div>
    );

  return (
    <div className="stack" style={{ gap: 'var(--space-3)' }}>
      {rollback.isError && (
        <ErrorState error={rollback.error} title="Rollback failed" />
      )}
      <div className="table-wrap" style={{ background: 'var(--color-surface)' }}>
        <table className="table">
          <thead>
            <tr>
              <th>Version</th>
              <th>Stage</th>
              <th>Run</th>
              <th>Status</th>
              <th aria-label="Actions" />
            </tr>
          </thead>
          <tbody>
            {versions.map((v) => {
              const isProduction = v.stage === 'Production';
              const canRollback = !isProduction && !!v.run_id;
              const isThisPending =
                rollback.isPending && rollback.variables === v.run_id;
              return (
                <tr key={v.version}>
                  <td style={{ fontWeight: 600 }}>v{v.version}</td>
                  <td>
                    {isProduction ? (
                      <span className="chip chip--approved">Production</span>
                    ) : v.stage && v.stage !== 'None' ? (
                      <span className="badge">{v.stage}</span>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                  <td className="mono" title={v.run_id ?? undefined}>
                    {shortId(v.run_id)}
                  </td>
                  <td>
                    {v.status ? (
                      <StatusChip status={v.status} />
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                  <td style={{ textAlign: 'right' }}>
                    {isProduction ? (
                      <span className="muted" style={{ fontSize: 'var(--font-size-xs)' }}>
                        Active in Production
                      </span>
                    ) : canRollback ? (
                      <button
                        type="button"
                        className="btn btn--danger btn--sm"
                        onClick={() => setPendingRollback(v)}
                        disabled={rollback.isPending}
                      >
                        <RotateCcw size={12} aria-hidden="true" />
                        <span>{isThisPending ? 'Rolling back…' : 'Rollback'}</span>
                      </button>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <ConfirmDialog
        open={pendingRollback != null}
        title={`Roll back "${model.name}" to v${pendingRollback?.version ?? ''}?`}
        description={`This will re-point Production to version ${pendingRollback?.version ?? ''} (run ${shortId(pendingRollback?.run_id)}).`}
        confirmLabel="Confirm rollback"
        tone="danger"
        pending={rollback.isPending}
        onConfirm={() => {
          if (pendingRollback?.run_id) {
            rollback.mutate(pendingRollback.run_id);
          }
        }}
        onCancel={() => setPendingRollback(null)}
      />
    </div>
  );
}

export default function Deployments() {
  const {
    data: models,
    isLoading,
    isError,
    error,
    isFetching,
    refetch,
  } = useQuery({
    queryKey: ['models'],
    queryFn: listModels,
  });

  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [search, setSearch] = useState('');

  const toggle = (name: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!models) return [];
    if (!q) return models;
    return models.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        (m.production_run_id ?? '').toLowerCase().includes(q),
    );
  }, [models, search]);

  let body: React.ReactNode;
  if (isLoading) {
    body = <Loading label="Loading models…" />;
  } else if (isError) {
    body = (
      <div style={{ padding: 'var(--space-5)' }}>
        <ErrorState error={error} title="Failed to load models" />
      </div>
    );
  } else if (!models || models.length === 0) {
    body = (
      <div className="empty-state">
        <div className="empty-state__icon" aria-hidden="true">
          <Rocket size={20} />
        </div>
        <div className="empty-state__title">No registered models yet</div>
        <p className="muted" style={{ maxWidth: 380 }}>
          Approve a compression run to register it in MLflow and promote it to
          Production.
        </p>
      </div>
    );
  } else if (filteredModels.length === 0) {
    body = (
      <div className="empty-state">
        <div className="empty-state__title">No matching models</div>
        <button type="button" className="btn btn--sm" onClick={() => setSearch('')}>
          Clear search
        </button>
      </div>
    );
  } else {
    body = (
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Model Name</th>
              <th>Production Version</th>
              <th>Production Run</th>
              <th>Latest Version</th>
              <th aria-label="History" />
            </tr>
          </thead>
          <tbody>
            {filteredModels.map((m) => (
              <ModelRows
                key={m.name}
                model={m}
                expanded={expanded.has(m.name)}
                onToggle={() => toggle(m.name)}
              />
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return (
    <div className="stack">
      <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
        <div>
          <h1>CI Pipeline Deployments</h1>
          <div className="muted">
            Production model catalog, version history, and one-click rollback controls.
          </div>
        </div>
        <div className="row">
          <div className="search-box">
            <Search className="search-box__icon" aria-hidden="true" />
            <input
              type="search"
              className="search-box__input"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter models…"
              aria-label="Filter registered models"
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
          <button
            type="button"
            className="btn"
            onClick={() => refetch()}
            disabled={isFetching}
          >
            <RefreshCw
              size={14}
              aria-hidden="true"
              style={isFetching ? { animation: 'spin 0.7s linear infinite' } : undefined}
            />
            <span>{isFetching ? 'Refreshing…' : 'Refresh'}</span>
          </button>
        </div>
      </div>
      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        {body}
      </div>
    </div>
  );
}
