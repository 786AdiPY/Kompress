// Run detail — "the Plan" for one compression run.
// Route: /runs/:runId
import { Link, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ArrowLeft,
  Award,
  BarChart3,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  FileCode2,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from 'lucide-react';

import {
  artifactUrl,
  exportUrl,
  getExportFormats,
  getReport,
  getRun,
} from '../api/client';
import type { CompressionReport, ExportFormat, VariantResult } from '../api/types';

import DeltaStat from '../components/DeltaStat';
import ErrorState from '../components/ErrorState';
import Loading from '../components/Loading';
import StatusChip from '../components/StatusChip';
import { useToast } from '../components/Toast';

import './RunDetail.css';

const POLL_MS = 2500;

export default function RunDetail() {
  const { runId } = useParams<{ runId: string }>();
  const { notify } = useToast();

  const runQuery = useQuery({
    queryKey: ['run', runId],
    queryFn: () => getRun(runId as string),
    enabled: !!runId,
    refetchInterval: (query) =>
      query.state.data?.status === 'pending_gate' ? POLL_MS : false,
  });

  const status = runQuery.data?.status;

  const reportQuery = useQuery({
    queryKey: ['report', runId],
    queryFn: () => getReport(runId as string),
    enabled: !!runId,
    retry: false,
    refetchInterval: (query) => {
      if (query.state.data) return false;
      return status === 'pending_gate' || status === undefined ? POLL_MS : false;
    },
  });

  if (!runId) {
    return <ErrorState error="No run id in the URL." title="Invalid run" />;
  }

  function copyRunId() {
    navigator.clipboard?.writeText(runId as string).then(() => {
      notify({ title: 'Run ID copied', description: runId, tone: 'info' });
    });
  }

  const modelName = reportQuery.data?.model;

  return (
    <div>
      <div className="rd-head">
        <div className="rd-head__left">
          <Link to="/dashboard" className="rd-backlink">
            <ArrowLeft size={13} aria-hidden="true" />
            <span>Back to runs</span>
          </Link>
          <div className="rd-head__title">
            <h1>{modelName ? `${modelName} · Plan` : 'Compression Run'}</h1>
            <button
              type="button"
              className="copy-pill"
              onClick={copyRunId}
              title="Copy full run ID"
            >
              <span>{runId.length > 14 ? `${runId.slice(0, 14)}…` : runId}</span>
              <Copy aria-hidden="true" />
            </button>
          </div>
        </div>
        <div className="rd-head__right">
          {status && <StatusChip status={status} />}
        </div>
      </div>

      <LifecycleStepper
        status={status}
        hasReport={Boolean(reportQuery.data)}
        gatePassed={reportQuery.data?.gate_passed}
      />

      {runQuery.isLoading ? (
        <Loading label="Loading run…" />
      ) : runQuery.isError ? (
        <ErrorState error={runQuery.error} title="Could not load this run" />
      ) : reportQuery.data ? (
        <Plan report={reportQuery.data} runId={runId} />
      ) : status === 'failed' ? (
        <ErrorState
          title="This run failed"
          error="The compression job failed before producing a report. Check the pipeline logs for this run."
        />
      ) : status === 'pending_gate' || status === undefined || reportQuery.isFetching ? (
        <div className="card">
          <Loading label="Compression in progress — benchmarking variants and evaluating gate. Polling…" />
        </div>
      ) : (
        <ErrorState error={reportQuery.error} title="Could not load the report" />
      )}
    </div>
  );
}

// ── lifecycle stepper ────────────────────────────────────────────────────────
function LifecycleStepper({
  status,
  hasReport,
  gatePassed,
}: {
  status: string | undefined;
  hasReport: boolean;
  gatePassed: boolean | undefined;
}) {
  const isFailed = status === 'failed';
  const isPendingGate = status === 'pending_gate' || !status;

  const step1 = 'done';
  const step2 = isFailed
    ? 'bad'
    : hasReport || !isPendingGate
      ? 'done'
      : 'active';
  const step3 = isFailed
    ? 'bad'
    : hasReport
      ? gatePassed
        ? 'done'
        : 'bad'
      : isPendingGate
        ? 'pending'
        : 'done';
  const step4 = isFailed
    ? 'bad'
    : hasReport
      ? 'done'
      : 'pending';

  const steps = [
    {
      n: '1',
      label: 'Queued',
      sub: 'Manifest & pointers',
      state: step1,
    },
    {
      n: '2',
      label: 'Compressed',
      sub: 'Variants benchmarked',
      state: step2,
    },
    {
      n: '3',
      label: 'Accuracy Gate',
      sub:
        hasReport && gatePassed != null
          ? gatePassed
            ? 'Thresholds passed'
            : 'Threshold failed'
          : 'Evaluating deltas',
      state: step3,
    },
    {
      n: '4',
      label: isFailed ? 'Failed' : 'Ready to Export',
      sub: isFailed ? 'Pipeline error' : 'Artifacts & device exports',
      state: step4,
    },
  ];

  return (
    <div className="rd-stepper" aria-label="Run lifecycle">
      {steps.map((s) => (
        <div key={s.n} className={`rd-step rd-step--${s.state}`}>
          <span className="rd-step__dot" aria-hidden="true">
            {s.state === 'done' ? (
              <Check size={14} />
            ) : s.state === 'bad' ? (
              <XCircle size={14} />
            ) : (
              s.n
            )}
          </span>
          <div className="rd-step__text">
            <span className="rd-step__label">{s.label}</span>
            <span className="rd-step__sub">{s.sub}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// ── the plan (report is available) ───────────────────────────────────────────
function Plan({
  report,
  runId,
}: {
  report: CompressionReport;
  runId: string;
}) {
  const { notify } = useToast();
  const d = report.deltas;
  const quality = pickQuality(d);

  function copyHash() {
    if (!report.base_model?.hash) return;
    navigator.clipboard?.writeText(report.base_model.hash).then(() => {
      notify({
        title: 'Model hash copied',
        description: report.base_model.hash,
        tone: 'info',
      });
    });
  }

  return (
    <div className="stack">
      {/* ── 1. Compression Results ── */}
      <section className="card">
        <div className="rd-section-title">
          <BarChart3 size={14} aria-hidden="true" />
          <span>Compression Results</span>
        </div>
        <div className="grid-stats" style={{ marginBottom: 'var(--space-5)' }}>
          <DeltaStat label="Size" value={d.size_delta_pct} unit="%" goodWhen="negative" />
          <DeltaStat
            label="Latency"
            value={d.latency_ms_delta}
            unit="ms"
            goodWhen="negative"
          />
          <DeltaStat
            label={quality.label}
            value={quality.value}
            goodWhen={quality.goodWhen}
          />
          <SpeedupStat value={d.speedup_vs_native} />
        </div>

        <VariantComparisonCharts report={report} />

        <VariantsTable report={report} runId={runId} />
      </section>

      {/* ── 2. Plan Overview ── */}
      <section className="card">
        <div className="rd-section-title">
          <FileCode2 size={14} aria-hidden="true" />
          <span>Plan Overview &amp; Provenance</span>
        </div>
        <div className="rd-provenance">
          <Prov label="Model" value={report.model} />
          <Prov label="Framework" value={report.framework} />
          <Prov label="Task" value={report.task} />
          <Prov label="Target hardware" value={report.target_hardware} />
          <div className="rd-prov">
            <span className="rd-prov__label">Base model hash</span>
            <div>
              <button
                type="button"
                className="copy-pill"
                onClick={copyHash}
                title={report.base_model?.hash || 'Copy hash'}
              >
                <span>{shortHash(report.base_model?.hash)}</span>
                <Copy aria-hidden="true" />
              </button>
            </div>
          </div>
          <Prov
            label="Best variant"
            value={`${report.best_variant?.name || 'onnx_fp16'} · ${report.best_variant?.format || 'onnx-fp16'}`}
          />
          {report.best_variant?.note && (
            <Prov label="Variant note" value={report.best_variant.note} />
          )}
        </div>
      </section>

      {/* ── 3. Accuracy Gate ── */}
      <section className="card">
        <div className="rd-section-title">
          {report.gate_passed ? (
            <ShieldCheck size={14} aria-hidden="true" />
          ) : (
            <ShieldAlert size={14} aria-hidden="true" />
          )}
          <span>Accuracy Gate</span>
        </div>
        <GateSection report={report} />
      </section>

      {/* ── 4. Recommended Variant ── */}
      <section className="card">
        <div className="rd-section-title">
          <Award size={14} aria-hidden="true" />
          <span>Recommended Variant</span>
        </div>
        <RecommendedVariantSection report={report} runId={runId} />
      </section>

      {/* ── 5. Download for Device & Export ── */}
      <section className="card">
        <div className="rd-section-title">
          <Cpu size={14} aria-hidden="true" />
          <span>Download / Export for Target Device</span>
        </div>
        <ExportSection runId={runId} targetHardware={report.target_hardware} />
      </section>
    </div>
  );
}

// ── visual comparison bar charts ─────────────────────────────────────────────
function VariantComparisonCharts({ report }: { report: CompressionReport }) {
  const variants = report.variants ?? [];
  if (variants.length === 0) return null;

  const maxSize = Math.max(...variants.map((v) => v.model_size_kb || 0), 1);
  const maxLatency = Math.max(...variants.map((v) => v.latency_ms || 0), 0.001);
  const bestName = report.best_variant?.name;

  return (
    <div className="rd-charts-grid">
      <div className="rd-chart">
        <div className="rd-chart__title">Model Footprint (KB — lower is better)</div>
        <div className="rd-bars">
          {variants.map((v) => {
            const pct = Math.max(4, Math.min(100, (v.model_size_kb / maxSize) * 100));
            const isBest = v.model === bestName;
            const isNative = v.kind === 'native';
            return (
              <div key={v.model} className="rd-bar-row">
                <div className="rd-bar-row__meta">
                  <span className="rd-bar-row__name">
                    {v.model}
                    {isBest && <span className="rd-tag rd-tag--best">best</span>}
                  </span>
                  <span className="rd-bar-row__val">{fmt(v.model_size_kb, 1)} KB</span>
                </div>
                <div className="rd-bar-track">
                  <div
                    className={`rd-bar-fill ${
                      isBest
                        ? 'rd-bar-fill--best'
                        : isNative
                          ? 'rd-bar-fill--native'
                          : ''
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rd-chart">
        <div className="rd-chart__title">Inference Latency (ms — lower is better)</div>
        <div className="rd-bars">
          {variants.map((v) => {
            const pct = Math.max(4, Math.min(100, (v.latency_ms / maxLatency) * 100));
            const isBest = v.model === bestName;
            const isNative = v.kind === 'native';
            return (
              <div key={v.model} className="rd-bar-row">
                <div className="rd-bar-row__meta">
                  <span className="rd-bar-row__name">
                    {v.model}
                    {isBest && <span className="rd-tag rd-tag--best">best</span>}
                  </span>
                  <span className="rd-bar-row__val">
                    {fmt(v.latency_ms, 3)} ms ({fmt(v.speedup_vs_native, 2)}×)
                  </span>
                </div>
                <div className="rd-bar-track">
                  <div
                    className={`rd-bar-fill ${
                      isBest
                        ? 'rd-bar-fill--best'
                        : isNative
                          ? 'rd-bar-fill--native'
                          : ''
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function RecommendedVariantSection({
  report,
  runId,
}: {
  report: CompressionReport;
  runId: string;
}) {
  const best = report.best_variant;
  const d = report.deltas;
  const formatStr = best?.format || best?.name || '';
  const isInt8 =
    (best?.name || '').includes('int8') || formatStr.toLowerCase().includes('int8');
  const variantLabel = isInt8
    ? 'INT8 Quantized'
    : (best?.name || 'ONNX_FP16').toUpperCase();

  return (
    <div className="rd-rec-card">
      <div className="rd-rec-card__info">
        <div className="rd-rec-card__title">
          <Award size={18} style={{ color: 'var(--color-primary)' }} aria-hidden="true" />
          <span>
            Recommended Variant: <strong>{variantLabel}</strong>
          </span>
          <span className="rd-tag rd-tag--best">Winner</span>
        </div>
        <div className="rd-rec-card__meta">
          Format: <strong>{formatStr || 'onnx-fp16'}</strong> · Target Hardware:{' '}
          <strong>{report.target_hardware}</strong>
          {d.speedup_vs_native != null && ` · ${fmt(d.speedup_vs_native, 2)}× Speedup`}
          {d.size_delta_pct != null && ` · ${fmt(d.size_delta_pct, 1)}% Size reduction`}
        </div>
        {best?.note && <div className="rd-rec-card__meta muted">{best.note}</div>}
      </div>
      <a
        className="btn btn--primary"
        href={artifactUrl(runId)}
        target="_blank"
        rel="noreferrer"
      >
        <Download size={15} aria-hidden="true" />
        <span>Download winner</span>
      </a>
    </div>
  );
}

// ── provenance cell ──────────────────────────────────────────────────────────
function Prov({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="rd-prov">
      <span className="rd-prov__label">{label}</span>
      <span className={mono ? 'rd-prov__value mono' : 'rd-prov__value'}>{value}</span>
    </div>
  );
}

// ── speedup headline tile ────────────────────────────────────────────────────
function SpeedupStat({ value }: { value: number | null | undefined }) {
  const tone =
    value == null || Number.isNaN(value) || value === 1
      ? 'neutral'
      : value > 1
        ? 'good'
        : 'bad';
  return (
    <div className="stat">
      <span className="stat__label">Speedup vs native</span>
      <span className={`stat__value stat__value--${tone}`}>
        {value == null || Number.isNaN(value) ? '—' : `${fmt(value, 2)}×`}
      </span>
    </div>
  );
}

// ── variants table ───────────────────────────────────────────────────────────
type MetricKey = 'accuracy' | 'auc' | 'f1' | 'rmse' | 'mae';
const CLASS_METRICS: { key: MetricKey; label: string; digits: number }[] = [
  { key: 'accuracy', label: 'Accuracy', digits: 4 },
  { key: 'auc', label: 'AUC', digits: 4 },
  { key: 'f1', label: 'F1', digits: 4 },
];
const REG_METRICS: { key: MetricKey; label: string; digits: number }[] = [
  { key: 'rmse', label: 'RMSE', digits: 2 },
  { key: 'mae', label: 'MAE', digits: 2 },
];

function VariantsTable({ report, runId }: { report: CompressionReport; runId: string }) {
  const metricCols = report.task === 'regression' ? REG_METRICS : CLASS_METRICS;
  const bestName = report.best_variant.name;

  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Variant</th>
            <th className="rd-num">Latency (ms)</th>
            <th className="rd-num">Size (KB)</th>
            <th className="rd-num">Speedup</th>
            {metricCols.map((m) => (
              <th key={m.key} className="rd-num">
                {m.label}
              </th>
            ))}
            <th className="rd-num">Action</th>
          </tr>
        </thead>
        <tbody>
          {report.variants.map((v: VariantResult) => {
            const isBest = v.model === bestName;
            const isNative = v.kind === 'native';
            return (
              <tr key={v.model} className={isBest ? 'rd-best' : undefined}>
                <td>
                  {v.model}
                  {isBest && <span className="rd-tag rd-tag--best">best</span>}
                  {isNative && <span className="rd-tag">baseline</span>}
                </td>
                <td className="rd-num">{fmt(v.latency_ms, 3)}</td>
                <td className="rd-num">{fmt(v.model_size_kb, 1)}</td>
                <td className="rd-num">{fmt(v.speedup_vs_native, 2)}×</td>
                {metricCols.map((m) => (
                  <td key={m.key} className="rd-num">
                    {fmt(v[m.key], m.digits)}
                  </td>
                ))}
                <td className="rd-num">
                  <a
                    href={artifactUrl(runId)}
                    download
                    className="btn btn--sm"
                  >
                    <Download size={12} aria-hidden="true" />
                    <span>Download</span>
                  </a>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ── promotion gate ───────────────────────────────────────────────────────────
interface GateCheck {
  variant?: string;
  passed?: boolean;
  latency_ms?: number;
  speedup?: number;
  acc_drop?: number;
  auc_drop?: number;
  rmse_rise?: number;
}

function GateSection({ report }: { report: CompressionReport }) {
  const passed = report.gate_passed;
  const gr = report.gate_report ?? {};
  const checks: GateCheck[] = Array.isArray(gr.checks) ? gr.checks : [];
  const isRegression = report.task === 'regression';

  return (
    <div>
      <div className={`rd-gate ${passed ? 'rd-gate--pass' : 'rd-gate--fail'}`}>
        {passed ? (
          <CheckCircle2 size={18} aria-hidden="true" />
        ) : (
          <XCircle size={18} aria-hidden="true" />
        )}
        <span>{passed ? 'Accuracy Gate: PASSED' : 'Accuracy Gate: FAILED'}</span>
      </div>

      {checks.length > 0 ? (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Variant</th>
                <th>Result</th>
                <th className="rd-num">Latency (ms)</th>
                <th className="rd-num">Speedup</th>
                {isRegression ? (
                  <th className="rd-num">RMSE rise</th>
                ) : (
                  <>
                    <th className="rd-num">Acc drop</th>
                    <th className="rd-num">AUC drop</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {checks.map((c, i) => (
                <tr key={c.variant ?? i}>
                  <td>{c.variant ?? '—'}</td>
                  <td>
                    <span className={c.passed ? 'rd-pass' : 'rd-fail'}>
                      {c.passed ? 'Pass' : 'Fail'}
                    </span>
                  </td>
                  <td className="rd-num">{fmt(c.latency_ms, 3)}</td>
                  <td className="rd-num">{fmt(c.speedup, 2)}×</td>
                  {isRegression ? (
                    <td className="rd-num">{fmt(c.rmse_rise, 4)}</td>
                  ) : (
                    <>
                      <td className="rd-num">{fmt(c.acc_drop, 4)}</td>
                      <td className="rd-num">{fmt(c.auc_drop, 4)}</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="muted">No per-variant gate checks reported.</div>
      )}
    </div>
  );
}

// ── download for device ──────────────────────────────────────────────────────
function ExportSection({
  runId,
  targetHardware,
}: {
  runId: string;
  targetHardware: string;
}) {
  const formatsQuery = useQuery({
    queryKey: ['export-formats', targetHardware],
    queryFn: () => getExportFormats(targetHardware),
  });

  if (formatsQuery.isLoading) {
    return <Loading label="Loading export formats…" />;
  }
  if (formatsQuery.isError) {
    return <ErrorState error={formatsQuery.error} title="Could not load export formats" />;
  }

  const formats = formatsQuery.data ?? [];

  return (
    <div className="rd-export-grid">
      {formats.map((f) => (
        <ExportCard key={f.format} runId={runId} format={f} />
      ))}
    </div>
  );
}

function ExportCard({ runId, format }: { runId: string; format: ExportFormat }) {
  return (
    <div
      className={`rd-export-card${
        format.recommended ? ' rd-export-card--recommended' : ''
      }${format.available ? '' : ' rd-export-card--disabled'}`}
    >
      <div className="rd-export-card__head">
        <span className="rd-export-card__label">{format.label}</span>
        {format.recommended && <span className="rd-tag rd-tag--best">recommended</span>}
      </div>
      <div className="rd-export-card__devices">{format.devices.join(' · ')}</div>
      {format.available ? (
        <a
          className={format.recommended ? 'btn btn--primary btn--sm' : 'btn btn--sm'}
          href={exportUrl(runId, format.format)}
          target="_blank"
          rel="noreferrer"
        >
          <Download size={13} aria-hidden="true" />
          <span>Download {format.extension}</span>
        </a>
      ) : (
        <button
          type="button"
          className="btn btn--sm"
          disabled
          title={format.unavailable_reason}
        >
          Unavailable
        </button>
      )}
      {!format.available && format.unavailable_reason && (
        <div className="rd-export-card__reason">{format.unavailable_reason}</div>
      )}
      {format.available && format.runtime_hint && (
        <div className="rd-export-card__hint mono">{format.runtime_hint}</div>
      )}
    </div>
  );
}

// ── helpers ──────────────────────────────────────────────────────────────────
function pickQuality(d: CompressionReport['deltas']): {
  label: string;
  value: number | null;
  goodWhen: 'positive' | 'negative';
} {
  if (d.accuracy_delta != null) {
    return { label: 'Accuracy', value: d.accuracy_delta, goodWhen: 'positive' };
  }
  if (d.auc_delta != null) {
    return { label: 'AUC', value: d.auc_delta, goodWhen: 'positive' };
  }
  if (d.rmse_delta != null) {
    return { label: 'RMSE', value: d.rmse_delta, goodWhen: 'negative' };
  }
  return { label: 'Quality', value: null, goodWhen: 'positive' };
}

function shortHash(hash: string | null | undefined): string {
  if (!hash) return '—';
  return hash.length > 16 ? `${hash.slice(0, 12)}…` : hash;
}

function fmt(value: number | null | undefined, digits = 2): string {
  if (value == null || Number.isNaN(value)) return '—';
  return value.toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: digits,
  });
}
