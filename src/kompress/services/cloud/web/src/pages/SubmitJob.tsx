// Submit a compression job (route '/submit').
import { useRef, useState } from 'react';
import type { ChangeEvent, DragEvent, FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Cpu,
  FileSpreadsheet,
  FolderArchive,
  Rocket,
  Settings2,
  SlidersHorizontal,
  UploadCloud,
  XCircle,
} from 'lucide-react';

import { getHardwareTargets, submitRun, uploadFile } from '../api/client';
import type { UploadResponse } from '../api/client';
import type { JobIn } from '../api/types';
import ErrorState from '../components/ErrorState';
import { useToast } from '../components/Toast';
import './SubmitJob.css';

const FRAMEWORKS = ['xgboost', 'lightgbm', 'sklearn', 'pytorch'] as const;
const TASKS = [
  'binary_classification',
  'multiclass_classification',
  'regression',
] as const;

function humanSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB'];
  let n = bytes / 1024;
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i += 1;
  }
  return `${n.toFixed(1)} ${units[i]}`;
}

/** Drag-and-drop file upload zone that streams directly to POST /uploads. */
function FileUploadField({
  id,
  label,
  accept,
  hint,
  kind,
  icon,
  onUploaded,
}: {
  id: string;
  label: string;
  accept: string;
  hint: string;
  kind: 'model' | 'test_data';
  icon: 'model' | 'data';
  onUploaded: (res: UploadResponse | null) => void;
}) {
  const { notify } = useToast();
  const inputRef = useRef<HTMLInputElement>(null);
  const [fileName, setFileName] = useState('');
  const [fileSize, setFileSize] = useState(0);
  const [dragging, setDragging] = useState(false);

  const upload = useMutation({
    mutationFn: (file: File) => uploadFile(file, kind),
    onSuccess: (res, file) => {
      onUploaded(res);
      notify({
        title: `${kind === 'model' ? 'Model' : 'Test data'} uploaded`,
        description: `${file.name} (${humanSize(file.size)})`,
        tone: 'good',
      });
    },
    onError: (err) => {
      onUploaded(null);
      notify({
        title: 'Upload failed',
        description: (err as Error).message,
        tone: 'bad',
      });
    },
  });

  function handleFile(file: File | undefined) {
    if (!file) return;
    setFileName(file.name);
    setFileSize(file.size);
    onUploaded(null);
    upload.mutate(file);
  }

  function onChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    handleFile(file);
  }

  function onDrop(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    handleFile(file);
  }

  const stateClass = dragging
    ? 'dropzone--dragging'
    : fileName && upload.isSuccess
      ? 'dropzone--ok'
      : fileName && upload.isError
        ? 'dropzone--err'
        : '';

  return (
    <div className="field field--full">
      <label htmlFor={id}>{label}</label>
      <label
        htmlFor={id}
        className={`dropzone ${stateClass}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          id={id}
          type="file"
          accept={accept}
          className="dropzone__input"
          onChange={onChange}
        />
        <span className="dropzone__icon" aria-hidden="true">
          {upload.isPending ? (
            <span className="spinner" />
          ) : upload.isSuccess ? (
            <CheckCircle2 size={18} />
          ) : upload.isError ? (
            <XCircle size={18} />
          ) : icon === 'model' ? (
            <FolderArchive size={18} />
          ) : (
            <FileSpreadsheet size={18} />
          )}
        </span>
        <span className="dropzone__body">
          <span className="dropzone__title">
            {!fileName
              ? 'Drag & drop file here, or click to browse'
              : upload.isPending
                ? `Uploading ${fileName}…`
                : fileName}
          </span>
          <span className="dropzone__sub">
            {!fileName && hint}
            {fileName && upload.isPending && `${humanSize(fileSize)} · streaming to object store`}
            {fileName && upload.isSuccess && `${humanSize(fileSize)} · ready (${upload.data.ref})`}
            {fileName && upload.isError && (upload.error as Error).message}
          </span>
        </span>
        <span className="btn btn--sm" aria-hidden="true">
          {fileName ? 'Replace' : 'Browse'}
        </span>
      </label>
    </div>
  );
}

export default function SubmitJob() {
  const navigate = useNavigate();
  const { notify } = useToast();

  // ── core fields ────────────────────────────────────────────────────────────
  const [name, setName] = useState('');
  const [modelUpload, setModelUpload] = useState<UploadResponse | null>(null);
  const [testUpload, setTestUpload] = useState<UploadResponse | null>(null);
  const [framework, setFramework] = useState<string>(FRAMEWORKS[0]);
  const [task, setTask] = useState<string>(TASKS[0]);
  const [numClasses, setNumClasses] = useState('3');
  const [target, setTarget] = useState('target');
  const [hardware, setHardware] = useState('');

  // ── advanced (gate + compression) ───────────────────────────────────────────
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [maxAccDrop, setMaxAccDrop] = useState('0.01');
  const [maxAucDrop, setMaxAucDrop] = useState('0.01');
  const [maxRmseRise, setMaxRmseRise] = useState('0.05');
  const [methods, setMethods] = useState('');

  const isMulticlass = task === 'multiclass_classification';

  const hardwareQuery = useQuery({
    queryKey: ['hardware-targets'],
    queryFn: getHardwareTargets,
  });

  const mutation = useMutation({
    mutationFn: submitRun,
    onSuccess: (res) => {
      notify({
        title: 'Compression job queued',
        description: `Run ${res.run_id.slice(0, 10)}… started`,
        tone: 'good',
      });
      navigate(`/runs/${res.run_id}`);
    },
  });

  const numClassesValid =
    !isMulticlass ||
    (Number.isFinite(Number(numClasses)) && Number(numClasses) >= 2);
  const canSubmit =
    modelUpload != null &&
    testUpload != null &&
    hardware !== '' &&
    numClassesValid &&
    !mutation.isPending;

  function buildJob(): JobIn {
    if (!modelUpload || !testUpload) throw new Error('files not uploaded yet');
    const model: JobIn['model'] = {
      ref: modelUpload.ref,
      framework,
      task,
    };
    if (name.trim()) model.name = name.trim();
    if (target.trim()) model.target = target.trim();
    if (isMulticlass) {
      const n = parseInt(numClasses, 10);
      if (Number.isFinite(n)) model.num_classes = n;
    }

    const job: JobIn = {
      model,
      test_data: { ref: testUpload.ref },
      target_hardware: hardware,
    };

    const methodList = methods
      .split(',')
      .map((m) => m.trim())
      .filter(Boolean);
    if (methodList.length) job.compression = { methods: methodList };

    const gate: NonNullable<JobIn['gate']> = {};
    const acc = parseFloat(maxAccDrop);
    const auc = parseFloat(maxAucDrop);
    const rmse = parseFloat(maxRmseRise);
    if (Number.isFinite(acc)) gate.max_acc_drop = acc;
    if (Number.isFinite(auc)) gate.max_auc_drop = auc;
    if (Number.isFinite(rmse)) gate.max_rmse_rise = rmse;
    if (Object.keys(gate).length) job.gate = gate;

    return job;
  }

  function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!canSubmit) return;
    mutation.mutate(buildJob());
  }

  return (
    <div className="stack">
      <div>
        <h1 className="page-title" style={{ marginBottom: 'var(--space-1)' }}>
          Submit a compression job
        </h1>
        <p className="muted">
          Upload a trained model and test CSV. Kompress benchmarks every applicable
          variant on your target hardware and evaluates the accuracy gate.
        </p>
      </div>

      <form className="submit-layout" onSubmit={onSubmit} noValidate>
        {/* ── left column: form cards ─────────────────────────────────────── */}
        <div className="stack">
          <section className="card">
            <div className="submit-section-head">
              <UploadCloud size={14} aria-hidden="true" />
              <span>1. Model &amp; Test Dataset</span>
            </div>

            <div className="submit-form__grid">
              <div className="field field--full">
                <label htmlFor="model-name">
                  Model name <span className="field__hint">(optional)</span>
                </label>
                <input
                  id="model-name"
                  className="input"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="anomaly-detector (defaults to framework name)"
                />
              </div>

              <FileUploadField
                id="model-file"
                label="Model artifact"
                accept=".pkl,.pickle,.pt,.pth,.safetensors,.onnx,.bin"
                hint="Supports .pkl, .pt, .pth, .safetensors, .onnx (< 10 GB)"
                kind="model"
                icon="model"
                onUploaded={setModelUpload}
              />

              <FileUploadField
                id="test-file"
                label="Test dataset (.csv)"
                accept=".csv"
                hint="Used for benchmarking & gate evaluation; features are auto-inferred"
                kind="test_data"
                icon="data"
                onUploaded={setTestUpload}
              />
            </div>
          </section>

          <section className="card">
            <div className="submit-section-head">
              <Settings2 size={14} aria-hidden="true" />
              <span>2. Framework, Task &amp; Target Hardware</span>
            </div>

            <div className="submit-form__grid">
              <div className="field field--full">
                <label>Framework</label>
                <div className="pill-group" role="radiogroup" aria-label="Framework">
                  {FRAMEWORKS.map((f) => (
                    <button
                      key={f}
                      type="button"
                      role="radio"
                      aria-checked={framework === f}
                      className={`pill-option ${
                        framework === f ? 'pill-option--active' : ''
                      }`}
                      onClick={() => setFramework(f)}
                    >
                      {f}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field">
                <label htmlFor="task">Task</label>
                <select
                  id="task"
                  className="select"
                  value={task}
                  onChange={(e) => setTask(e.target.value)}
                >
                  {TASKS.map((t) => (
                    <option key={t} value={t}>
                      {t.replace(/_/g, ' ')}
                    </option>
                  ))}
                </select>
              </div>

              {isMulticlass && (
                <div className="field">
                  <label htmlFor="num-classes">Number of classes</label>
                  <input
                    id="num-classes"
                    className="input"
                    type="number"
                    min={2}
                    step={1}
                    value={numClasses}
                    onChange={(e) => setNumClasses(e.target.value)}
                  />
                </div>
              )}

              <div className="field">
                <label htmlFor="target">
                  Target column <span className="field__hint">(label to predict)</span>
                </label>
                <input
                  id="target"
                  className="input"
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  placeholder="target"
                />
              </div>

              <div className="field field--full">
                <label>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <Cpu size={14} aria-hidden="true" />
                    <span>Target hardware</span>
                  </span>
                </label>
                {hardwareQuery.isLoading ? (
                  <div className="form-note">Loading hardware targets…</div>
                ) : hardwareQuery.isError ? (
                  <span className="form-note" style={{ color: 'var(--color-bad)' }}>
                    Could not load hardware targets — is the API running?
                  </span>
                ) : (
                  <div
                    className="pill-group"
                    role="radiogroup"
                    aria-label="Target hardware"
                  >
                    {(hardwareQuery.data ?? []).map((h) => (
                      <button
                        key={h}
                        type="button"
                        role="radio"
                        aria-checked={hardware === h}
                        className={`pill-option ${
                          hardware === h ? 'pill-option--active' : ''
                        }`}
                        onClick={() => setHardware(h)}
                      >
                        {h}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* ── advanced (collapsible) ───────────────────────────────────── */}
            <div className="advanced">
              <button
                type="button"
                className="advanced__toggle"
                aria-expanded={showAdvanced}
                onClick={() => setShowAdvanced((v) => !v)}
              >
                {showAdvanced ? (
                  <ChevronDown size={15} aria-hidden="true" />
                ) : (
                  <ChevronRight size={15} aria-hidden="true" />
                )}
                <SlidersHorizontal size={14} aria-hidden="true" />
                <span>Advanced gate thresholds &amp; methods</span>
              </button>

              {showAdvanced && (
                <div className="advanced__body">
                  <p className="form-note" style={{ marginBottom: 'var(--space-4)' }}>
                    Quality gate thresholds — a variant is auto-rejected if it drops
                    below these. Leave the defaults unless you have a reason.
                  </p>
                  <div className="submit-form__grid">
                    <div className="field">
                      <label htmlFor="max-acc-drop">Max accuracy drop</label>
                      <input
                        id="max-acc-drop"
                        className="input"
                        type="number"
                        step="0.01"
                        value={maxAccDrop}
                        onChange={(e) => setMaxAccDrop(e.target.value)}
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="max-auc-drop">Max AUC drop</label>
                      <input
                        id="max-auc-drop"
                        className="input"
                        type="number"
                        step="0.01"
                        value={maxAucDrop}
                        onChange={(e) => setMaxAucDrop(e.target.value)}
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="max-rmse-rise">Max RMSE rise</label>
                      <input
                        id="max-rmse-rise"
                        className="input"
                        type="number"
                        step="0.01"
                        value={maxRmseRise}
                        onChange={(e) => setMaxRmseRise(e.target.value)}
                      />
                    </div>
                    <div className="field field--full">
                      <label htmlFor="methods">
                        Compression methods{' '}
                        <span className="field__hint">(optional, comma-separated)</span>
                      </label>
                      <input
                        id="methods"
                        className="input mono"
                        value={methods}
                        onChange={(e) => setMethods(e.target.value)}
                        placeholder="onnx_fp32, onnx_int8_dynamic"
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          </section>

          {mutation.isError && (
            <ErrorState error={mutation.error} title="Submission failed" />
          )}
        </div>

        {/* ── right column: sticky job summary ────────────────────────────── */}
        <aside className="card submit-summary" aria-label="Job summary">
          <div className="submit-section-head" style={{ marginBottom: 0 }}>
            <Rocket size={14} aria-hidden="true" />
            <span>Job Readiness</span>
          </div>

          <div className="summary-list">
            <SummaryRow
              done={modelUpload != null}
              label="Model"
              value={modelUpload ? modelUpload.filename : 'Required'}
            />
            <SummaryRow
              done={testUpload != null}
              label="Test CSV"
              value={testUpload ? testUpload.filename : 'Required'}
            />
            <SummaryRow done label="Framework" value={framework} />
            <SummaryRow
              done
              label="Task"
              value={task.replace(/_/g, ' ')}
            />
            <SummaryRow
              done={hardware !== ''}
              label="Hardware"
              value={hardware || 'Select target'}
            />
          </div>

          <div className="summary-divider" />

          <button
            type="submit"
            className="btn btn--primary"
            style={{ width: '100%' }}
            disabled={!canSubmit}
          >
            {mutation.isPending ? 'Submitting…' : 'Launch Compression Job'}
          </button>

          {!canSubmit && !mutation.isPending && (
            <p className="form-note">
              Upload both files and choose a target hardware to enable submission.
            </p>
          )}
        </aside>
      </form>
    </div>
  );
}

function SummaryRow({
  done,
  label,
  value,
}: {
  done: boolean;
  label: string;
  value: string;
}) {
  return (
    <div className="summary-item">
      <span className="summary-item__label">
        {done ? (
          <CheckCircle2
            size={14}
            style={{ color: 'var(--color-good)', flexShrink: 0 }}
            aria-hidden="true"
          />
        ) : (
          <Circle
            size={14}
            style={{ color: 'var(--color-faint)', flexShrink: 0 }}
            aria-hidden="true"
          />
        )}
        <span>{label}</span>
      </span>
      <span className="summary-item__val" title={value}>
        {value}
      </span>
    </div>
  );
}
