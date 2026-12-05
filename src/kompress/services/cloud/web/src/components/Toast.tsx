import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
} from 'react';
import type { ReactNode } from 'react';
import { CheckCircle2, Info, X, XCircle } from 'lucide-react';

type ToastTone = 'good' | 'bad' | 'info';

interface ToastItem {
  id: number;
  title: string;
  description?: string;
  tone: ToastTone;
}

interface ToastContextValue {
  notify: (opts: { title: string; description?: string; tone?: ToastTone }) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

let nextId = 1;

/** Provides lightweight, accessible toast notifications across the console. */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);

  const dismiss = useCallback((id: number) => {
    setItems((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const notify = useCallback(
    ({
      title,
      description,
      tone = 'info',
    }: {
      title: string;
      description?: string;
      tone?: ToastTone;
    }) => {
      const id = nextId++;
      setItems((prev) => [...prev.slice(-3), { id, title, description, tone }]);
      window.setTimeout(() => dismiss(id), 3400);
    },
    [dismiss],
  );

  const value = useMemo(() => ({ notify }), [notify]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toast-stack" aria-live="polite" aria-atomic="false">
        {items.map((item) => (
          <div key={item.id} className={`toast toast--${item.tone}`} role="status">
            {item.tone === 'good' ? (
              <CheckCircle2
                size={17}
                style={{ color: 'var(--color-good)', flexShrink: 0, marginTop: 1 }}
                aria-hidden="true"
              />
            ) : item.tone === 'bad' ? (
              <XCircle
                size={17}
                style={{ color: 'var(--color-bad)', flexShrink: 0, marginTop: 1 }}
                aria-hidden="true"
              />
            ) : (
              <Info
                size={17}
                style={{ color: 'var(--color-primary)', flexShrink: 0, marginTop: 1 }}
                aria-hidden="true"
              />
            )}
            <div className="toast__body">
              <div className="toast__title">{item.title}</div>
              {item.description && (
                <div className="toast__desc">{item.description}</div>
              )}
            </div>
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              style={{ padding: 2 }}
              onClick={() => dismiss(item.id)}
              aria-label="Dismiss notification"
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    return { notify: () => {} };
  }
  return ctx;
}
