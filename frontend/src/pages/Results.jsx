// src/pages/Results.jsx
import { useState, useEffect } from "react";
import { getRuns, getPlotUrl } from "../services/api";
import { RefreshCw, ChevronDown, ImageOff } from "lucide-react";

const pct = (v) => (v != null ? `${(v * 100).toFixed(2)}%` : "—");
const fmt = (v) => (v != null ? v.toFixed(4) : "—");

// ── Per-class metrics table ──────────────────────────────────────────
function ClassTable({ report, classLabels }) {
  if (!report || !classLabels?.length) return null;
  const rows = classLabels.filter((c) => report[c]);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-xs text-slate-500 uppercase tracking-wider border-b border-slate-700">
            {["Classe", "Précision", "Rappel", "F1-score", "Support"].map((h) => (
              <th key={h} className="px-4 py-2 text-left font-medium">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((cls) => {
            const r = report[cls];
            const f1 = r["f1-score"];
            const color =
              f1 >= 0.9 ? "text-emerald-400" :
              f1 >= 0.7 ? "text-amber-400" : "text-red-400";
            return (
              <tr key={cls} className="border-t border-slate-700/40 hover:bg-slate-700/20">
                <td className="px-4 py-2.5 text-white font-medium">{cls}</td>
                <td className="px-4 py-2.5 text-slate-300 tabular-nums">{pct(r.precision)}</td>
                <td className="px-4 py-2.5 text-slate-300 tabular-nums">{pct(r.recall)}</td>
                <td className={`px-4 py-2.5 tabular-nums font-semibold ${color}`}>{pct(f1)}</td>
                <td className="px-4 py-2.5 text-slate-500 tabular-nums">{r.support?.toLocaleString()}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ── Plot viewer ──────────────────────────────────────────────────────
function PlotCard({ runId, plotType, title }) {
  const [src, setSrc] = useState(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    setSrc(null);
    setError(false);
    const url = getPlotUrl(runId, plotType);
    // Vérifier si l'image existe via fetch
    fetch(url, { headers: { Authorization: `Bearer ${localStorage.getItem("access_token")}` } })
      .then((r) => { if (r.ok) setSrc(url); else setError(true); })
      .catch(() => setError(true));
  }, [runId, plotType]);

  return (
    <div className="rounded-xl bg-slate-900/60 border border-slate-700/40 overflow-hidden">
      <p className="text-xs text-slate-400 px-4 py-2.5 border-b border-slate-700/40 font-medium">{title}</p>
      <div className="p-3 flex items-center justify-center min-h-[200px]">
        {src ? (
          <img src={src} alt={title} className="max-w-full rounded-lg" />
        ) : error ? (
          <div className="flex flex-col items-center gap-2 text-slate-600">
            <ImageOff size={24} />
            <span className="text-xs">Non disponible</span>
          </div>
        ) : (
          <RefreshCw size={20} className="text-slate-600 animate-spin" />
        )}
      </div>
    </div>
  );
}

// ── Metric badge ─────────────────────────────────────────────────────
function MetricBadge({ label, value, good }) {
  const color =
    good === undefined ? "text-slate-300 bg-slate-700/50" :
    good ? "text-emerald-300 bg-emerald-500/10 border border-emerald-500/20" :
            "text-red-300 bg-red-500/10 border border-red-500/20";
  return (
    <div className={`rounded-xl px-4 py-3 text-center ${color}`}>
      <p className="text-xs text-slate-500 mb-1">{label}</p>
      <p className="text-xl font-bold tabular-nums">{value}</p>
    </div>
  );
}

// ── Run detail accordion ─────────────────────────────────────────────
function RunDetail({ run }) {
  const [open, setOpen] = useState(false);
  const m = run.metrics;

  return (
    <div className="rounded-2xl bg-slate-800/60 border border-slate-700/50 overflow-hidden">
      {/* Header */}
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between px-5 py-4 hover:bg-slate-700/20 transition text-left"
      >
        <div className="flex items-center gap-4">
          <span className="text-xs text-slate-500 tabular-nums">#{run.id}</span>
          <span className="text-white font-medium">{run.model_type_display}</span>
          <span className={`text-xs px-2 py-0.5 rounded-full font-medium
            ${run.status === "completed" ? "text-emerald-400 bg-emerald-400/10" :
              run.status === "running" ? "text-sky-400 bg-sky-400/10 animate-pulse" :
              "text-red-400 bg-red-400/10"}`}>
            {run.status_display}
          </span>
        </div>
        <div className="flex items-center gap-6 text-sm">
          {m && (
            <>
              <span className="text-slate-400 hidden sm:block">
                F1 <span className="text-emerald-400 font-semibold">{pct(m.f1_macro)}</span>
              </span>
              <span className="text-slate-400 hidden sm:block">
                AUC <span className="text-sky-400 font-semibold">{fmt(m.auc_roc)}</span>
              </span>
            </>
          )}
          <ChevronDown
            size={16}
            className={`text-slate-400 transition-transform ${open ? "rotate-180" : ""}`}
          />
        </div>
      </button>

      {/* Expanded */}
      {open && m && (
        <div className="border-t border-slate-700/50 px-5 py-5 space-y-6">
          {/* Métriques globales */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricBadge label="F1-score macro" value={pct(m.f1_macro)} good={m.f1_macro >= 0.85} />
            <MetricBadge label="AUC-ROC" value={fmt(m.auc_roc)} good={m.auc_roc >= 0.9} />
            <MetricBadge label="Précision" value={pct(m.accuracy)} good={m.accuracy >= 0.9} />
            <MetricBadge
              label="Taux faux positifs"
              value={pct(m.false_positive_rate)}
              good={m.false_positive_rate <= 0.05}
            />
          </div>

          {/* Métriques secondaires */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center text-sm">
            {[
              ["Échantillons train", m.n_train_samples?.toLocaleString()],
              ["Échantillons test", m.n_test_samples?.toLocaleString()],
              ["Features", m.n_features],
              ["Durée (s)", m.training_time_seconds?.toFixed(1)],
            ].map(([l, v]) => (
              <div key={l} className="rounded-xl bg-slate-900/60 border border-slate-700/40 px-3 py-3">
                <p className="text-xs text-slate-500 mb-1">{l}</p>
                <p className="text-slate-200 font-semibold tabular-nums">{v ?? "—"}</p>
              </div>
            ))}
          </div>

          {/* Rapport par classe */}
          {m.per_class_report && (
            <div className="rounded-xl bg-slate-900/40 border border-slate-700/30 overflow-hidden">
              <p className="text-xs text-slate-400 px-4 py-2.5 border-b border-slate-700/40 font-medium">
                Rapport par classe
              </p>
              <ClassTable report={m.per_class_report} classLabels={m.class_labels} />
            </div>
          )}

          {/* Graphiques */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <PlotCard runId={run.id} plotType="confusion" title="Matrice de confusion" />
            <PlotCard runId={run.id} plotType="feature_importance" title="Importance des features" />
            <PlotCard runId={run.id} plotType="roc" title="Courbes ROC" />
            <PlotCard runId={run.id} plotType="shap" title="Explication SHAP" />
          </div>

          {/* Paramètres */}
          {run.parameters && Object.keys(run.parameters).length > 0 && (
            <details className="text-xs text-slate-500">
              <summary className="cursor-pointer hover:text-slate-300 transition">
                Paramètres d'entraînement
              </summary>
              <pre className="mt-2 p-3 rounded-lg bg-slate-900/60 border border-slate-700/40 text-slate-400 overflow-x-auto">
                {JSON.stringify(run.parameters, null, 2)}
              </pre>
            </details>
          )}
        </div>
      )}
    </div>
  );
}

// ── Main Results page ────────────────────────────────────────────────
export default function Results() {
  const [runs, setRuns] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState("all");

  const fetchRuns = async () => {
    try {
      const res = await getRuns();
      setRuns(res.data.results || res.data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchRuns(); }, []);

  const filtered = filter === "all"
    ? runs
    : runs.filter((r) => r.status === filter);

  return (
    <div className="min-h-screen bg-slate-900 text-white">
      <header className="border-b border-slate-800 px-8 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-base font-semibold">Résultats détaillés</h1>
          <p className="text-xs text-slate-500">{runs.length} session(s) d'entraînement</p>
        </div>
        <div className="flex items-center gap-3">
          {/* Filtre statut */}
          <div className="flex gap-1 bg-slate-800 rounded-xl p-1">
            {[["all", "Tous"], ["completed", "Terminés"], ["failed", "Échecs"]].map(([val, lbl]) => (
              <button
                key={val}
                onClick={() => setFilter(val)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition
                  ${filter === val ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"}`}
              >
                {lbl}
              </button>
            ))}
          </div>
          <button onClick={fetchRuns} className="p-2 rounded-xl hover:bg-slate-800 transition">
            <RefreshCw size={14} className={`text-slate-400 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </header>

      <main className="px-8 py-6 space-y-4 max-w-6xl mx-auto">
        {loading ? (
          <div className="flex justify-center py-20">
            <RefreshCw size={24} className="text-indigo-400 animate-spin" />
          </div>
        ) : filtered.length === 0 ? (
          <div className="py-20 text-center text-slate-500">
            Aucun résultat. Lancez un entraînement depuis le Dashboard.
          </div>
        ) : (
          filtered.map((run) => <RunDetail key={run.id} run={run} />)
        )}
      </main>
    </div>
  );
}
