// src/pages/Dashboard.jsx
import { useState, useEffect } from "react";
import { getStats, getRuns, startTraining } from "../services/api";
import {
  Activity, Shield, AlertTriangle, Cpu,
  Play, RefreshCw, CheckCircle, Clock, XCircle,
} from "lucide-react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, RadialBarChart, RadialBar,
} from "recharts";

// ── Helpers ──────────────────────────────────────────────────────────
const STATUS_STYLE = {
  completed: "text-emerald-400 bg-emerald-400/10 border border-emerald-400/20",
  running:   "text-sky-400 bg-sky-400/10 border border-sky-400/20 animate-pulse",
  pending:   "text-amber-400 bg-amber-400/10 border border-amber-400/20",
  failed:    "text-red-400 bg-red-400/10 border border-red-400/20",
};
const STATUS_ICON = {
  completed: <CheckCircle size={12} />,
  running:   <RefreshCw size={12} className="animate-spin" />,
  pending:   <Clock size={12} />,
  failed:    <XCircle size={12} />,
};
const pct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : "—");
const fmt = (v) => (v != null ? v.toFixed(4) : "—");

// ── Stat card ────────────────────────────────────────────────────────
function StatCard({ icon, label, value, sub, accent }) {
  return (
    <div className="relative overflow-hidden rounded-2xl bg-slate-800/60 border border-slate-700/50 p-5 backdrop-blur-sm">
      <div className={`absolute top-0 right-0 w-24 h-24 rounded-full blur-3xl opacity-10 ${accent}`} />
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium text-slate-400 uppercase tracking-wider mb-1">{label}</p>
          <p className="text-3xl font-bold text-white tabular-nums">{value ?? "—"}</p>
          {sub && <p className="text-xs text-slate-500 mt-1">{sub}</p>}
        </div>
        <div className={`p-2.5 rounded-xl ${accent} bg-opacity-15`}>{icon}</div>
      </div>
    </div>
  );
}

// ── Train modal ──────────────────────────────────────────────────────
function TrainModal({ onClose, onLaunch }) {
  const [form, setForm] = useState({ model_type: "xgboost", apply_smote: true, test_size: 0.15 });
  const [loading, setLoading] = useState(false);

  const MODEL_LABELS = {
    xgboost: "XGBoost (recommandé)",
    random_forest: "Random Forest",
    mlp: "MLP — Réseau de neurones",
    autoencoder: "Autoencoder (non supervisé)",
    hybrid: "Hybride — XGBoost + Autoencoder",
  };

  const submit = async () => {
    setLoading(true);
    try {
      await onLaunch(form);
      onClose();
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl bg-slate-800 border border-slate-700 p-6 shadow-2xl">
        <h2 className="text-lg font-semibold text-white mb-5">Lancer un entraînement</h2>

        <label className="block mb-4">
          <span className="text-xs text-slate-400 uppercase tracking-wider">Modèle</span>
          <select
            value={form.model_type}
            onChange={(e) => setForm({ ...form, model_type: e.target.value })}
            className="mt-1.5 w-full rounded-xl bg-slate-900 border border-slate-600 text-white px-3 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            {Object.entries(MODEL_LABELS).map(([k, v]) => (
              <option key={k} value={k}>{v}</option>
            ))}
          </select>
        </label>

        <label className="block mb-4">
          <span className="text-xs text-slate-400 uppercase tracking-wider">
            Taille du jeu de test : {Math.round(form.test_size * 100)}%
          </span>
          <input
            type="range" min={0.05} max={0.4} step={0.05}
            value={form.test_size}
            onChange={(e) => setForm({ ...form, test_size: parseFloat(e.target.value) })}
            className="mt-1.5 w-full accent-indigo-500"
          />
        </label>

        <label className="flex items-center gap-3 mb-6 cursor-pointer">
          <input
            type="checkbox" checked={form.apply_smote}
            onChange={(e) => setForm({ ...form, apply_smote: e.target.checked })}
            className="w-4 h-4 accent-indigo-500"
          />
          <span className="text-sm text-slate-300">Appliquer SMOTE (équilibrage des classes)</span>
        </label>

        <div className="flex gap-3">
          <button
            onClick={onClose}
            className="flex-1 py-2.5 rounded-xl border border-slate-600 text-slate-300 text-sm hover:bg-slate-700 transition"
          >
            Annuler
          </button>
          <button
            onClick={submit} disabled={loading}
            className="flex-1 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium transition disabled:opacity-50 flex items-center justify-center gap-2"
          >
            {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
            {loading ? "Lancement…" : "Démarrer"}
          </button>
        </div>
      </div>
    </div>
  );
}

// ── Run row ──────────────────────────────────────────────────────────
function RunRow({ run }) {
  const m = run.metrics;
  return (
    <tr className="border-t border-slate-700/50 hover:bg-slate-700/20 transition">
      <td className="px-4 py-3 text-slate-400 text-xs tabular-nums">#{run.id}</td>
      <td className="px-4 py-3 text-white text-sm font-medium">{run.model_type_display}</td>
      <td className="px-4 py-3">
        <span className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium ${STATUS_STYLE[run.status]}`}>
          {STATUS_ICON[run.status]} {run.status_display}
        </span>
      </td>
      <td className="px-4 py-3 text-slate-300 text-sm tabular-nums">{m ? pct(m.f1_macro) : "—"}</td>
      <td className="px-4 py-3 text-slate-300 text-sm tabular-nums">{m ? fmt(m.auc_roc) : "—"}</td>
      <td className="px-4 py-3 text-slate-300 text-sm tabular-nums">{m ? pct(m.accuracy) : "—"}</td>
      <td className="px-4 py-3 text-slate-500 text-xs">
        {new Date(run.created_at).toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "short" })}
      </td>
    </tr>
  );
}

// ── Main Dashboard ────────────────────────────────────────────────────
export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [runs, setRuns] = useState([]);
  const [showModal, setShowModal] = useState(false);
  const [loading, setLoading] = useState(true);

  const fetchData = async () => {
    try {
      const [statsRes, runsRes] = await Promise.all([getStats(), getRuns()]);
      setStats(statsRes.data);
      setRuns(runsRes.data.results || runsRes.data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 10000); // Polling toutes les 10s
    return () => clearInterval(interval);
  }, []);

  const handleLaunch = async (params) => {
    await startTraining(params);
    setTimeout(fetchData, 1500);
  };

  // Données pour le graphique comparatif
  const chartData = runs
    .filter((r) => r.metrics && r.status === "completed")
    .slice(0, 8)
    .map((r) => ({
      name: r.model_type_display,
      F1: r.metrics ? +(r.metrics.f1_macro * 100).toFixed(1) : 0,
      AUC: r.metrics?.auc_roc ? +(r.metrics.auc_roc * 100).toFixed(1) : 0,
      FPR: r.metrics ? +(r.metrics.false_positive_rate * 100).toFixed(2) : 0,
    }));

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-900 flex items-center justify-center">
        <RefreshCw size={28} className="text-indigo-400 animate-spin" />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-900 text-white">
      {/* Header */}
      <header className="border-b border-slate-800 px-8 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-xl bg-indigo-600/20 border border-indigo-500/30">
            <Shield size={20} className="text-indigo-400" />
          </div>
          <div>
            <h1 className="text-base font-semibold text-white">IDS Hybride</h1>
            <p className="text-xs text-slate-500">Détection d'intrusions par ML — UVBF</p>
          </div>
        </div>
        <button
          onClick={() => setShowModal(true)}
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-sm font-medium transition"
        >
          <Play size={14} /> Nouvel entraînement
        </button>
      </header>

      <main className="px-8 py-6 space-y-8 max-w-7xl mx-auto">
        {/* KPI Cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            icon={<Activity size={20} className="text-indigo-400" />}
            label="Entraînements" value={stats?.total_runs ?? 0}
            sub={`${stats?.completed_runs ?? 0} terminés`}
            accent="bg-indigo-500"
          />
          <StatCard
            icon={<Cpu size={20} className="text-emerald-400" />}
            label="Meilleur F1-score"
            value={stats?.best_f1 ? pct(stats.best_f1) : "—"}
            sub={stats?.best_model ?? "Aucun modèle"}
            accent="bg-emerald-500"
          />
          <StatCard
            icon={<Shield size={20} className="text-sky-400" />}
            label="Prédictions" value={stats?.total_predictions ?? 0}
            sub="Flux analysés"
            accent="bg-sky-500"
          />
          <StatCard
            icon={<AlertTriangle size={20} className="text-red-400" />}
            label="Alertes" value={stats?.total_alerts ?? 0}
            sub="Menaces détectées"
            accent="bg-red-500"
          />
        </div>

        {/* Chart */}
        {chartData.length > 0 && (
          <div className="rounded-2xl bg-slate-800/60 border border-slate-700/50 p-5">
            <h2 className="text-sm font-medium text-slate-300 mb-4">Comparaison des modèles</h2>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={chartData} barGap={4}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis unit="%" tick={{ fill: "#94a3b8", fontSize: 11 }} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 8 }}
                  labelStyle={{ color: "#e2e8f0" }}
                  formatter={(v, n) => [`${v}%`, n]}
                />
                <Bar dataKey="F1" name="F1-score" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="AUC" name="AUC-ROC" fill="#22c55e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="FPR" name="Faux positifs" fill="#ef4444" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Runs table */}
        <div className="rounded-2xl bg-slate-800/60 border border-slate-700/50 overflow-hidden">
          <div className="flex items-center justify-between px-5 py-4 border-b border-slate-700/50">
            <h2 className="text-sm font-medium text-slate-300">Sessions d'entraînement</h2>
            <button onClick={fetchData} className="p-1.5 rounded-lg hover:bg-slate-700 transition">
              <RefreshCw size={14} className="text-slate-400" />
            </button>
          </div>
          {runs.length === 0 ? (
            <div className="py-16 text-center text-slate-500 text-sm">
              Aucun entraînement pour le moment. Cliquez sur « Nouvel entraînement ».
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left">
                <thead>
                  <tr className="text-xs text-slate-500 uppercase tracking-wider">
                    {["#", "Modèle", "Statut", "F1-score", "AUC-ROC", "Précision", "Date"].map((h) => (
                      <th key={h} className="px-4 py-3 font-medium">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => <RunRow key={r.id} run={r} />)}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </main>

      {showModal && (
        <TrainModal onClose={() => setShowModal(false)} onLaunch={handleLaunch} />
      )}
    </div>
  );
}
