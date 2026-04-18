// src/pages/Predict.jsx
import { useState, useEffect } from "react";
import { predict, getRuns } from "../services/api";
import { Activity, AlertTriangle, CheckCircle, RefreshCw, Zap } from "lucide-react";

// Features CICIDS 2017 les plus importantes (sous-ensemble représentatif)
const FEATURE_GROUPS = [
  {
    label: "Volume du flux",
    features: [
      { key: "Flow Duration", label: "Durée du flux (µs)", default: 50000 },
      { key: "Total Fwd Packets", label: "Paquets envoyés", default: 10 },
      { key: "Total Backward Packets", label: "Paquets reçus", default: 8 },
      { key: "Total Length of Fwd Packets", label: "Volume envoyé (bytes)", default: 1400 },
      { key: "Total Length of Bwd Packets", label: "Volume reçu (bytes)", default: 800 },
    ],
  },
  {
    label: "Caractéristiques temporelles",
    features: [
      { key: "Flow Bytes/s", label: "Débit (bytes/s)", default: 15000 },
      { key: "Flow Packets/s", label: "Paquets/s", default: 200 },
      { key: "Flow IAT Mean", label: "IAT moyen (µs)", default: 5000 },
      { key: "Fwd IAT Mean", label: "IAT émis moyen (µs)", default: 6000 },
      { key: "Bwd IAT Mean", label: "IAT reçus moyen (µs)", default: 4500 },
    ],
  },
  {
    label: "Flags TCP",
    features: [
      { key: "FIN Flag Count", label: "Flags FIN", default: 1 },
      { key: "SYN Flag Count", label: "Flags SYN", default: 1 },
      { key: "RST Flag Count", label: "Flags RST", default: 0 },
      { key: "PSH Flag Count", label: "Flags PSH", default: 4 },
      { key: "ACK Flag Count", label: "Flags ACK", default: 9 },
    ],
  },
  {
    label: "Taille des paquets",
    features: [
      { key: "Fwd Packet Length Max", label: "Max paquet émis (bytes)", default: 1460 },
      { key: "Fwd Packet Length Mean", label: "Moy paquet émis (bytes)", default: 140 },
      { key: "Bwd Packet Length Max", label: "Max paquet reçu (bytes)", default: 1460 },
      { key: "Bwd Packet Length Mean", label: "Moy paquet reçu (bytes)", default: 100 },
      { key: "Packet Length Mean", label: "Longueur moy globale (bytes)", default: 120 },
    ],
  },
];

const VERDICT_STYLE = {
  BENIGN:       { color: "text-emerald-300", bg: "bg-emerald-500/10 border-emerald-500/30", icon: <CheckCircle size={20} /> },
  DoS:          { color: "text-red-300",     bg: "bg-red-500/10 border-red-500/30",         icon: <AlertTriangle size={20} /> },
  BruteForce:   { color: "text-orange-300",  bg: "bg-orange-500/10 border-orange-500/30",   icon: <AlertTriangle size={20} /> },
  WebAttack:    { color: "text-yellow-300",  bg: "bg-yellow-500/10 border-yellow-500/30",   icon: <AlertTriangle size={20} /> },
  Infiltration: { color: "text-red-300",     bg: "bg-red-500/10 border-red-500/30",         icon: <AlertTriangle size={20} /> },
  Anomaly:      { color: "text-purple-300",  bg: "bg-purple-500/10 border-purple-500/30",   icon: <Activity size={20} /> },
};

// ── Probability bar ──────────────────────────────────────────────────
function ProbBar({ label, value }) {
  const pct = (value * 100).toFixed(1);
  const isHigh = value > 0.5;
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs">
        <span className="text-slate-400">{label}</span>
        <span className={`font-medium tabular-nums ${isHigh ? "text-indigo-300" : "text-slate-500"}`}>{pct}%</span>
      </div>
      <div className="h-1.5 bg-slate-700 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-500 ${isHigh ? "bg-indigo-500" : "bg-slate-600"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

// ── Feature input ────────────────────────────────────────────────────
function FeatureInput({ feature, value, onChange }) {
  return (
    <div>
      <label className="block text-xs text-slate-400 mb-1">{feature.label}</label>
      <input
        type="number"
        value={value}
        onChange={(e) => onChange(feature.key, parseFloat(e.target.value) || 0)}
        className="w-full bg-slate-900 border border-slate-600 rounded-lg px-3 py-2 text-sm text-white
                   focus:outline-none focus:ring-2 focus:ring-indigo-500 tabular-nums"
      />
    </div>
  );
}

// ── Preset scenarios ─────────────────────────────────────────────────
const PRESETS = {
  normal: {
    label: "Trafic normal",
    desc: "Flux HTTP typique",
    values: {
      "Flow Duration": 52000, "Total Fwd Packets": 12, "Total Backward Packets": 10,
      "Total Length of Fwd Packets": 1800, "Total Length of Bwd Packets": 950,
      "Flow Bytes/s": 18000, "Flow Packets/s": 230, "Flow IAT Mean": 4300,
      "Fwd IAT Mean": 5100, "Bwd IAT Mean": 3800, "FIN Flag Count": 1,
      "SYN Flag Count": 1, "RST Flag Count": 0, "PSH Flag Count": 5,
      "ACK Flag Count": 11, "Fwd Packet Length Max": 1460, "Fwd Packet Length Mean": 150,
      "Bwd Packet Length Max": 1460, "Bwd Packet Length Mean": 95, "Packet Length Mean": 125,
    },
  },
  dos: {
    label: "Attaque DoS",
    desc: "Flood SYN massif",
    values: {
      "Flow Duration": 1200, "Total Fwd Packets": 4500, "Total Backward Packets": 0,
      "Total Length of Fwd Packets": 270000, "Total Length of Bwd Packets": 0,
      "Flow Bytes/s": 225000, "Flow Packets/s": 3750, "Flow IAT Mean": 250,
      "Fwd IAT Mean": 250, "Bwd IAT Mean": 0, "FIN Flag Count": 0,
      "SYN Flag Count": 4500, "RST Flag Count": 0, "PSH Flag Count": 0,
      "ACK Flag Count": 0, "Fwd Packet Length Max": 60, "Fwd Packet Length Mean": 60,
      "Bwd Packet Length Max": 0, "Bwd Packet Length Mean": 0, "Packet Length Mean": 60,
    },
  },
  bruteforce: {
    label: "Brute Force SSH",
    desc: "Tentatives répétées",
    values: {
      "Flow Duration": 980000, "Total Fwd Packets": 38, "Total Backward Packets": 30,
      "Total Length of Fwd Packets": 3200, "Total Length of Bwd Packets": 2800,
      "Flow Bytes/s": 6100, "Flow Packets/s": 70, "Flow IAT Mean": 14500,
      "Fwd IAT Mean": 26000, "Bwd IAT Mean": 32000, "FIN Flag Count": 2,
      "SYN Flag Count": 19, "RST Flag Count": 0, "PSH Flag Count": 3,
      "ACK Flag Count": 28, "Fwd Packet Length Max": 200, "Fwd Packet Length Mean": 84,
      "Bwd Packet Length Max": 180, "Bwd Packet Length Mean": 93, "Packet Length Mean": 89,
    },
  },
};

// ── Main Predict page ────────────────────────────────────────────────
export default function Predict() {
  // Initialiser les features avec leurs valeurs par défaut
  const defaultValues = Object.fromEntries(
    FEATURE_GROUPS.flatMap((g) => g.features.map((f) => [f.key, f.default]))
  );

  const [features, setFeatures] = useState(defaultValues);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [runs, setRuns] = useState([]);
  const [selectedRun, setSelectedRun] = useState("");

  useEffect(() => {
    getRuns()
      .then((r) => {
        const completed = (r.data.results || r.data).filter((x) => x.status === "completed");
        setRuns(completed);
        if (completed.length > 0) setSelectedRun(completed[0].id);
      })
      .catch(console.error);
  }, []);

  const handleChange = (key, val) => setFeatures((prev) => ({ ...prev, [key]: val }));

  const applyPreset = (preset) => {
    setFeatures((prev) => ({ ...prev, ...PRESETS[preset].values }));
    setResult(null);
  };

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const payload = { features, ...(selectedRun ? { run_id: selectedRun } : {}) };
      const res = await predict(payload);
      setResult(res.data);
    } catch (e) {
      setError(e.response?.data?.error || "Erreur de connexion au serveur.");
    } finally {
      setLoading(false);
    }
  };

  const verdict = result?.verdict;
  const style = verdict ? (VERDICT_STYLE[verdict] || VERDICT_STYLE.Anomaly) : null;

  return (
    <div className="min-h-screen bg-slate-900 text-white">
      <header className="border-b border-slate-800 px-8 py-4">
        <h1 className="text-base font-semibold">Prédiction en temps réel</h1>
        <p className="text-xs text-slate-500">Renseignez les features d'un flux réseau pour obtenir un verdict</p>
      </header>

      <main className="px-8 py-6 max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-6">

        {/* ── Panneau gauche : features ── */}
        <div className="lg:col-span-2 space-y-5">

          {/* Présets */}
          <div className="rounded-2xl bg-slate-800/60 border border-slate-700/50 p-4">
            <p className="text-xs text-slate-400 font-medium uppercase tracking-wider mb-3">
              Scénarios prédéfinis
            </p>
            <div className="flex flex-wrap gap-2">
              {Object.entries(PRESETS).map(([key, p]) => (
                <button
                  key={key}
                  onClick={() => applyPreset(key)}
                  className="px-3 py-2 rounded-xl bg-slate-700 hover:bg-slate-600 text-sm transition text-left"
                >
                  <span className="block text-white font-medium">{p.label}</span>
                  <span className="text-xs text-slate-400">{p.desc}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Groupes de features */}
          {FEATURE_GROUPS.map((group) => (
            <div key={group.label} className="rounded-2xl bg-slate-800/60 border border-slate-700/50 p-4">
              <p className="text-xs text-slate-400 font-medium uppercase tracking-wider mb-3">
                {group.label}
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                {group.features.map((f) => (
                  <FeatureInput
                    key={f.key}
                    feature={f}
                    value={features[f.key] ?? f.default}
                    onChange={handleChange}
                  />
                ))}
              </div>
            </div>
          ))}
        </div>

        {/* ── Panneau droit : contrôles + résultat ── */}
        <div className="space-y-4">

          {/* Sélection du modèle */}
          <div className="rounded-2xl bg-slate-800/60 border border-slate-700/50 p-4">
            <p className="text-xs text-slate-400 font-medium uppercase tracking-wider mb-2">
              Modèle à utiliser
            </p>
            {runs.length === 0 ? (
              <p className="text-xs text-slate-500">Aucun modèle entraîné.</p>
            ) : (
              <select
                value={selectedRun}
                onChange={(e) => setSelectedRun(e.target.value)}
                className="w-full bg-slate-900 border border-slate-600 rounded-xl px-3 py-2.5 text-sm text-white
                           focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    #{r.id} — {r.model_type_display}
                    {r.metrics ? ` (F1: ${(r.metrics.f1_macro * 100).toFixed(1)}%)` : ""}
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Bouton prédire */}
          <button
            onClick={handlePredict}
            disabled={loading || runs.length === 0}
            className="w-full py-3.5 rounded-2xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50
                       font-semibold text-sm transition flex items-center justify-center gap-2"
          >
            {loading
              ? <><RefreshCw size={16} className="animate-spin" /> Analyse en cours…</>
              : <><Zap size={16} /> Analyser le flux</>
            }
          </button>

          {/* Erreur */}
          {error && (
            <div className="rounded-xl bg-red-500/10 border border-red-500/30 px-4 py-3 text-sm text-red-300">
              {error}
            </div>
          )}

          {/* Résultat */}
          {result && style && (
            <div className={`rounded-2xl border p-5 space-y-4 ${style.bg}`}>
              {/* Verdict principal */}
              <div className="flex items-center gap-3">
                <div className={style.color}>{style.icon}</div>
                <div>
                  <p className="text-xs text-slate-400">Verdict</p>
                  <p className={`text-xl font-bold ${style.color}`}>{result.verdict_display || verdict}</p>
                </div>
              </div>

              {/* Score de confiance */}
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-400">Confiance</span>
                  <span className="text-white font-semibold tabular-nums">
                    {(result.confidence_score * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 bg-slate-700 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      result.confidence_score >= 0.8 ? "bg-indigo-500" :
                      result.confidence_score >= 0.5 ? "bg-amber-500" : "bg-red-500"
                    }`}
                    style={{ width: `${result.confidence_score * 100}%` }}
                  />
                </div>
              </div>

              {/* Alerte */}
              {result.is_alert && (
                <div className="flex items-center gap-2 text-xs text-red-300 bg-red-500/10
                                border border-red-500/20 rounded-xl px-3 py-2">
                  <AlertTriangle size={13} />
                  Alerte de sécurité générée
                </div>
              )}

              {/* Probabilités par classe */}
              {result.raw_probabilities && Object.keys(result.raw_probabilities).length > 0 && (
                <div className="space-y-2">
                  <p className="text-xs text-slate-400 font-medium">Distribution des probabilités</p>
                  {Object.entries(result.raw_probabilities)
                    .sort(([, a], [, b]) => b - a)
                    .map(([cls, prob]) => (
                      <ProbBar key={cls} label={cls} value={prob} />
                    ))}
                </div>
              )}
            </div>
          )}

          {/* Historique résumé */}
          <div className="rounded-2xl bg-slate-800/60 border border-slate-700/50 p-4">
            <p className="text-xs text-slate-400 font-medium uppercase tracking-wider mb-2">
              Comment ça marche ?
            </p>
            <ul className="space-y-1.5 text-xs text-slate-400">
              <li className="flex items-start gap-2"><span className="text-indigo-400 mt-0.5">1.</span>Renseignez les features du flux (ou choisissez un scénario)</li>
              <li className="flex items-start gap-2"><span className="text-indigo-400 mt-0.5">2.</span>Sélectionnez un modèle entraîné</li>
              <li className="flex items-start gap-2"><span className="text-indigo-400 mt-0.5">3.</span>Le vecteur est normalisé puis soumis au modèle</li>
              <li className="flex items-start gap-2"><span className="text-indigo-400 mt-0.5">4.</span>Le verdict et les probabilités par classe sont retournés</li>
            </ul>
          </div>
        </div>
      </main>
    </div>
  );
}
