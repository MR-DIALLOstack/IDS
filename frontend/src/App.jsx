// src/App.jsx
import { BrowserRouter, Routes, Route, Navigate, NavLink } from "react-router-dom";
import { Shield, LayoutDashboard, FlaskConical, Activity } from "lucide-react";
import Dashboard from "./pages/Dashboard";
import Results from "./pages/Results";
import Predict from "./pages/Predict";

const NAV = [
  { to: "/", icon: <LayoutDashboard size={16} />, label: "Dashboard" },
  { to: "/results", icon: <FlaskConical size={16} />, label: "Résultats" },
  { to: "/predict", icon: <Activity size={16} />, label: "Prédiction" },
];

function Layout({ children }) {
  return (
    <div className="flex min-h-screen bg-slate-900">
      {/* Sidebar */}
      <aside className="w-52 flex-shrink-0 border-r border-slate-800 flex flex-col py-5 px-3 gap-1">
        <div className="flex items-center gap-2 px-3 mb-6">
          <Shield size={18} className="text-indigo-400" />
          <span className="text-sm font-semibold text-white">IDS Hybride</span>
        </div>
        {NAV.map(({ to, icon, label }) => (
          <NavLink
            key={to} to={to} end={to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm transition
               ${isActive
                 ? "bg-indigo-600/20 text-indigo-300 border border-indigo-500/30"
                 : "text-slate-400 hover:text-white hover:bg-slate-800"
               }`
            }
          >
            {icon} {label}
          </NavLink>
        ))}
        <div className="mt-auto px-3 text-xs text-slate-600">
          UVBF · NEERELAB TECHNOLOGY<br />Licence 2024–2025
        </div>
      </aside>
      {/* Content */}
      <div className="flex-1 overflow-auto">{children}</div>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Layout><Dashboard /></Layout>} />
        <Route path="/results" element={<Layout><Results /></Layout>} />
        <Route path="/predict" element={<Layout><Predict /></Layout>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
