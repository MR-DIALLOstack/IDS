// src/services/api.js
import axios from "axios";

const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000/api";

const api = axios.create({
  baseURL: BASE_URL,
  headers: { "Content-Type": "application/json" },
});

// Intercepteur : ajouter le token JWT si présent
api.interceptors.request.use((config) => {
  const token = localStorage.getItem("access_token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

// Intercepteur : rafraîchir le token si expiré
api.interceptors.response.use(
  (res) => res,
  async (error) => {
    if (error.response?.status === 401) {
      const refresh = localStorage.getItem("refresh_token");
      if (refresh) {
        try {
          const { data } = await axios.post(`${BASE_URL}/token/refresh/`, { refresh });
          localStorage.setItem("access_token", data.access);
          error.config.headers.Authorization = `Bearer ${data.access}`;
          return api.request(error.config);
        } catch {
          localStorage.clear();
          window.location.href = "/login";
        }
      }
    }
    return Promise.reject(error);
  }
);

// ── Auth ──────────────────────────────────────────────────────────────
export const login = (username, password) =>
  api.post("/token/", { username, password });

// ── Training runs ─────────────────────────────────────────────────────
export const getRuns = (page = 1) => api.get(`/runs/?page=${page}`);
export const getRun = (id) => api.get(`/runs/${id}/`);
export const getStats = () => api.get("/runs/stats/");
export const startTraining = (payload) => api.post("/runs/train/", payload);
export const getPlotUrl = (runId, plotType) =>
  `${BASE_URL}/runs/${runId}/plot/${plotType}/`;

// ── Predictions ───────────────────────────────────────────────────────
export const getPredictions = (page = 1) => api.get(`/predictions/?page=${page}`);
export const predict = (payload) => api.post("/predictions/predict/", payload);
