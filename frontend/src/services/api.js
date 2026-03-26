const API_BASE = process.env.REACT_APP_API_BASE || "";

async function safeFetch(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `Request failed: ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => safeFetch("/health"),
  getTickers: () => safeFetch("/tickers"),
  getTickerStatus: () => safeFetch("/tickers/status"),
  getDashboardSummary: () => safeFetch("/dashboard/summary"),
  getModelMetrics: () => safeFetch("/models/metrics"),
  getLiveSignal: (ticker) => safeFetch(`/predict/ticker/live?ticker=${ticker}`),
  addTicker: (payload) =>
    safeFetch("/tickers/add", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};