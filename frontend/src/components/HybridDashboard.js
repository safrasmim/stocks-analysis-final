import React, { useEffect, useMemo, useState } from "react";
import { hybridApi as api } from "../services/api";
import PredictionPanel from "./HybridPredictionPanel";
import NewsSignalPanel from "./HybridNewsSignalPanel";
import AddTickerModal from "./AddTickerModal";

export default function HybridDashboard() {
  const [summary, setSummary] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [statuses, setStatuses] = useState([]);
  const [signal, setSignal] = useState(null);
  const [selectedTicker, setSelectedTicker] = useState("7010");
  const [loading, setLoading] = useState(true);
  const [signalLoading, setSignalLoading] = useState(false);
  const [error, setError] = useState("");
  const [showAdd, setShowAdd] = useState(false);

  const refreshAll = async (ticker = selectedTicker) => {
    setLoading(true);
    setError("");
    try {
      const [s, m, st] = await Promise.all([
        api.getDashboardSummary(),
        api.getModelMetrics(),
        api.getTickerStatus(),
      ]);
      setSummary(s);
      setMetrics(m);
      setStatuses(st);
      setSelectedTicker(ticker);
    } catch (e) {
      setError(e.message || "Failed loading dashboard");
    } finally {
      setLoading(false);
    }
  };

  const refreshSignal = async (ticker = selectedTicker) => {
    setSignalLoading(true);
    try {
      const data = await api.getLiveSignal(ticker);
      setSignal(data);
    } catch (e) {
      setSignal(null);
      setError(e.message || "Failed loading signal");
    } finally {
      setSignalLoading(false);
    }
  };

  useEffect(() => {
    refreshAll(selectedTicker);
  }, []);

  useEffect(() => {
    if (selectedTicker) refreshSignal(selectedTicker);
  }, [selectedTicker]);

  const activeModel = summary?.active_model || {};
  const coverage = summary?.coverage || {};
  const signalState = summary?.signal_state || {};

  const metricRows = metrics?.models || [];
  const tickerMap = useMemo(() => {
    const map = {};
    statuses.forEach((s) => {
      map[s.ticker] = s;
    });
    return map;
  }, [statuses]);

  return (
    <div style={styles.page}>
      <AddTickerModal
        open={showAdd}
        onClose={() => setShowAdd(false)}
        onAdded={() => refreshAll(selectedTicker)}
      />

      <header style={styles.header}>
        <div>
          <div style={styles.kicker}>MACRO-PRIORITIZED THESIS DASHBOARD</div>
          <h1 style={styles.title}>Tadawul Signal Studio</h1>
          <div style={styles.subtitle}>
            Macro regime first, company evidence second, OHLC fallback third.
          </div>
        </div>

        <div style={styles.headerActions}>
          <select value={selectedTicker} onChange={(e) => setSelectedTicker(e.target.value)} style={styles.select}>
            {statuses.map((s) => (
              <option key={s.ticker} value={s.ticker}>
                {s.ticker} — {s.name}
              </option>
            ))}
          </select>
          <button onClick={() => refreshSignal(selectedTicker)}>Refresh</button>
          <button onClick={() => setShowAdd(true)}>Add Ticker</button>
        </div>
      </header>

      {error ? <div style={styles.error}>{error}</div> : null}

      <div style={styles.topCards}>
        <Card
          title="Coverage"
          value={`${coverage.tickers_ready || 0}/${coverage.tickers_total || 0} ready`}
          sub={`${coverage.tickers_fallback_only || 0} fallback-only • ${coverage.tickers_no_data || 0} pending`}
        />
        <Card
          title="Active Model"
          value={`${(activeModel.name || "xgboost").toUpperCase()}-${activeModel.feature_mode || "inline"}`}
          sub={`Random-split Acc ${(100 * (activeModel.accuracy || 0)).toFixed(1)}% • not out-of-sample`}
        />
        <Card
          title="Signal State"
          value={`${signalState.live_signals_available || 0} live`}
          sub={`${signalState.fallback_signals || 0} fallback • regime ${signalState.macro_regime || "unknown"}`}
        />
      </div>

      <div style={styles.section}>
        <h3 style={styles.sectionTitle}>Portfolio Overview</h3>
        <div style={styles.tickerGrid}>
          {statuses.map((s) => (
            <TickerCard
              key={s.ticker}
              data={s}
              active={selectedTicker === s.ticker}
              onClick={() => setSelectedTicker(s.ticker)}
            />
          ))}
        </div>
      </div>

      {signal ? (
        <div style={styles.section}>
          <div style={styles.companyHeader}>
            <div>
              <div style={{ fontSize: 28, fontWeight: 700 }}>{signal.name}</div>
              <div style={{ color: "#64748b" }}>{signal.description}</div>
            </div>
          </div>
        </div>
      ) : null}

      <div style={styles.section}>
        <PredictionPanel signal={signal} loading={signalLoading || loading} onRefresh={() => refreshSignal(selectedTicker)} />
      </div>

      <div style={styles.section}>
        <NewsSignalPanel signal={signal} />
      </div>

      <details style={styles.section}>
        <summary style={{ cursor: "pointer", fontWeight: 700 }}>Prototype scores from a random split (not out-of-sample)</summary>
        <div style={{ marginTop: 12, background: "#fff", borderRadius: 14, padding: 16 }}>
          <table style={styles.table}>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>AUC</th>
              </tr>
            </thead>
            <tbody>
              {metricRows.map((m) => (
                <tr key={m.name}>
                  <td>{m.display_name || m.name}</td>
                  <td>{((m.accuracy || 0) * 100).toFixed(1)}%</td>
                  <td>{(m.precision || 0).toFixed(4)}</td>
                  <td>{(m.recall || 0).toFixed(4)}</td>
                  <td>{(m.f1 || 0).toFixed(4)}</td>
                  <td>{(m.auc || 0).toFixed(4)}</td>
                </tr>
              ))}
              {metricRows.length === 0 ? (
                <tr>
                  <td colSpan={6}>No evaluation metrics available yet.</td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

function Card({ title, value, sub }) {
  return (
    <div style={styles.card}>
      <div style={{ fontSize: 13, color: "#64748b" }}>{title}</div>
      <div style={{ fontSize: 24, fontWeight: 700 }}>{value}</div>
      <div style={{ fontSize: 13, color: "#64748b" }}>{sub}</div>
    </div>
  );
}

function TickerCard({ data, active, onClick }) {
  const statusColor = {
    ready: "#16a34a",
    ohlc_only: "#ca8a04",
    data_pending: "#6b7280",
  }[data.status] || "#6b7280";

  const statusText = {
    ready: "READY",
    ohlc_only: "OHLC ONLY",
    data_pending: "PENDING",
  }[data.status] || data.status;

  return (
    <button onClick={onClick} style={{ ...styles.tickerCard, borderColor: active ? "#2563eb" : "#e2e8f0" }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <strong>{data.ticker}</strong>
        <span style={{ color: statusColor, fontSize: 12 }}>{statusText}</span>
      </div>
      <div style={{ fontSize: 14, marginTop: 4 }}>{data.name}</div>
      <div style={{ fontSize: 12, color: "#64748b", marginTop: 4 }}>{data.sector}</div>
      <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 6 }}>{data.latest_item_date || data.reason}</div>
    </button>
  );
}

const styles = {
  page: {
    padding: 24,
    background: "#f1f5f9",
    minHeight: "100vh",
  },
  header: {
    background: "linear-gradient(90deg,#0f2f6b,#1d4ed8)",
    color: "#fff",
    borderRadius: 18,
    padding: 24,
    display: "flex",
    justifyContent: "space-between",
    gap: 20,
    alignItems: "center",
  },
  kicker: {
    fontSize: 12,
    letterSpacing: 1,
    opacity: 0.8,
  },
  title: {
    margin: "8px 0",
    fontSize: 40,
  },
  subtitle: {
    opacity: 0.95,
  },
  headerActions: {
    display: "flex",
    gap: 10,
    alignItems: "center",
  },
  select: {
    minWidth: 260,
    padding: 10,
    borderRadius: 10,
    border: "none",
  },
  topCards: {
    marginTop: 18,
    display: "grid",
    gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
    gap: 16,
  },
  card: {
    background: "#fff",
    borderRadius: 14,
    padding: 18,
    boxShadow: "0 1px 4px rgba(0,0,0,0.08)",
  },
  section: {
    marginTop: 18,
  },
  sectionTitle: {
    marginBottom: 10,
  },
  tickerGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
    gap: 12,
  },
  tickerCard: {
    background: "#fff",
    borderRadius: 12,
    padding: 14,
    border: "1px solid #e2e8f0",
    textAlign: "left",
    cursor: "pointer",
  },
  companyHeader: {
    background: "#fff",
    borderRadius: 14,
    padding: 18,
    boxShadow: "0 1px 4px rgba(0,0,0,0.08)",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
  },
  error: {
    marginTop: 16,
    padding: 12,
    background: "#fee2e2",
    borderRadius: 10,
    color: "#991b1b",
  },
};