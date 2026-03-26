import React from "react";

const colorMap = {
  BULLISH: "#16a34a",
  BEARISH: "#dc2626",
  HOLD: "#ca8a04",
  NO_DATA: "#6b7280",
};

export default function PredictionPanel({ signal, loading, onRefresh }) {
  if (loading) {
    return <div style={styles.card}>Loading signal...</div>;
  }

  if (!signal) {
    return <div style={styles.card}>No signal loaded.</div>;
  }

  const color = colorMap[signal.signal] || "#6b7280";

  return (
    <div style={styles.card}>
      <div style={styles.topRow}>
        <div>
          <div style={{ fontSize: 13, color: "#64748b" }}>Live Signal</div>
          <div style={{ fontSize: 28, fontWeight: 700, color }}>{signal.signal}</div>
          <div style={{ fontSize: 14, color: "#475569" }}>
            {signal.name} • {signal.sector}
          </div>
        </div>
        <button onClick={onRefresh}>Refresh</button>
      </div>

      <div style={styles.metricsRow}>
        <Metric label="Confidence" value={`${Math.round((signal.confidence || 0) * 100)}%`} />
        <Metric label="Score" value={Number(signal.score || 0).toFixed(3)} />
        <Metric label="Driver" value={signal.driver || "-"} />
        <Metric label="As of" value={signal.as_of || "-"} />
        <Metric label="Latest Item" value={signal.latest_item_date || "none"} />
        <Metric label="Items Used" value={signal.items_used ?? 0} />
      </div>

      <div style={{ marginTop: 12 }}>
        <div style={styles.sectionTitle}>Macro Regime</div>
        <div style={styles.infoBox}>
          <strong>{signal.macro_regime?.bias || "unknown"}</strong>{" "}
          ({Number(signal.macro_regime?.score || 0).toFixed(3)}) • events:{" "}
          {(signal.macro_regime?.events || []).length ? signal.macro_regime.events.join(", ") : "none"}
        </div>
      </div>

      {signal.fallback_active ? (
        <div style={styles.warning}>
          Fallback active: no strong fresh company evidence for this ticker. Signal used macro and/or OHLC fallback.
        </div>
      ) : null}

      <div style={{ marginTop: 12 }}>
        <div style={styles.sectionTitle}>Reason Summary</div>
        <ul style={{ marginTop: 8 }}>
          {(signal.reason_summary || []).map((r, i) => (
            <li key={i}>{r}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div style={styles.metric}>
      <div style={{ fontSize: 12, color: "#64748b" }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 600 }}>{value}</div>
    </div>
  );
}

const styles = {
  card: {
    background: "#fff",
    borderRadius: 14,
    padding: 18,
    boxShadow: "0 1px 4px rgba(0,0,0,0.08)",
  },
  topRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 12,
  },
  metricsRow: {
    marginTop: 16,
    display: "grid",
    gridTemplateColumns: "repeat(6, minmax(0, 1fr))",
    gap: 10,
  },
  metric: {
    background: "#f8fafc",
    borderRadius: 10,
    padding: 10,
  },
  sectionTitle: {
    fontSize: 15,
    fontWeight: 700,
  },
  infoBox: {
    marginTop: 8,
    background: "#f8fafc",
    padding: 12,
    borderRadius: 10,
  },
  warning: {
    marginTop: 12,
    padding: 12,
    borderRadius: 10,
    background: "#fef2f2",
    color: "#991b1b",
  },
};