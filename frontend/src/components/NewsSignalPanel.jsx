import React from "react";

export default function NewsSignalPanel({ signal }) {
  const evidence = signal?.evidence || [];
  const ohlc = signal?.ohlc_context || {};

  return (
    <div style={styles.wrap}>
      <div style={styles.col}>
        <h3 style={styles.h3}>Company Evidence</h3>
        {evidence.length === 0 ? (
          <div style={styles.empty}>No recent company news or announcements available.</div>
        ) : (
          evidence.map((item, idx) => (
            <div key={idx} style={styles.item}>
              <div style={styles.meta}>
                <span>{item.type}</span>
                <span>{item.date || "-"}</span>
              </div>
              <div>{item.title}</div>
            </div>
          ))
        )}
      </div>

      <div style={styles.col}>
        <h3 style={styles.h3}>Market Context</h3>
        <div style={styles.item}>As of: {ohlc.as_of || "-"}</div>
        <div style={styles.item}>Close: {ohlc.close ?? "-"}</div>
        <div style={styles.item}>1D Return: {Number(ohlc.return_1d || 0).toFixed(4)}</div>
        <div style={styles.item}>5D Return: {Number(ohlc.return_5d || 0).toFixed(4)}</div>
        <div style={styles.item}>Volatility: {Number(ohlc.volatility || 0).toFixed(4)}</div>
        <div style={styles.item}>Trend Score: {Number(ohlc.trend_score || 0).toFixed(4)}</div>
        <div style={styles.item}>Used as fallback: {ohlc.used_as_fallback ? "Yes" : "No"}</div>
      </div>
    </div>
  );
}

const styles = {
  wrap: {
    display: "grid",
    gridTemplateColumns: "1.5fr 1fr",
    gap: 16,
  },
  col: {
    background: "#fff",
    borderRadius: 14,
    padding: 18,
    boxShadow: "0 1px 4px rgba(0,0,0,0.08)",
  },
  h3: {
    marginTop: 0,
  },
  item: {
    background: "#f8fafc",
    borderRadius: 10,
    padding: 12,
    marginBottom: 10,
  },
  meta: {
    display: "flex",
    justifyContent: "space-between",
    fontSize: 12,
    color: "#64748b",
    marginBottom: 6,
  },
  empty: {
    color: "#64748b",
  },
};