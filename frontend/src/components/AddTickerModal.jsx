import React, { useState } from "react";
import { hybridApi as api } from "../services/api";

export default function AddTickerModal({ open, onClose, onAdded }) {
  const [form, setForm] = useState({
    ticker: "",
    name: "",
    sector: "General",
    description: "",
    start_date: "2022-01-01",
    include_global_news: true,
    retrain_after: true,
  });
  const [apiKey, setApiKey] = useState("");
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState("");

  if (!open) return null;

  const update = (k, v) => setForm((s) => ({ ...s, [k]: v }));

  const submit = async () => {
    setSaving(true);
    setErr("");
    try {
      await api.addTicker(form, apiKey);
      onAdded?.();
      onClose?.();
    } catch (e) {
      setErr(e.response?.data?.detail || e.message || "Failed to add ticker");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div style={styles.overlay}>
      <div style={styles.modal}>
        <h3 style={{ marginTop: 0 }}>Add / Onboard Ticker</h3>

        <label style={{ display: "block", marginBottom: 12, fontSize: 13 }}>
          API key (needed when the server sets PROD_API_KEY)
          <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)}
                 style={{ display: "block", width: "100%", marginTop: 4 }} autoComplete="off" />
        </label>

        <div style={styles.grid}>
          <label>
            Ticker
            <input value={form.ticker} onChange={(e) => update("ticker", e.target.value)} />
          </label>

          <label>
            Company Name
            <input value={form.name} onChange={(e) => update("name", e.target.value)} />
          </label>

          <label>
            Sector
            <select value={form.sector} onChange={(e) => update("sector", e.target.value)}>
              {["Banking", "Insurance", "Energy", "Materials", "Telecom", "Consumer", "Healthcare", "Software", "General"].map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </label>

          <label>
            Start Date
            <input type="date" value={form.start_date} onChange={(e) => update("start_date", e.target.value)} />
          </label>
        </div>

        <label style={{ display: "block", marginTop: 12 }}>
          Description
          <input value={form.description} onChange={(e) => update("description", e.target.value)} />
        </label>

        <div style={{ marginTop: 12 }}>
          <label style={styles.checkbox}>
            <input
              type="checkbox"
              checked={form.include_global_news}
              onChange={(e) => update("include_global_news", e.target.checked)}
            />
            Include macro/global news
          </label>

          <label style={styles.checkbox}>
            <input
              type="checkbox"
              checked={form.retrain_after}
              onChange={(e) => update("retrain_after", e.target.checked)}
            />
            Retrain after onboarding
          </label>
        </div>

        {err ? <div style={styles.error}>{err}</div> : null}

        <div style={styles.actions}>
          <button onClick={onClose}>Cancel</button>
          <button onClick={submit} disabled={saving}>
            {saving ? "Submitting..." : "Add Ticker"}
          </button>
        </div>
      </div>
    </div>
  );
}

const styles = {
  overlay: {
    position: "fixed",
    inset: 0,
    background: "rgba(0,0,0,0.35)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    zIndex: 999,
  },
  modal: {
    width: 640,
    background: "#fff",
    borderRadius: 14,
    padding: 20,
    boxShadow: "0 12px 40px rgba(0,0,0,0.2)",
  },
  grid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: 12,
  },
  checkbox: {
    display: "block",
    marginBottom: 8,
  },
  actions: {
    marginTop: 18,
    display: "flex",
    justifyContent: "flex-end",
    gap: 10,
  },
  error: {
    marginTop: 10,
    padding: 10,
    background: "#fde8e8",
    color: "#9b1c1c",
    borderRadius: 8,
  },
};