// src/components/ProductionPanel.js
// Live service view: health, the evidence gate, today's signals, the
// append-only track record and feature drift.  Everything comes from
// backend/data/production/daily_report.json and the ledger.
import React, { useEffect, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from 'recharts';
import apiService from '../services/api';
import './ValidityLab.css';

const pct = (v, d = 1) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(d)}%`);
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
const TONE = { ok: 'pass', warn: 'warn', block: 'fail' };

function Badge({ status }) {
  const s = TONE[status] || status;
  const label = { pass: 'OK', warn: 'Warning', fail: 'Blocked' }[s] || status;
  return <span className={`vl-badge vl-${s}`}>{label}</span>;
}

export default function ProductionPanel() {
  const [report, setReport] = useState(null);
  const [ledger, setLedger] = useState(null);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [apiKey, setApiKey] = useState('');
  const [kind, setKind] = useState('live');

  const load = async () => {
    try {
      setHealth(await apiService.getProductionHealth());
      setReport(await apiService.getProductionReport());
      try { setLedger(await apiService.getProductionLedger(kind)); } catch { setLedger(null); }
      setError(null);
    } catch (e) {
      setError(e.response?.data?.detail || 'No production run yet. Run scripts/daily_pipeline.py on the server.');
    }
  };
  useEffect(() => { load(); }, [kind]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async (retrain) => {
    setBusy(true);
    try { await apiService.runProduction(retrain, apiKey); await load(); }
    catch (e) { setError(e.response?.data?.detail || 'Run failed.'); }
    finally { setBusy(false); }
  };

  const gate = report?.gate;
  const tr = ledger?.track_record;
  return (
    <div className="validity-lab">
      <div className="vl-header">
        <div>
          <h2>Production service</h2>
          <p>Daily signals after the 15:00 Riyadh close, published only when the data pass their checks, and
            recorded in an append-only ledger that is scored against what actually happened.</p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <input type="password" placeholder="API key" value={apiKey} onChange={(e) => setApiKey(e.target.value)} />
          <button className="vl-run" disabled={busy} onClick={() => run(false)}>{busy ? 'Running…' : 'Run now'}</button>
          <button className="vl-run" disabled={busy} onClick={() => run(true)}>Retrain</button>
        </div>
      </div>
      {error && <div className="alert-error">{error}</div>}
      {health && (
        <div className="vl-meta">
          <span>Service: <Badge status={health.status} /></span>
          {health.last_run_at && <span>Last run {health.last_run_at.slice(0, 16).replace('T', ' ')} UTC</span>}
          {health.model_version && <span>Model {health.model_version}</span>}
          <span>Data: <Badge status={health.data_quality} /></span>
          <span>Drift: <Badge status={health.drift} /></span>
          <span>Jobs: {health.auth}</span>
        </div>
      )}
      {gate && (
        <section>
          <h3>Can these signals be traded?</h3>
          <div className={gate.tradable ? 'vl-callout vl-pass' : 'vl-callout vl-warn'}>
            <strong>{gate.tradable ? 'Yes, within the tested limits.' : 'Not yet.'}</strong> {gate.reason}
          </div>
          {gate.candidates && (
            <table className="vl-table">
              <thead><tr><th>Configuration</th><th>AUC</th><th>Holm-adjusted p</th><th>Net Sharpe (10 bps)</th>
                <th>Break-even cost (bps)</th></tr></thead>
              <tbody>{gate.candidates.map((c) => (
                <tr key={c.model}><td>{c.model}</td><td>{fmt(c.auc)}</td>
                  <td className={c.holm_p < 0.05 ? 'vl-sig' : ''}>{fmt(c.holm_p)}</td>
                  <td>{fmt(c.net_sharpe_10bps, 2)}</td><td>{fmt(c.breakeven_cost_bps, 1)}</td></tr>))}
              </tbody>
            </table>
          )}
        </section>
      )}
      {report?.signals && (
        <section>
          <h3>Signals for the next session (data to {report.signals.as_of})</h3>
          <table className="vl-table">
            <thead><tr><th>Rank</th><th>Ticker</th><th>P(beats market)</th><th>Signal</th><th>Action</th>
              <th>1-day return</th><th>20-day volatility</th></tr></thead>
            <tbody>{report.signals.signals.map((s) => (
              <tr key={s.ticker}><td>{s.rank}</td><td>{s.ticker}</td><td>{pct(s.prob_outperform)}</td>
                <td>{s.signal}</td><td>{s.action}</td><td>{pct(s.ret_1, 2)}</td><td>{pct(s.vol_20, 2)}</td></tr>))}
            </tbody>
          </table>
        </section>
      )}
      {report && !report.published && (
        <div className="alert-error">The latest run was blocked by data-quality checks, so no signals were published.</div>
      )}
      {report?.quality && (
        <section>
          <h3>Data checks</h3>
          <table className="vl-table">
            <thead><tr><th>Check</th><th>Result</th><th>Detail</th></tr></thead>
            <tbody>{report.quality.checks.map((c) => (
              <tr key={c.name}><td>{c.name.replace(/_/g, ' ')}</td><td><Badge status={c.status} /></td><td>{c.detail}</td></tr>))}
            </tbody>
          </table>
        </section>
      )}
      {(tr || kind === 'replay') && (
        <section>
          <h3>{kind === 'live' ? 'Live track record (ledger)' : 'Replay without look-ahead (a backtest, kept separate)'}</h3>
          <div className="dash-tabs" style={{ marginBottom: 8 }}>
            <button className={kind === 'live' ? 'active' : ''} onClick={() => setKind('live')}>Live</button>
            <button className={kind === 'replay' ? 'active' : ''} onClick={() => setKind('replay')}>Replay</button>
          </div>
          {!tr && <p className="vl-note">No replay yet. Run scripts/replay_ledger.py --start YYYY-MM-DD on the server.</p>}
          {tr && <p className="vl-note">{tr.published} signals published, {tr.scored} scored over {tr.days} sessions.
            {tr.scored ? ` Hit rate ${pct(tr.hit_rate)}, gross long-short ${fmt(tr.mean_daily_ls_bps_gross, 1)} bps a day before costs (a daily round trip costs about 20 bps).` : ' Outcomes appear the day after each signal.'}</p>}
          {tr && tr.cumulative && tr.cumulative.length > 1 && (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={tr.cumulative.map((x) => ({ date: x.date, value: x.cum_ls_return * 100 }))}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="date" /><YAxis unit="%" />
                <Tooltip formatter={(v) => `${Number(v).toFixed(2)}%`} /><ReferenceLine y={0} stroke="#64748b" />
                <Line dataKey="value" name="Cumulative long-short excess return" stroke="#2563eb" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          )}
        </section>
      )}
      {report?.drift && (
        <section>
          <h3>Feature drift since training (PSI, last 60 days)</h3>
          <table className="vl-table">
            <thead><tr><th>Feature</th><th>PSI</th><th>Level</th></tr></thead>
            <tbody>{report.drift.features.map((f) => (
              <tr key={f.feature}><td>{f.feature}</td><td>{fmt(f.psi)}</td><td>{f.level}</td></tr>))}
            </tbody>
          </table>
          <p className="vl-note">Above 0.25 is a material shift: retrain and re-run the validation study before relying on signals.</p>
        </section>
      )}
      {report?.steps && (
        <section>
          <h3>Run log</h3>
          <table className="vl-table">
            <thead><tr><th>Step</th><th>Result</th><th>Detail</th></tr></thead>
            <tbody>{report.steps.map((s, i) => (
              <tr key={i}><td>{s.step}</td><td><Badge status={s.status} /></td><td>{s.detail}</td></tr>))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}
