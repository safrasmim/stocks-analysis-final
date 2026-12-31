// src/components/ValidityLab.js
// The "Validity Lab": every question an examiner could ask about the study,
// answered with evidence computed by backend/src/research/study.py.
import React, { useEffect, useState } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from 'recharts';
import apiService from '../services/api';
import './ValidityLab.css';

const STATUS_LABEL = { pass: 'Pass', fail: 'Fail', warn: 'Weak', open: 'Open', info: 'Info' };
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
const pct = (v) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);

function StatusBadge({ status }) {
  return <span className={`vl-badge vl-${status}`}>{STATUS_LABEL[status] || status}</span>;
}

function Questions({ questions }) {
  return (
    <div className="vl-questions">
      {questions.map((q) => (
        <div key={q.id} className={`vl-q vl-q-${q.status}`}>
          <div className="vl-q-head"><StatusBadge status={q.status} /><strong>{q.question}</strong></div>
          <p className="vl-evidence">{q.evidence}</p>
          <p className="vl-answer"><em>How the app answers it:</em> {q.how_the_app_answers}</p>
        </div>
      ))}
    </div>
  );
}

function DataAudit({ datasets }) {
  return (
    <table className="vl-table">
      <thead><tr><th>Dataset</th><th>Status</th><th>Rows</th><th>Period</th><th>Flags</th></tr></thead>
      <tbody>
        {datasets.map((d) => (
          <tr key={d.name}>
            <td>{d.name}</td><td><StatusBadge status={d.status} /></td><td>{d.rows}</td>
            <td>{d.start} to {d.end}</td>
            <td>{d.synthetic_flags.length ? d.synthetic_flags.join('; ') : 'none'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Results({ results }) {
  return (
    <div className="vl-scroll">
      <table className="vl-table">
        <thead>
          <tr>
            <th>Model : features</th><th>Accuracy (95% CI)</th><th>Bal. acc.</th><th>AUC</th><th>MCC</th>
            <th>Brier</th><th>PT p</th><th>DM p vs price logit</th><th>Net Sharpe 10 bps</th>
            <th>Break-even bps</th><th>Deflated Sharpe</th>
          </tr>
        </thead>
        <tbody>
          {results.map((r) => (
            <tr key={r.model} className={r.model.startsWith('baseline') ? 'vl-baseline' : ''}>
              <td>{r.model}</td>
              <td>{pct(r.accuracy)} ({pct(r.accuracy_ci?.lo)}–{pct(r.accuracy_ci?.hi)})</td>
              <td>{pct(r.balanced_accuracy)}</td><td>{fmt(r.auc)}</td><td>{fmt(r.mcc)}</td>
              <td>{fmt(r.brier)}</td>
              <td className={r.pesaran_timmermann?.p_value < 0.05 ? 'vl-sig' : ''}>{fmt(r.pesaran_timmermann?.p_value)}</td>
              <td className={r.dm_vs_logistic_price?.p_value < 0.05 ? 'vl-sig' : ''}>{fmt(r.dm_vs_logistic_price?.p_value)}</td>
              <td>{fmt(r.backtest_10bps?.net_sharpe, 2)}</td>
              <td>{fmt(r.breakeven_cost_bps, 1)}</td>
              <td>{fmt(r.deflated_sharpe?.dsr, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vl-note">
        PT: Pesaran-Timmermann directional test. DM: Diebold-Mariano test on log loss with Newey-West
        variance. Deflated Sharpe: probability that the Sharpe ratio beats the best of all configurations
        tried by luck (Bailey and López de Prado, 2014). Shaded rows are baselines.
      </p>
    </div>
  );
}

function CostChart({ results }) {
  const top = results.filter((r) => !r.model.startsWith('baseline')).slice(0, 4);
  if (!top.length) return null;
  const costs = top[0].cost_sweep.map((c) => c.cost_bps);
  const data = costs.map((c, i) => {
    const row = { cost: c };
    top.forEach((r) => { row[r.model] = r.cost_sweep[i]?.net_ann_return; });
    return row;
  });
  const colors = ['#2563eb', '#16a34a', '#d97706', '#9333ea'];
  return (
    <ResponsiveContainer width="100%" height={280}>
      <LineChart data={data} margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey="cost" label={{ value: 'Cost per trade (bps)', position: 'insideBottom', offset: -10 }} />
        <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
        <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} />
        <Legend verticalAlign="top" />
        <ReferenceLine y={0} stroke="#64748b" />
        {top.map((r, i) => <Line key={r.model} dataKey={r.model} stroke={colors[i]} dot={false} />)}
      </LineChart>
    </ResponsiveContainer>
  );
}

function Integrity({ integrity }) {
  const rows = Object.entries(integrity).map(([k, v]) => ({
    name: k.replace(/_/g, ' '), passed: v.passed, detail: v.meaning || '',
  }));
  return (
    <table className="vl-table">
      <thead><tr><th>Test</th><th>Result</th><th>Meaning</th></tr></thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name}><td>{r.name}</td>
            <td><StatusBadge status={r.passed ? 'pass' : 'fail'} /></td><td>{r.detail}</td></tr>
        ))}
      </tbody>
    </table>
  );
}

export default function ValidityLab() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const [running, setRunning] = useState(false);

  const load = async () => {
    try { setReport(await apiService.getResearchReport()); setError(null); }
    catch (e) { setError('No validity report yet. Run python scripts/run_validation_study.py, or press Run study.'); }
  };
  useEffect(() => { load(); }, []);

  const run = async () => {
    setRunning(true);
    try { await apiService.runResearchStudy(); await load(); }
    catch { setError('The study failed to run. Check the backend log.'); }
    finally { setRunning(false); }
  };

  return (
    <div className="validity-lab">
      <div className="vl-header">
        <div>
          <h2>Validity Lab</h2>
          <p>Leakage-safe walk-forward study. Every number here is reproducible with one command and
            is the same number reported in the thesis.</p>
        </div>
        <button className="vl-run" onClick={run} disabled={running}>{running ? 'Running…' : 'Run study'}</button>
      </div>
      {error && <div className="alert-error">{error}</div>}
      {report && (
        <>
          <div className="vl-meta">
            <span>{report.panel.rows} stock-days</span>
            <span>{report.panel.tickers.length} stocks</span>
            <span>{report.panel.start} to {report.panel.end}</span>
            <span>Target: {report.config.target}</span>
            <span>Market proxy: {report.panel.market_proxy}</span>
            <span>{report.n_trials} configurations tried</span>
          </div>
          <section><h3>What an examiner will ask</h3><Questions questions={report.examiner_questions} /></section>
          <section><h3>Out-of-sample results</h3><Results results={report.results} /></section>
          <section><h3>Net annual return as trading costs rise</h3><CostChart results={report.results} /></section>
          <section><h3>Integrity and leakage tests</h3><Integrity integrity={report.integrity} /></section>
          <section><h3>Data audit</h3><DataAudit datasets={report.data_audit} /></section>
          <section>
            <h3>Walk-forward folds</h3>
            <table className="vl-table">
              <thead><tr><th>Fold</th><th>Train</th><th>Test</th><th>Train rows</th><th>Test rows</th></tr></thead>
              <tbody>{report.folds.map((f) => (
                <tr key={f.k}><td>{f.k + 1}</td><td>{f.train[0]} to {f.train[1]}</td>
                  <td>{f.test[0]} to {f.test[1]}</td><td>{f.n_train}</td><td>{f.n_test}</td></tr>))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
}
