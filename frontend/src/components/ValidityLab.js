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
            <th>Brier</th><th>PT p</th><th>Clustered p</th><th>DM p vs price logit</th><th>Net Sharpe 10 bps</th>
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
              <td className={r.directional_clustered?.p_value < 0.05 ? 'vl-sig' : ''}>{fmt(r.directional_clustered?.p_value)}</td>
              <td className={r.dm_vs_logistic_price?.p_value < 0.05 ? 'vl-sig' : ''}>{fmt(r.dm_vs_logistic_price?.p_value)}</td>
              <td>{fmt(r.backtest_10bps?.net_sharpe, 2)}</td>
              <td>{fmt(r.breakeven_cost_bps, 1)}</td>
              <td>{fmt(r.deflated_sharpe?.dsr, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vl-note">
        PT: Pesaran-Timmermann directional test, which treats stock-days as independent. Clustered: the same
        test averaged within each date with a Newey-West error, robust to stocks moving together; it is the
        test used for conclusions. DM: Diebold-Mariano test on log loss with Newey-West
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

function Robustness({ rb }) {
  if (!rb) return null;
  return (
    <>
      <h4>Sensitivity to design choices (price-only logistic regression)</h4>
      <table className="vl-table">
        <thead><tr><th>Dead zone</th><th>Embargo (days)</th><th>Folds</th><th>Test rows</th><th>Accuracy</th>
          <th>Majority rate</th><th>AUC</th><th>Clustered p</th></tr></thead>
        <tbody>{rb.sensitivity.map((x, i) => (
          <tr key={i}><td>{pct(x.dead_zone)}</td><td>{x.embargo}</td><td>{x.folds}</td><td>{x.n_test}</td>
            <td>{pct(x.accuracy)}</td><td>{pct(x.majority_rate)}</td><td>{fmt(x.auc)}</td>
            <td className={x.pt_p < 0.05 ? 'vl-sig' : ''}>{fmt(x.pt_p)}</td></tr>))}
        </tbody>
      </table>
      <h4>Statistical power: could a real signal be detected?</h4>
      <p className="vl-note">A synthetic signal with a set correlation to the forward excess return is added to the
        real price panel; the detection rate is the share of simulations in which the clustered test is significant
        at 5%. The zero row is the false-positive rate.</p>
      <table className="vl-table">
        <thead><tr><th>Signal correlation</th><th>Detection rate</th><th>Mean accuracy</th><th>Mean AUC</th></tr></thead>
        <tbody>{rb.power.map((x) => (
          <tr key={x.signal_correlation}><td>{fmt(x.signal_correlation, 2)}</td><td>{pct(x.detection_rate)}</td>
            <td>{pct(x.mean_accuracy)}</td><td>{fmt(x.mean_auc)}</td></tr>))}
        </tbody>
      </table>
      <h4>Positive control for the news path</h4>
      <p className="vl-note">Synthetic news is fed through the real alignment and features. When its tone carries
        no information the model must gain nothing; when tone matches the next-day move more often than chance,
        the pipeline should find it. A null result on real news only means something if both hold.</p>
      {rb.news_positive_control && (
        <table className="vl-table">
          <thead><tr><th>Tone matches next-day move</th><th>Stock-days with news</th><th>AUC price</th>
            <th>AUC price + news</th><th>Gain</th><th>Clustered p</th></tr></thead>
          <tbody>{rb.news_positive_control.map((x) => (
            <tr key={x.tone_accuracy}><td>{pct(x.tone_accuracy)}</td><td>{pct(x.coverage)}</td>
              <td>{fmt(x.auc_price)}</td><td>{fmt(x['auc_price+news'])}</td><td>{fmt(x.auc_gain)}</td>
              <td className={x.clustered_p < 0.05 ? 'vl-sig' : ''}>{fmt(x.clustered_p)}</td></tr>))}
          </tbody>
        </table>
      )}
      {rb.multiple_testing && (<>
        <h4>Correction for trying many configurations</h4>
        <table className="vl-table">
          <thead><tr><th>Configuration</th><th>Raw p</th><th>Holm p</th><th>Benjamini-Hochberg p</th></tr></thead>
          <tbody>{rb.multiple_testing.rows.map((x) => (
            <tr key={x.model}><td>{x.model}</td><td>{fmt(x.p_raw)}</td>
              <td className={x.significant_holm ? 'vl-sig' : ''}>{fmt(x.p_holm)}</td><td>{fmt(x.p_bh)}</td></tr>))}
          </tbody>
        </table>
      </>)}
      {rb.horizons && (<>
        <h4>Other horizons (embargo equal to the horizon)</h4>
        <table className="vl-table">
          <thead><tr><th>Horizon</th><th>Logistic AUC</th><th>Clustered p</th><th>Reversal AUC</th>
            <th>Reversal clustered p</th><th>Reversal gross edge per trade (bps)</th></tr></thead>
          <tbody>{rb.horizons.map((x) => (
            <tr key={x.horizon_days}><td>{x.horizon_days} day{x.horizon_days > 1 ? 's' : ''}</td>
              <td>{fmt(x.logistic_auc)}</td><td>{fmt(x.logistic_clustered_p)}</td><td>{fmt(x.reversal_auc)}</td>
              <td className={x.reversal_clustered_p < 0.05 ? 'vl-sig' : ''}>{fmt(x.reversal_clustered_p)}</td>
              <td>{fmt(x.reversal_edge_bps_per_trade, 1)}</td></tr>))}
          </tbody>
        </table>
        <p className="vl-note">A round trip at 10 bps per side costs 20 bps, so a gross edge below that does not survive costs.</p>
      </>)}
      {rb.calibration && Object.entries(rb.calibration).map(([k, c]) => c.ece !== null && (
        <p className="vl-note" key={k}>Calibration of {k}: expected calibration error {fmt(c.ece)}; predicted
          probabilities span {fmt(c.prediction_range)}.</p>))}
      <h4>Feature importance for {rb.importance_model} (drop in AUC when a feature is shuffled)</h4>
      <table className="vl-table">
        <thead><tr><th>Feature</th><th>Mean AUC drop</th><th>SD across folds</th><th>Positive in folds</th></tr></thead>
        <tbody>{rb.importance.features.map((x) => (
          <tr key={x.feature}><td>{x.feature}</td><td>{fmt(x.mean_auc_drop, 4)}</td><td>{fmt(x.sd, 4)}</td>
            <td>{x.positive_in_folds} of {rb.importance.n_folds}</td></tr>))}
        </tbody>
      </table>
      <p className="vl-note">Rank stability across folds (Spearman): {fmt(rb.importance.rank_stability_spearman, 2)}.
        Values near zero mean no feature is reliably important.</p>
    </>
  );
}

const WINDOW_LABEL = {
  pre: 'Five days before (-5 to -1)', day0: 'Day the item became public (0)',
  next: 'Next day (+1), the forecast target', drift: 'Days +2 to +5',
};

function EventStudy({ es }) {
  if (!es) {
    return <p className="vl-note">Runs when real news or announcements are supplied (Mubasher or GDELT).</p>;
  }
  if (!es.n_events) return <p className="vl-note">No events could be matched to trading days.</p>;
  const rows = es.table;
  const path = es.caar_path || {};
  const days = (path.all || []).map((x) => x.day);
  const data = days.map((d, i) => {
    const row = { day: d };
    Object.entries(path).forEach(([k, v]) => { row[k] = v[i] ? v[i].caar * 100 : null; });
    return row;
  });
  const colors = { all: '#2563eb', tone_positive: '#16a34a', tone_negative: '#dc2626' };
  return (
    <>
      <p className="vl-note">Market-model abnormal returns around {es.n_events} stock-day events, with day 0 set by
        the same 15:00 Riyadh rule as the forecasting study. p-values average events that share a date.</p>
      <table className="vl-table">
        <thead><tr><th>Events</th><th>n</th>{Object.keys(WINDOW_LABEL).map((w) => <th key={w}>{WINDOW_LABEL[w]}</th>)}</tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.group}><td>{r.group.replace('evt_', '').replace('_', ' ')}</td><td>{r.n_events}</td>
            {Object.keys(WINDOW_LABEL).map((w) => {
              const c = r[`${w}_date_clustered`] || {};
              return <td key={w} className={c.p < 0.05 ? 'vl-sig' : ''}>
                {c.mean === null || c.mean === undefined ? '—' : `${(c.mean * 100).toFixed(2)}%`} (p {fmt(c.p)})</td>;
            })}</tr>))}
        </tbody>
      </table>
      {data.length > 0 && (
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="day" label={{ value: 'Trading days from the item', position: 'insideBottom', offset: -2 }} />
            <YAxis unit="%" />
            <Tooltip formatter={(v) => `${Number(v).toFixed(2)}%`} />
            <Legend />
            <ReferenceLine x={0} stroke="#64748b" />
            <ReferenceLine y={0} stroke="#64748b" />
            {Object.keys(path).map((k) => (
              <Line key={k} dataKey={k} name={k.replace('_', ' ')} stroke={colors[k]} dot={false} strokeWidth={2} />))}
          </LineChart>
        </ResponsiveContainer>
      )}
      {es.tone_spread_next_day && (
        <p className="vl-note">Next-day return of positive minus negative items:{' '}
          {(es.tone_spread_next_day.next_day_positive_minus_negative * 100).toFixed(2)}% (p {fmt(es.tone_spread_next_day.p)}).</p>
      )}
    </>
  );
}


const pv = (p) => (p === null || p === undefined ? '—' : p < 0.001 ? '< 0.001' : Number(p).toFixed(3));

function Headline({ report }) {
  const rows = report.results || [];
  const pick = (m) => rows.find((r) => r.model === m);
  const mj = pick('baseline:majority');
  const lp = pick('logistic:price');
  const rv = pick('baseline:reversal');
  const learned = rows.filter((r) => !r.model.startsWith('baseline'));
  const best = learned.reduce((a, b) => ((b.auc || 0) > (a?.auc || 0) ? b : a), null);
  const mt = report.robustness?.multiple_testing?.rows || [];
  const sigLearned = mt.filter((r) => !r.model.startsWith('baseline') && r.p_holm < 0.05);
  const newsRows = rows.filter((r) => /\+(news|finbert)$/.test(r.model) && r.model.startsWith('logistic'));
  const nr = report.news_reaction;
  const all = nr?.visibility?.[0];
  const res = nr?.visibility?.find((v) => v.group === 'results');
  return (
    <div className="vl-headline">
      <h3>What the study finds</h3>
      <ul>
        {mj && best && <li>No learned model beats always predicting the majority direction: best AUC {fmt(best.auc)} ({best.model}),
          accuracy {pct(best.accuracy)} against {pct(mj.accuracy)}; {sigLearned.length ? `${sigLearned.length} survive` : 'none survives'} the Holm correction.</li>}
        {lp && newsRows.length > 0 && <li>News does not help predict the next day: adding it to prices changes the AUC by at most{' '}
          {fmt(Math.max(...newsRows.map((r) => Math.abs((r.auc || 0) - (lp.auc || 0)))))}, with either a word list or FinBERT.</li>}
        {all && <li>News is priced on the day it lands: the move on a news day is {fmt(all.move_z.event_mean / all.move_z.control_mean, 2)}x that of a quiet day
          {res ? `, ${fmt(res.move_z.event_mean / res.move_z.control_mean, 2)}x for results announcements` : ''} (p {pv(all.move_z.p)}).</li>}
        {rv && <li>Short-term reversal is the only pattern that survives the correction, but it earns {fmt(rv.breakeven_cost_bps, 1)} bps a trade before costs,
          so it cannot be traded.</li>}
      </ul>
    </div>
  );
}

const VIS_COLS = [['move_z', 'Move size (volatility units)'], ['gap_z', 'Opening jump'],
  ['rng_ratio', 'Range vs median'], ['log_vol_ratio', 'Volume vs median']];

function NewsReaction({ nr }) {
  if (!nr) return <p className="vl-note">Runs when real news or announcements are supplied.</p>;
  if (nr.skipped) return <p className="vl-note">Skipped: {nr.skipped}</p>;
  const cell = (c, key) => {
    if (!c) return '—';
    const f = key === 'log_vol_ratio' ? (v) => `${Math.exp(v).toFixed(2)}x` : (v) => Number(v).toFixed(2);
    return `${f(c.event_mean)} vs ${f(c.control_mean)} (p ${pv(c.p)})`;
  };
  const dirCols = [['days_-5_to_-1', 'Days −5 to −1'], ['open_gap', 'Opening jump'], ['reaction_day', 'Reaction day'],
    ['next_day', 'Next day'], ['days_+2_to_+5', 'Days +2 to +5']];
  return (
    <>
      <p className="vl-note">Each news day is compared with quiet days of the same date (no item for that stock within three
        trading days); p-values use one news-minus-quiet difference per date. {nr.n_events} news days,{' '}
        {nr.n_control_days} quiet days.</p>
      <div className="vl-scroll">
        <table className="vl-table">
          <thead><tr><th>News day</th><th>n</th>{VIS_COLS.map(([k, l]) => <th key={k}>{l}</th>)}</tr></thead>
          <tbody>{(nr.visibility || []).map((r) => (
            <tr key={r.group}><td>{r.group.replace('timing: ', '').replace('_', ' ')}</td><td>{r.n}</td>
              {VIS_COLS.map(([k]) => <td key={k} className={r[k]?.p < 0.05 ? 'vl-sig' : ''}>{cell(r[k], k)}</td>)}</tr>))}
          </tbody>
        </table>
      </div>
      <h4>Results announcements by profit direction</h4>
      {nr.direction?.length ? (
        <div className="vl-scroll">
          <table className="vl-table">
            <thead><tr><th>Profit</th><th>n</th>{dirCols.map(([k, l]) => <th key={k}>{l}</th>)}</tr></thead>
            <tbody>{nr.direction.map((r) => (
              <tr key={r.group}><td>{r.group}</td><td>{r.n}</td>
                {dirCols.map(([k]) => <td key={k} className={r[k]?.p < 0.05 ? 'vl-sig' : ''}>
                  {r[k]?.mean === null || r[k]?.mean === undefined ? '—' : `${(r[k].mean * 100).toFixed(2)}%`} (p {pv(r[k]?.p)})</td>)}</tr>))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="vl-note">The profit change was found in {nr.results_with_profit_direction} of {nr.results_events} results
          announcements. The news feed carries titles only; the full announcement text is needed for this test.</p>
      )}
    </>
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
            {report.data_sources && Object.values(report.data_sources).map((d) => <span key={d}>{d}</span>)}
          </div>
          <Headline report={report} />
          <section><h3>What an examiner will ask</h3><Questions questions={report.examiner_questions} /></section>
          <section><h3>Out-of-sample results</h3><Results results={report.results} /></section>
          <section><h3>Net annual return as trading costs rise</h3><CostChart results={report.results} /></section>
          <section><h3>Robustness, power and feature importance</h3><Robustness rb={report.robustness} /></section>
          <section><h3>Is news priced on the day it lands?</h3><NewsReaction nr={report.news_reaction} /></section>
          <section><h3>Announcement event study</h3><EventStudy es={report.event_study} /></section>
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
