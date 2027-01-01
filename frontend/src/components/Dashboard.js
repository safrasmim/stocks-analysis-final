import React, { useEffect, useState } from 'react';
import apiService from '../services/api';
import PredictionPanel from './PredictionPanel';
import ModelComparison from './ModelComparison';
import NewsSignalPanel from './NewsSignalPanel';
import ValidityLab from './ValidityLab';
import ProductionPanel from './ProductionPanel';
import HybridDashboard from './HybridDashboard';
import './ValidityLab.css';
import { TICKERS as FALLBACK_TICKERS, TICKER_MAP } from '../config/constants';
import './Dashboard.css';


const Dashboard = () => {
  const [tickers,          setTickers]          = useState(FALLBACK_TICKERS);
  const [tickerMap,        setTickerMap]         = useState(TICKER_MAP);
  const [selectedTicker,   setTicker]            = useState('1120');
  const [modelMetrics,     setMetrics]           = useState(null);
  const [walkForward,      setWalkForward]       = useState(null);
  const [studyStocks,      setStudyStocks]       = useState(null);
  const [prodSignals,      setProdSignals]       = useState(null);
  const [loading,          setLoading]           = useState(true);
  const [error,            setError]             = useState(null);
  const [activeTab,        setActiveTab]         = useState('news');
  const [section,          setSection]           = useState('validity');

  useEffect(() => { fetchData(); }, []);

  const fetchData = async () => {
    try {
      setLoading(true);
      const res  = await apiService.getTickers();
      const list = Object.entries(res.tickers || {}).map(([code, info]) => ({ code, ...info }));
      if (list.length) {
        setTickers(list);
        setTickerMap(Object.fromEntries(list.map((t) => [t.code, t])));
      }
      const m = await apiService.getModelMetrics();
      setMetrics(m?.models || m?.metrics || m);
      try {
        const rep = await apiService.getResearchReport();
        const rows = rep?.results || [];
        const pick = (name) => rows.find((r) => r.model === name);
        const lp = pick('logistic:price'); const mj = pick('baseline:majority');
        if (lp && mj) setWalkForward({ acc: lp.accuracy, majority: mj.accuracy, auc: lp.auc });
        if (rep?.panel?.tickers) setStudyStocks(rep.panel.tickers.length);
      } catch { /* report not generated yet */ }
      try {
        const prod = await apiService.getProductionReport();
        if (prod?.signals?.signals?.length) setProdSignals(prod.signals);
      } catch { /* no production run yet */ }
      setError(null);
    } catch {
      setError('Live backend data not available. Showing offline fallback metadata.');
    } finally {
      setLoading(false);
    }
  };

  const info = tickerMap[selectedTicker];

  const prodList = prodSignals?.signals || [];
  const overCnt  = prodList.filter((s) => s.signal === 'overweight').length;
  const underCnt = prodList.filter((s) => s.signal === 'underweight').length;
  const SIG_CLASS = { overweight: 'bullish', underweight: 'bearish', neutral: 'neutral' };

  if (loading) return (
    <div className="loading-screen">
      <div className="spinner" />
      <p>Loading Macro-News Intelligence Dashboard…</p>
    </div>
  );

  return (
    <div className="dashboard">
      <header className="dash-header">
        <div>
          <p className="eyebrow">MSc thesis · Leakage-safe evaluation of news and macro signals on Tadawul</p>
          <h1>Stock Movement Prediction Studio</h1>
          <p className="subtext">Do financial news and macro indicators predict next-day moves? Every result here is checked for look-ahead, trading costs and multiple testing.</p>
        </div>
        <div className="ticker-selector">
          <label htmlFor="ticker-select">Target Ticker</label>
          <select id="ticker-select" value={selectedTicker} onChange={(e) => setTicker(e.target.value)}>
            {tickers.map((t) => (
              <option key={t.code} value={t.code}>
                {t.code} — {t.name}
              </option>
            ))}
          </select>
        </div>
      </header>

      <main className="dash-body">
        {error && <div className="alert-error">⚠️ {error}</div>}

        <section className="kpi-grid">
          <article className="kpi-card">
            <h4>Coverage</h4>
            <p>{studyStocks ? `${studyStocks} stocks in the study` : `${tickers.length} Saudi stocks`}</p>
          </article>
          <article className="kpi-card">
            <h4>Walk-forward accuracy (price model)</h4>
            <p>{walkForward
              ? `${(walkForward.acc * 100).toFixed(1)}% vs ${(walkForward.majority * 100).toFixed(1)}% majority`
              : 'Run the Validity Lab study'}</p>
          </article>
          <article className="kpi-card">
            <h4>Next-session signals{prodSignals?.as_of ? ` (data to ${prodSignals.as_of})` : ''}</h4>
            <p>{prodList.length
              ? `${overCnt} overweight · ${underCnt} underweight · monitor only`
              : 'Run the Production service'}</p>
          </article>
        </section>

        {prodList.length > 0 && (
          <section className="card portfolio-strip">
            <h3 className="strip-title">Ranked by the production model · chance of beating the market tomorrow · monitor only, no demonstrated edge</h3>
            <div className="strip-grid">
              {prodList.map((s) => (
                <div
                  key={s.ticker}
                  className={`strip-item ${SIG_CLASS[s.signal] || 'neutral'}`}
                  onClick={() => setTicker(s.ticker)}
                  title={tickerMap[s.ticker]?.name || s.ticker}
                  style={{ cursor: 'pointer' }}
                >
                  <span className="strip-ticker">{s.ticker}</span>
                  <span className="strip-name">{tickerMap[s.ticker]?.name || ''}</span>
                  <span className="strip-signal">{s.signal}</span>
                  <span className="strip-score">{(s.prob_outperform * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </section>
        )}

        <nav className="dash-tabs">
          <button className={section === 'validity' ? 'active' : ''} onClick={() => setSection('validity')}>Validity Lab</button>
          <button className={section === 'production' ? 'active' : ''} onClick={() => setSection('production')}>Production service</button>
          <button className={section === 'live' ? 'active' : ''} onClick={() => setSection('live')}>Live signal demo</button>
          <button className={section === 'hybrid' ? 'active' : ''} onClick={() => setSection('hybrid')}>Hybrid signal engine</button>
        </nav>

        {section === 'validity' && (
          <div className="card"><ValidityLab /></div>
        )}

        {section === 'production' && (
          <div className="card"><ProductionPanel /></div>
        )}

        {section === 'hybrid' && (
          <div className="card">
            <div className="legacy-warning">
              Heuristic signals: news first, then the latest earlier item, then price only. They are
              not validated forecasts; the Validity Lab measures whether any signal predicts.
            </div>
            <HybridDashboard />
          </div>
        )}

        {section === 'live' && <>
        {info && (
          <section className="card company-card">
            <h3>{info.name}</h3>
            <p>{info.sector} · {info.description}</p>
          </section>
        )}

        <div className="tab-nav">
          <button className={`tab-btn ${activeTab === 'news'    ? 'active' : ''}`} onClick={() => setActiveTab('news')}>📰 Live News Signal</button>
          <button className={`tab-btn ${activeTab === 'predict' ? 'active' : ''}`} onClick={() => setActiveTab('predict')}>🔮 Manual Inference</button>
        </div>

        <section className="card">
          {activeTab === 'news'
            ? <NewsSignalPanel ticker={selectedTicker} tickerInfo={info} lookbackDays={1} />
            : <PredictionPanel ticker={selectedTicker} tickerInfo={info} />
          }
        </section>

        {modelMetrics && (
          <details className="card">
            <summary style={{ cursor: 'pointer', fontWeight: 700 }}>
              Prototype scores from a random split (not out-of-sample)
            </summary>
            <div className="legacy-warning">
              These scores come from the training script's default stratified random split and raw
              next-day direction labels. A random split lets the model see days from the future of each
              test day, so these numbers are an upper bound, not an out-of-sample forecast. The Validity
              Lab reports the leakage-safe, walk-forward results used in the thesis.
            </div>
            <ModelComparison metrics={modelMetrics} />
          </details>
        )}
        </>}
      </main>

      <footer className="dash-footer">
        Designed for thesis demonstration and iterative validation against real macroeconomic signals.
      </footer>
    </div>
  );
};

export default Dashboard;
