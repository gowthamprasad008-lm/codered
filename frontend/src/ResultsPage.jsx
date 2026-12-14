import React, { useEffect, useState } from 'react'

const BASELINE_COLOR = '#64748b'
const TECHNOVA_COLOR = '#1d4ed8'
const STAGE_COLORS = {
  embedding: '#0ea5e9',
  vector_search: '#8b5cf6',
  rerank: '#f59e0b',
  context_processing: '#10b981',
  llm: '#1d4ed8',
  ingestion_amortised: '#94a3b8',
}

function fmtInr(v, digits = 5) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return 'not available'
  return `₹${Number(v).toFixed(digits)}`
}

function pctDelta(base, next) {
  if (!base || base === 0 || next === null || next === undefined) return 'not available'
  const pct = Math.round(((next - base) / base) * 100)
  return `${pct > 0 ? '+' : ''}${pct}%`
}

export default function ResultsPage({ onBackToChat, initialSummary = null }) {
  const [summary, setSummary] = useState(initialSummary)
  const [costView, setCostView] = useState('local') // 'local' | 'cloud'
  const [error, setError] = useState('')

  useEffect(() => {
    if (initialSummary) return
    fetch('/api/results/summary')
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error('Failed to load results summary'))))
      .then((d) => setSummary(d))
      .catch((e) => setError(e.message))
  }, [initialSummary])

  if (error) {
    return (
      <div className="results-shell">
        <header className="results-header">
          <h1>Evaluation Results</h1>
          {onBackToChat && <button className="nav-btn" onClick={onBackToChat}>← Back to Chat</button>}
        </header>
        <div className="error-banner">{error}</div>
      </div>
    )
  }

  if (!summary || summary.status === 'not_built') {
    return (
      <div className="results-shell">
        <header className="results-header">
          <h1>Evaluation Results</h1>
          {onBackToChat && <button className="nav-btn" onClick={onBackToChat}>← Back to Chat</button>}
        </header>
        <div className="results-card">Summary data is not available. Run <code>build_results_summary.py</code>.</div>
      </div>
    )
  }

  const bConv = summary.conversations?.['baseline_7b']
  const tConv = summary.conversations?.['optimised_1.5b']
  const bSingle = summary.single_turn?.['rag_baseline_top8_qwen2.5_7b']
  const tSingle = summary.single_turn?.['rag_reranker_on_qwen2.5_1.5b']

  const bConvCost = costView === 'local' ? bConv?.local_cost_per_1000_conv : bConv?.cloud_cost_per_1000_conv
  const tConvCost = costView === 'local' ? tConv?.local_cost_per_1000_conv : tConv?.cloud_cost_per_1000_conv
  const convCostDelta = pctDelta(bConvCost, tConvCost)
  const tokDelta = pctDelta(bConv?.total_tokens_per_conv, tConv?.total_tokens_per_conv)

  // Savings steps
  const steps = summary.savings_steps || []
  const maxStepCost = Math.max(1e-9, ...steps.map((s) => (costView === 'local' ? s.local_cost : s.cloud_cost) || 0))

  // Per-stage comparison
  const perStage = summary.per_stage_comparison
  const stageKeys = ['embedding', 'vector_search', 'rerank', 'context_processing', 'llm', 'ingestion_amortised']
  const maxStageTotal = Math.max(1e-9, perStage?.baseline?.local_total || 0, perStage?.technova?.local_total || 0)

  // Quality bars
  const qualityRows = [
    {
      label: 'Single-turn: Baseline (7B, top-8)',
      q: bSingle?.quality,
    },
    {
      label: 'Single-turn: 7B + Rerank (top-4)',
      q: summary.single_turn?.['rag_reranker_on_qwen2.5_7b']?.quality,
    },
    {
      label: 'Single-turn: Technova (1.5B + Rerank)',
      q: tSingle?.quality,
    },
    {
      label: 'Conversations (12 turns): Baseline (7B)',
      q: bConv?.quality,
    },
    {
      label: 'Conversations (12 turns): Technova (1.5B)',
      q: tConv?.quality,
    },
  ].filter((item) => item.q && item.q.graded > 0)

  // Utilisation SVG chart
  const curve = summary.utilisation_curve?.points || []
  const svgW = 640
  const svgH = 220
  const padL = 56
  const padR = 20
  const padT = 18
  const padB = 34
  const maxY = Math.max(
    0.05,
    ...curve.flatMap((p) => [p.baseline_local, p.technova_local, p.baseline_cloud, p.technova_cloud])
  )
  const xFor = (u) => padL + ((u - 5) / 95) * (svgW - padL - padR)
  const yFor = (val) => svgH - padB - (val / maxY) * (svgH - padT - padB)
  const poly = (key) => curve.map((p) => `${xFor(p.utilisation_pct).toFixed(1)},${yFor(p[key]).toFixed(1)}`).join(' ')

  const bBeU = summary.utilisation_curve?.baseline_break_even_util_pct
  const tBeU = summary.utilisation_curve?.technova_break_even_util_pct

  return (
    <div className="results-shell">
      <header className="results-header">
        <div>
          <h1 style={{ margin: 0, fontSize: '20px' }}>TechNova HR Assistant — Evaluation Results</h1>
          <div className="results-sub">
            <span style={{ color: BASELINE_COLOR, fontWeight: 600 }}>Baseline (7B, top-8, no rerank, cache off)</span>
            {' vs '}
            <span style={{ color: TECHNOVA_COLOR, fontWeight: 600 }}>Technova (1.5B, rerank top-4; cache off on 32 single-turn questions, on in multi-turn)</span>
            {' · Cache is measured separately in its own card · Currency: '}{summary.currency || 'INR'}
          </div>
        </div>
        {onBackToChat && <button className="nav-btn" onClick={onBackToChat}>← Back to Chat</button>}
      </header>

      {/* 1. Three Headline Cards */}
      <section className="results-grid-3">
        <div className="results-card">
          <div className="card-header-row">
            <span className="card-kicker">Cost per 1,000 conversations</span>
            <div className="mini-toggle">
              <button
                className={costView === 'local' ? 'active' : ''}
                onClick={() => setCostView('local')}
              >
                Local compute
              </button>
              <button
                className={costView === 'cloud' ? 'active' : ''}
                onClick={() => setCostView('cloud')}
              >
                Cloud (est.)
              </button>
            </div>
          </div>
          <div className="headline-pair">
            <span style={{ color: BASELINE_COLOR }}>₹{bConvCost ?? 'not available'}</span>
            <span> → </span>
            <span style={{ color: TECHNOVA_COLOR }}>₹{tConvCost ?? 'not available'}</span>
            <span className="delta-pill">{convCostDelta}</span>
          </div>
          <div className="card-meta">
            Basis: per turn / per 1,000 conversations, 4 test conversations of 3 turns ({costView === 'cloud' ? 'estimated, cloud accuracy not tested' : `at ${Math.round((summary.target_utilisation || 0.3) * 100)}% utilisation`}).
            {' '}Conv. accuracy: {bConv?.quality?.correct}/{bConv?.quality?.total} → {tConv?.quality?.correct}/{tConv?.quality?.total}.
          </div>
        </div>

        <div className="results-card">
          <div className="card-kicker">Accuracy on 32-question set</div>
          <div className="headline-pair">
            <span style={{ color: BASELINE_COLOR }}>{bSingle?.quality?.correct}/{bSingle?.quality?.total}</span>
            <span> → </span>
            <span style={{ color: TECHNOVA_COLOR }}>{tSingle?.quality?.correct}/{tSingle?.quality?.total}</span>
            <span className="delta-pill">+{tSingle?.quality?.correct - bSingle?.quality?.correct} Qs</span>
          </div>
          <div className="card-meta">
            Baseline: {bSingle?.quality?.accuracy_pct}% ({bSingle?.quality?.false_refusal} false refusals, {bSingle?.quality?.wrong_answer} wrong) ·
            Technova: {tSingle?.quality?.accuracy_pct}% ({tSingle?.quality?.false_refusal} false refusals, {tSingle?.quality?.wrong_answer} wrong).
          </div>
        </div>

        <div className="results-card">
          <div className="card-kicker">Total tokens per conversation</div>
          <div className="headline-pair">
            <span style={{ color: BASELINE_COLOR }}>{bConv?.total_tokens_per_conv ?? 'not available'}</span>
            <span> → </span>
            <span style={{ color: TECHNOVA_COLOR }}>{tConv?.total_tokens_per_conv ?? 'not available'}</span>
            <span className="delta-pill">{tokDelta}</span>
          </div>
          <div className="card-meta">
            Single-turn avg input tokens: {bSingle?.avg_input_tokens} → {tSingle?.avg_input_tokens} ({pctDelta(bSingle?.avg_input_tokens, tSingle?.avg_input_tokens)}).
          </div>
        </div>
      </section>

      {/* 2. Where the savings come from */}
      <section className="results-card">
        <h2 className="section-title">Where the savings come from</h2>
        <p className="section-note">Basis: per query, 32 single-turn questions. Fewer tokens lowers hosted-API cost; a smaller model lowers local compute cost.</p>
        <div className="steps-grid">
          <div className="steps-bars">
            {steps.map((s, i) => {
              const val = costView === 'local' ? s.local_cost : s.cloud_cost
              const barColor = i === 0 ? BASELINE_COLOR : TECHNOVA_COLOR
              return (
                <div key={s.setup} className="step-row">
                  <div className="step-label">
                    <strong>{s.step}</strong>
                    <span>
                      {fmtInr(val, 6)} ({costView === 'cloud' ? 'estimated' : 'local'}) · {s.avg_input_tokens} in tok · Acc {s.accuracy}
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${((val || 0) / maxStepCost) * 100}%`, background: barColor }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
          <div className="side-mini-cards">
            <div className="mini-stat-box">
              <div className="mini-stat-title">Semantic Cache (on repeated questions)</div>
              <div>Hits: <strong>{summary.cache_experiment?.cache_off?.cache_hits}</strong> → <strong style={{ color: TECHNOVA_COLOR }}>{summary.cache_experiment?.cache_on?.cache_hits}</strong></div>
              <div>Avg input tokens: {summary.cache_experiment?.cache_off?.avg_input_tokens} → <strong>{summary.cache_experiment?.cache_on?.avg_input_tokens}</strong></div>
              <div>Median latency: {summary.cache_experiment?.cache_off?.median_latency_ms} ms → <strong>{summary.cache_experiment?.cache_on?.median_latency_ms} ms</strong></div>
            </div>
            <div className="mini-stat-box">
              <div className="mini-stat-title">Deterministic Calculator</div>
              <div><strong>{summary.cache_experiment?.calculator_turns_per_config ?? 'not available'}</strong> of 12 conversation turns handled with <strong>0 LLM tokens</strong></div>
              <div>Accuracy on deterministic turns: <strong>{summary.cache_experiment?.calculator_turns_correct ?? 'not available'}</strong></div>
            </div>
          </div>
        </div>
      </section>

      {/* 3. Where each rupee goes */}
      <section className="results-card">
        <h2 className="section-title">Where each rupee goes</h2>
        <p className="section-note">
          Basis: per turn / per 1,000 conversations, 4 test conversations of 3 turns (local compute with machine &amp; electricity allocation included).
        </p>
        {['baseline', 'technova'].map((key) => {
          const item = perStage?.[key]
          if (!item) return null
          return (
            <div key={key} style={{ marginBottom: '14px' }}>
              <div className="step-label">
                <strong style={{ color: key === 'baseline' ? BASELINE_COLOR : TECHNOVA_COLOR }}>
                  {key === 'baseline' ? 'Baseline' : 'Technova'}
                </strong>
                <span>Total: <strong>{fmtInr(item.local_total, 6)}</strong> / turn</span>
              </div>
              <div className="stacked-bar">
                {stageKeys.map((sk) => {
                  const v = item.local_per_stage?.[sk] || 0
                  const w = (v / maxStageTotal) * 100
                  if (w <= 0) return null
                  return (
                    <div
                      key={sk}
                      title={`${sk}: ${fmtInr(v, 6)}`}
                      style={{ width: `${w}%`, background: STAGE_COLORS[sk], height: '22px' }}
                    />
                  )
                })}
              </div>
            </div>
          )
        })}
        <div className="rupee-legend-grid">
          <div className="legend-row" style={{ alignContent: 'flex-start' }}>
            {stageKeys.map((sk) => (
              <span key={sk} className="legend-item">
                <span className="legend-dot" style={{ background: STAGE_COLORS[sk] }} />
                {sk}
              </span>
            ))}
          </div>
          <table className="details-table mini-stage-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Baseline</th>
                <th>Technova</th>
              </tr>
            </thead>
            <tbody>
              {stageKeys.map((sk) => (
                <tr key={sk}>
                  <td>{sk}</td>
                  <td>{fmtInr(perStage?.baseline?.local_per_stage?.[sk], 6)}</td>
                  <td>{fmtInr(perStage?.technova?.local_per_stage?.[sk], 6)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="section-note" style={{ marginTop: '10px', marginBottom: 0 }}>
          Baseline embedding is slower because the 7B model evicts the embedding model from GPU memory on this 6 GB card.
        </p>
      </section>

      {/* 4. Quality */}
      <section className="results-card">
        <h2 className="section-title">Quality</h2>
        <p className="section-note">32-question internal set, AI-assisted grading</p>
        {qualityRows.map(({ label, q }) => {
          const tot = q.total || 1
          const cPct = (q.correct / tot) * 100
          const frPct = (q.false_refusal / tot) * 100
          const waPct = (q.wrong_answer / tot) * 100
          return (
            <div key={label} style={{ marginBottom: '10px' }}>
              <div className="step-label">
                <span>{label}</span>
                <span>
                  <strong>{q.correct}/{q.total}</strong> correct ({q.wrong_answer} wrong, {q.false_refusal} refused wrongly)
                </span>
              </div>
              <div className="stacked-bar">
                <div style={{ width: `${cPct}%`, background: '#16a34a', height: '18px' }} title={`Correct: ${q.correct}`} />
                <div style={{ width: `${frPct}%`, background: '#f59e0b', height: '18px' }} title={`Refused wrongly: ${q.false_refusal}`} />
                <div style={{ width: `${waPct}%`, background: '#dc2626', height: '18px' }} title={`Wrong answer: ${q.wrong_answer}`} />
              </div>
            </div>
          )
        })}
        <div className="legend-row">
          <span className="legend-item"><span className="legend-dot" style={{ background: '#16a34a' }} />Correct</span>
          <span className="legend-item"><span className="legend-dot" style={{ background: '#f59e0b' }} />Refused wrongly</span>
          <span className="legend-item"><span className="legend-dot" style={{ background: '#dc2626' }} />Wrong answer</span>
        </div>
        <p className="section-note" style={{ marginTop: '10px', marginBottom: 0 }}>
          32-question internal test set; grades AI-drafted; human review: {summary.review_note || 'planned'}
        </p>
      </section>

      {/* 5. When does running locally pay off? */}
      <section className="results-card">
        <h2 className="section-title">When does running locally pay off?</h2>
        <p className="section-note">
          Basis: per query, 32 single-turn questions. Cost per query (INR) vs machine utilisation. Break-even vs cloud (estimated):
          {' '}Baseline = <strong>{bBeU ?? 'not available'}%</strong> | Technova = <strong>{tBeU ?? 'not available'}%</strong>.
        </p>
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="util-svg">
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const y = padT + f * (svgH - padT - padB)
            const val = maxY * (1 - f)
            return (
              <g key={f}>
                <line x1={padL} y1={y} x2={svgW - padR} y2={y} stroke="#e2e8f0" strokeWidth="1" />
                <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                  ₹{val.toFixed(3)}
                </text>
              </g>
            )
          })}
          {curve.map((p) => (
            <text key={p.utilisation_pct} x={xFor(p.utilisation_pct)} y={svgH - 10} textAnchor="middle" fontSize="10" fill="#64748b">
              {p.utilisation_pct}%
            </text>
          ))}
          <polyline fill="none" stroke={BASELINE_COLOR} strokeWidth="2.5" points={poly('baseline_local')} />
          <polyline fill="none" stroke={TECHNOVA_COLOR} strokeWidth="2.5" points={poly('technova_local')} />
          <polyline fill="none" stroke={BASELINE_COLOR} strokeWidth="1.5" strokeDasharray="5,4" points={poly('baseline_cloud')} />
          <polyline fill="none" stroke={TECHNOVA_COLOR} strokeWidth="1.5" strokeDasharray="5,4" points={poly('technova_cloud')} />
          {bBeU && (
            <circle cx={xFor(bBeU)} cy={yFor(curve[0]?.baseline_cloud || 0)} r="4" fill={BASELINE_COLOR} />
          )}
          {tBeU && (
            <circle cx={xFor(tBeU)} cy={yFor(curve[0]?.technova_cloud || 0)} r="4" fill={TECHNOVA_COLOR} />
          )}
        </svg>
        <div className="legend-row">
          <span className="legend-item"><span className="legend-dot" style={{ background: BASELINE_COLOR }} />Baseline local</span>
          <span className="legend-item"><span className="legend-dot" style={{ background: TECHNOVA_COLOR }} />Technova local</span>
          <span className="legend-item">Dashed grey = cloud cost (Baseline); dashed blue = cloud cost (Technova), estimated</span>
        </div>
      </section>

      {/* 6. Collapsed Limitations and next steps + Collapsed Assumptions */}
      <section className="results-card">
        <details>
          <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Limitations and next steps</summary>
          <ul className="limitation-list" style={{ marginTop: '8px' }}>
            {(summary.known_limitations || []).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </details>

        <details style={{ marginTop: '12px' }}>
          <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Assumptions</summary>
          <ul className="limitation-list" style={{ marginTop: '8px' }}>
            {(summary.assumptions || []).map((a, idx) => (
              <li key={idx}>{a}</li>
            ))}
          </ul>
        </details>
      </section>

      {/* 7. Collapsed More Details */}
      <section className="results-card">
        <details>
          <summary style={{ cursor: 'pointer', fontWeight: 600 }}>More details (per-setup tables)</summary>
          <div style={{ overflowX: 'auto', marginTop: '10px' }}>
            <table className="details-table">
              <thead>
                <tr>
                  <th>Setup</th>
                  <th>Avg In Tok</th>
                  <th>Median ms</th>
                  <th>Local (INR)</th>
                  <th>Cloud Est. (INR)</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(summary.single_turn || {}).map(([name, s]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td>{s.avg_input_tokens}</td>
                    <td>{s.median_latency_ms}</td>
                    <td>{fmtInr(s.local_cost_per_query, 6)}</td>
                    <td>{fmtInr(s.cloud_cost_per_query, 6)}</td>
                    <td>{s.quality?.correct}/{s.quality?.total}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>
    </div>
  )
}
