import React, { useEffect, useRef, useState } from 'react'

const SAMPLE_PROMPTS = [
  'What is the maximum hotel reimbursement per night?',
  'What is the reimbursement submission deadline?',
  'I travelled to Hyderabad for 3 days with ₹700 local transport. What is my eligible reimbursement?',
  'Does TechNova reimburse international business class flights?',
]

export default function App() {
  const [sessions, setSessions] = useState([])
  const [activeSessionId, setActiveSessionId] = useState(null)
  const [messages, setMessages] = useState([])
  const [facts, setFacts] = useState({})
  const [mode, setMode] = useState('optimized')
  const [roleFilter, setRoleFilter] = useState('full-time')
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState(null)
  const [lastMetrics, setLastMetrics] = useState(null)
  const [cacheStats, setCacheStats] = useState({ entries: 0, total_hits: 0 })
  const [evalResults, setEvalResults] = useState(null)

  const messagesEndRef = useRef(null)

  useEffect(() => {
    fetchHealth()
    fetchSessions()
    fetchCacheStats()
    fetchEvalResults()
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function fetchHealth() {
    try {
      const res = await fetch('/api/health')
      if (res.ok) {
        const data = await res.json()
        setHealth(data)
      }
    } catch {
      setHealth({ status: 'unreachable', ollama: { ok: false } })
    }
  }

  async function fetchSessions() {
    try {
      const res = await fetch('/api/sessions')
      if (res.ok) {
        const data = await res.json()
        setSessions(data)
      }
    } catch {
      // ignore initial load errors
    }
  }

  async function fetchCacheStats() {
    try {
      const res = await fetch('/api/cache/stats')
      if (res.ok) {
        setCacheStats(await res.json())
      }
    } catch {
      // ignore
    }
  }

  async function fetchEvalResults() {
    try {
      const res = await fetch('/api/eval/results')
      if (res.ok) {
        setEvalResults(await res.json())
      }
    } catch {
      // ignore
    }
  }

  async function loadSession(sessionId) {
    setError('')
    try {
      const res = await fetch(`/api/sessions/${sessionId}`)
      if (!res.ok) return
      const data = await res.json()
      setActiveSessionId(sessionId)
      setMessages(data.messages || [])
      setFacts(data.session?.facts || {})
      const lastAssistant = [...(data.messages || [])]
        .reverse()
        .find((m) => m.role === 'assistant' && m.metrics && Object.keys(m.metrics).length > 0)
      setLastMetrics(lastAssistant ? lastAssistant.metrics : null)
    } catch {
      setError('Failed to load conversation history.')
    }
  }

  async function handleNewChat() {
    setError('')
    setActiveSessionId(null)
    setMessages([])
    setFacts({})
    setLastMetrics(null)
  }

  async function handleDeleteSession(e, sessionId) {
    e.stopPropagation()
    try {
      await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' })
      if (activeSessionId === sessionId) {
        handleNewChat()
      }
      fetchSessions()
    } catch {
      setError('Failed to delete session.')
    }
  }

  async function handleClearAllSessions() {
    if (!window.confirm('Clear all saved conversations? Policy documents and FAISS index will be preserved.')) {
      return
    }
    try {
      await fetch('/api/sessions/clear', { method: 'POST' })
      handleNewChat()
      fetchSessions()
    } catch {
      setError('Failed to clear conversation history.')
    }
  }

  async function handleClearCache() {
    try {
      await fetch('/api/cache/clear', { method: 'POST' })
      fetchCacheStats()
    } catch {
      setError('Failed to clear semantic cache.')
    }
  }

  async function sendMessage(textToSend) {
    const trimmed = (textToSend ?? input).trim()
    if (!trimmed || loading) return

    setError('')
    setInput('')
    const optimisticUser = {
      id: `tmp-${Date.now()}`,
      role: 'user',
      content: trimmed,
      citations: [],
    }
    setMessages((prev) => [...prev, optimisticUser])
    setLoading(true)

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: activeSessionId,
          message: trimmed,
          mode,
          role: roleFilter,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Backend request failed')
      }

      setActiveSessionId(data.session_id)
      setFacts(data.facts || {})
      setLastMetrics(data.metrics || null)

      const assistantMsg = {
        id: `ast-${Date.now()}`,
        role: 'assistant',
        content: data.reply,
        citations: data.citations || [],
        metrics: data.metrics || {},
      }
      setMessages((prev) => [...prev, assistantMsg])
      fetchSessions()
      fetchCacheStats()
    } catch (err) {
      setError(err.message || 'Unable to reach HR Assistant backend.')
    } finally {
      setLoading(false)
    }
  }

  function handleSubmit(e) {
    e.preventDefault()
    sendMessage()
  }

  const ollamaReady = health?.ollama?.ok

  return (
    <div className="layout">
      {/* Left Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <h1 className="brand">HR Assistant</h1>
          <p className="brand-sub">TechNova Reimbursement Policy</p>
          <button className="new-chat-btn" onClick={handleNewChat}>
            + New Conversation
          </button>
        </div>
        <div className="session-list">
          {sessions.length === 0 ? (
            <div className="session-empty">No conversations yet.</div>
          ) : (
            sessions.map((s) => (
              <div
                key={s.id}
                className={`session-item ${s.id === activeSessionId ? 'active' : ''}`}
                onClick={() => loadSession(s.id)}
              >
                <span className="session-title" title={s.title}>
                  {s.title}
                </span>
                <button
                  className="session-del"
                  title="Delete conversation"
                  onClick={(e) => handleDeleteSession(e, s.id)}
                >
                  ×
                </button>
              </div>
            ))
          )}
        </div>
        {sessions.length > 0 && (
          <div className="sidebar-footer">
            <button className="clear-history-btn" onClick={handleClearAllSessions}>
              Clear History
            </button>
          </div>
        )}
      </aside>

      {/* Main Chat Area */}
      <main className="chat-main">
        <header className="chat-header">
          <div className="chat-header-title">Employee Reimbursement Chat</div>
          <span className={`status-pill ${ollamaReady ? 'ok' : 'err'}`}>
            {ollamaReady
              ? `Local Model: ${health?.models?.llm || 'qwen2.5:1.5b'}`
              : 'Ollama Offline / Connecting'}
          </span>
        </header>

        <div className="messages-container">
          {messages.length === 0 ? (
            <div className="welcome-box">
              <h2>TechNova HR Reimbursement Assistant</h2>
              <p>
                Ask about hotel, meal, or local transport limits, submission deadlines,
                receipt rules, or calculate your trip reimbursement.
              </p>
              <div className="sample-prompts">
                {SAMPLE_PROMPTS.map((q) => (
                  <button key={q} className="sample-btn" onClick={() => sendMessage(q)}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div key={m.id} className={`msg-row ${m.role}`}>
                <div className="msg-label">
                  {m.role === 'user' ? 'Employee' : 'HR Assistant'}
                </div>
                <div className="msg-bubble">{m.content}</div>
                {m.role === 'assistant' && m.citations && m.citations.length > 0 && (
                  <div className="citations-box">
                    {m.citations.map((c, idx) => (
                      <span key={idx} className="citation-chip">
                        <strong>{c.policy_id}</strong> · {c.section}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))
          )}
          {loading && (
            <div className="msg-row assistant">
              <div className="msg-label">HR Assistant</div>
              <div className="msg-bubble">Retrieving policy & generating response...</div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {error && <div className="error-banner">{error}</div>}

        <form className="chat-input-area" onSubmit={handleSubmit}>
          <input
            className="chat-input"
            type="text"
            placeholder="Ask a policy question or describe your trip expenses..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading}
          />
          <button className="send-btn" type="submit" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
      </main>

      {/* Right Analytics Panel */}
      <aside className="analytics-panel">
        <div className="panel-section">
          <h3 className="panel-title">Execution Mode</h3>
          <div className="mode-toggle">
            <button
              className={`mode-btn ${mode === 'baseline' ? 'active' : ''}`}
              onClick={() => setMode('baseline')}
            >
              Baseline
            </button>
            <button
              className={`mode-btn ${mode === 'optimized' ? 'active' : ''}`}
              onClick={() => setMode('optimized')}
            >
              Optimized
            </button>
          </div>
          <p className="mode-desc">
            {mode === 'optimized'
              ? 'Semantic cache + compact structured context enabled.'
              : 'Standard RAG, no semantic cache, full recent message window.'}
          </p>
        </div>

        <div className="panel-section">
          <h3 className="panel-title">Retrieval Filters</h3>
          <div className="metric-row">
            <span className="metric-label">Role</span>
            <select
              value={roleFilter}
              onChange={(e) => setRoleFilter(e.target.value)}
              style={{ fontSize: '12px', padding: '2px 6px' }}
            >
              <option value="full-time">full-time</option>
              <option value="contract">contract</option>
              <option value="intern">intern</option>
              <option value="vendor">vendor</option>
            </select>
          </div>
          <div className="metric-row">
            <span className="metric-label">Active Policy Version</span>
            <span className="metric-val">{health?.policy_version || '2.0'} (Server)</span>
          </div>
        </div>

        <div className="panel-section">
          <h3 className="panel-title">Last Response Metrics</h3>
          {!lastMetrics ? (
            <div className="metric-label">Send a message to view timings.</div>
          ) : (
            <>
              <div className="metric-row">
                <span className="metric-label">Mode</span>
                <span className="metric-val">{lastMetrics.mode}</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Cache Status</span>
                <span className={`badge ${lastMetrics.cache_status}`}>
                  {lastMetrics.cache_status}
                </span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Total Time</span>
                <span className="metric-val">{lastMetrics.total_ms} ms</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Embedding</span>
                <span className="metric-val">{lastMetrics.embedding_ms} ms</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">FAISS Retrieval</span>
                <span className="metric-val">{lastMetrics.retrieval_ms} ms</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">FlashRank Rerank</span>
                <span className="metric-val">{lastMetrics.reranking_ms} ms</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">LLM Generation</span>
                <span className="metric-val">{lastMetrics.llm_ms} ms</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Prompt Tokens</span>
                <span className="metric-val">
                  {lastMetrics.prompt_tokens} ({lastMetrics.token_source})
                </span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Output Tokens</span>
                <span className="metric-val">{lastMetrics.output_tokens}</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Context Size</span>
                <span className="metric-val">{lastMetrics.context_chars} chars</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Memory / CPU</span>
                <span className="metric-val">
                  {lastMetrics.memory_mb} MB / {lastMetrics.cpu_percent}%
                </span>
              </div>
            </>
          )}
        </div>

        <div className="panel-section">
          <h3 className="panel-title">Semantic Cache (SQLite)</h3>
          <div className="metric-row">
            <span className="metric-label">Cached Policy Q&A</span>
            <span className="metric-val">{cacheStats.entries}</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">Total Cache Hits</span>
            <span className="metric-val">{cacheStats.total_hits}</span>
          </div>
          <button className="clear-cache-btn" onClick={handleClearCache}>
            Clear Cache
          </button>
        </div>

        <div className="panel-section">
          <h3 className="panel-title">Evaluation Benchmark (Real)</h3>
          {!evalResults || !evalResults.setups || evalResults.setups.length === 0 ? (
            <div className="metric-label">No evaluation run found.</div>
          ) : (
            evalResults.setups.map((s) => (
              <div key={s.setup} style={{ marginBottom: '10px', paddingBottom: '8px', borderBottom: '1px solid #e5e7eb' }}>
                <div style={{ fontWeight: 600, fontSize: '12px', marginBottom: '4px' }}>
                  {s.setup}
                </div>
                {s.status !== 'completed' ? (
                  <div className="metric-label">{s.status}: {s.reason}</div>
                ) : (
                  <>
                    <div className="metric-row">
                      <span className="metric-label">Retrieval Hit</span>
                      <span className="metric-val">{s.retrieval_hit_rate}</span>
                    </div>
                    <div className="metric-row">
                      <span className="metric-label">Correctness</span>
                      <span className="metric-val">
                        {s.accuracy?.answer_correctness ?? `Pending (${s.accuracy?.graded_count})`}
                      </span>
                    </div>
                    <div className="metric-row">
                      <span className="metric-label">Avg Tokens (In/Out)</span>
                      <span className="metric-val">
                        {s.usage?.avg_input_tokens} / {s.usage?.avg_output_tokens}
                      </span>
                    </div>
                    <div className="metric-row">
                      <span className="metric-label">Latency (Med/Max)</span>
                      <span className="metric-val">
                        {s.usage?.median_latency_ms} / {s.usage?.slowest_latency_ms} ms
                      </span>
                    </div>
                    <div className="metric-row">
                      <span className="metric-label">Cloud Cost ({s.cost?.cloud_cost_label})</span>
                      <span className="metric-val">
                        {s.cost?.estimated_cloud_cost_per_query ?? 'not configured'}
                      </span>
                    </div>
                    <div className="metric-row">
                      <span className="metric-label">Cloud Accuracy</span>
                      <span className="metric-val">{s.cost?.cloud_accuracy_label}</span>
                    </div>
                    <div className="metric-row">
                      <span className="metric-label">Local Cost / Break-even</span>
                      <span className="metric-val">
                        {s.cost?.local_cost_per_query ?? 'n/a'} / {s.cost?.break_even_queries_per_month ?? 'n/a'}
                      </span>
                    </div>
                    {s.usage?.avg_stage_ms && (
                      <div className="metric-row">
                        <span className="metric-label">Stages (emb/vec/rrk/ctx/llm ms)</span>
                        <span className="metric-val" style={{ fontSize: '11px' }}>
                          {s.usage.avg_stage_ms.embedding_ms}/{s.usage.avg_stage_ms.vector_search_ms}/{s.usage.avg_stage_ms.rerank_ms}/{s.usage.avg_stage_ms.context_ms}/{s.usage.avg_stage_ms.llm_ms}
                        </span>
                      </div>
                    )}
                  </>
                )}
              </div>
            ))
          )}
        </div>

        <div className="panel-section">
          <h3 className="panel-title">Per-Stage Cost Chart</h3>
          {(() => {
            const firstWithCost = evalResults?.setups?.find(
              (s) => s.cost?.cloud_equivalent?.configured || s.cost?.local_compute?.configured
            )
            if (!firstWithCost) {
              return (
                <div className="metric-label">
                  Not configured — fill <code>backend/eval/cost_config.json</code> to render cloud vs local per-stage bars.
                </div>
              )
            }
            const cloudStages = firstWithCost.cost?.cloud_equivalent?.per_stage || {}
            const localStages = firstWithCost.cost?.local_compute?.per_stage || {}
            const stageKeys = ['embedding', 'vector_search', 'rerank', 'context_processing', 'llm', 'ingestion_amortised']
            const getCloudVal = (k) => (k === 'llm' ? (cloudStages.llm_input || 0) + (cloudStages.llm_output || 0) : cloudStages[k] || 0)
            const getLocalVal = (k) => localStages[k] || 0
            const maxVal = Math.max(1e-9, ...stageKeys.flatMap((k) => [getCloudVal(k), getLocalVal(k)]))
            return (
              <div>
                <div className="metric-label" style={{ marginBottom: '6px' }}>
                  Setup: {firstWithCost.setup} ({firstWithCost.cost?.currency || 'USD'})
                </div>
                {stageKeys.map((k) => {
                  const cv = getCloudVal(k)
                  const lv = getLocalVal(k)
                  return (
                    <div key={k} style={{ marginBottom: '6px' }}>
                      <div style={{ fontSize: '11px', display: 'flex', justifyContent: 'space-between' }}>
                        <span>{k}</span>
                        <span>C: {cv.toFixed(6)} | L: {lv.toFixed(6)}</span>
                      </div>
                      <div style={{ background: '#e5e7eb', height: '5px', borderRadius: '3px', marginTop: '2px' }}>
                        <div style={{ width: `${(cv / maxVal) * 100}%`, background: '#2563eb', height: '5px', borderRadius: '3px' }} />
                      </div>
                      <div style={{ background: '#e5e7eb', height: '5px', borderRadius: '3px', marginTop: '2px' }}>
                        <div style={{ width: `${(lv / maxVal) * 100}%`, background: '#16a34a', height: '5px', borderRadius: '3px' }} />
                      </div>
                    </div>
                  )
                })}
              </div>
            )
          })()}
        </div>

        {evalResults?.conversations?.configs && (
          <div className="panel-section">
            <h3 className="panel-title">Multi-Turn (4×3)</h3>
            {evalResults.conversations.configs.map((c) => (
              <div key={c.config} style={{ marginBottom: '8px', fontSize: '12px' }}>
                <div style={{ fontWeight: 600 }}>{c.config} ({c.graded_count} graded)</div>
                <div className="metric-row">
                  <span className="metric-label">LLM/RAG ({c.llm_rag_turns?.count})</span>
                  <span className="metric-val">{c.llm_rag_turns?.avg_input_tokens} tok | {c.llm_rag_turns?.median_latency_ms} ms</span>
                </div>
                <div className="metric-row">
                  <span className="metric-label">Deterministic ({c.deterministic_turns_excluded_from_savings?.count})</span>
                  <span className="metric-val">0 LLM tok | {c.deterministic_turns_excluded_from_savings?.median_latency_ms} ms</span>
                </div>
              </div>
            ))}
          </div>
        )}

        {evalResults?.cache_experiment && (
          <div className="panel-section">
            <h3 className="panel-title">Cache Experiment (10 Repeat Qs)</h3>
            <div className="metric-row">
              <span className="metric-label">Cache OFF</span>
              <span className="metric-val">
                {evalResults.cache_experiment.cache_off?.cache_hits} | {evalResults.cache_experiment.cache_off?.avg_input_tokens} tok | {evalResults.cache_experiment.cache_off?.median_latency_ms} ms
              </span>
            </div>
            <div className="metric-row">
              <span className="metric-label">Cache ON</span>
              <span className="metric-val">
                {evalResults.cache_experiment.cache_on?.cache_hits} | {evalResults.cache_experiment.cache_on?.avg_input_tokens} tok | {evalResults.cache_experiment.cache_on?.median_latency_ms} ms
              </span>
            </div>
          </div>
        )}

        {Object.keys(facts).length > 0 && (
          <div className="panel-section">
            <h3 className="panel-title">Extracted Trip Facts</h3>
            <div className="facts-list">
              {Object.entries(facts).map(([k, v]) => (
                <div key={k} className="metric-row">
                  <span className="metric-label">{k}</span>
                  <span className="metric-val">{String(v)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </aside>
    </div>
  )
}
