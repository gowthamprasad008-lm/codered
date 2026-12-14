import React, { useEffect, useRef, useState } from 'react'
import ResultsPage from './ResultsPage.jsx'

const SAMPLE_PROMPTS = [
  'What is the maximum hotel reimbursement per night?',
  'What is the reimbursement submission deadline?',
  'I travelled to Hyderabad for 3 days with ₹700 local transport. What is my eligible reimbursement?',
  'Does TechNova reimburse international business class flights?',
]

function fmtCostInr(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return 'not available'
  return `₹${Number(val).toFixed(5)}`
}

function renderFormattedText(text) {
  if (typeof text !== 'string') return text
  const parts = text.split(/(\*\*[^*]+\*\*)/g)
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>
  })
}

export default function App() {
  const [page, setPage] = useState(() => (window.location.hash === '#results' ? 'results' : 'chat'))
  const [sessions, setSessions] = useState([])
  const [activeSessionId, setActiveSessionId] = useState(null)
  const [messages, setMessages] = useState([])
  const [facts, setFacts] = useState({})
  const [mode, setMode] = useState('optimized')
  const [roleFilter, setRoleFilter] = useState('full-time')
  const [showSettings, setShowSettings] = useState(false)
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState(null)

  const messagesEndRef = useRef(null)

  useEffect(() => {
    const onHash = () => setPage(window.location.hash === '#results' ? 'results' : 'chat')
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    fetchHealth()
    fetchSessions()
    const id = setInterval(fetchHealth, 10000)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  function navigateTo(next) {
    window.location.hash = next === 'results' ? '#results' : '#chat'
    setPage(next)
  }

  async function fetchHealth() {
    try {
      const res = await fetch('/api/health')
      if (res.ok) {
        setHealth(await res.json())
      } else {
        setHealth({ status: 'error', ollama: { ok: false } })
      }
    } catch {
      setHealth({ status: 'unreachable', ollama: { ok: false } })
    }
  }

  async function fetchSessions() {
    try {
      const res = await fetch('/api/sessions')
      if (res.ok) {
        setSessions(await res.json())
      }
    } catch {
      // ignore initial load errors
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
    } catch {
      setError('Failed to load conversation history.')
    }
  }

  function handleNewChat() {
    setError('')
    setActiveSessionId(null)
    setMessages([])
    setFacts({})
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

      const assistantMsg = {
        id: `ast-${Date.now()}`,
        role: 'assistant',
        content: data.reply,
        citations: data.citations || [],
        metrics: data.metrics || {},
      }
      setMessages((prev) => [...prev, assistantMsg])
      fetchSessions()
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

  if (page === 'results') {
    return <ResultsPage onBackToChat={() => navigateTo('chat')} />
  }

  const ollamaReady = health?.ollama?.ok

  return (
    <div className="layout-chat">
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
          <div className="header-controls">
            <label className="header-field">
              <span>Role</span>
              <select value={roleFilter} onChange={(e) => setRoleFilter(e.target.value)}>
                <option value="full-time">full-time</option>
                <option value="contract">contract</option>
                <option value="intern">intern</option>
                <option value="vendor">vendor</option>
              </select>
            </label>
            <span className="version-pill">v{health?.policy_version || '2.0'}</span>
            <div className="settings-wrap">
              <button className="nav-btn" type="button" onClick={() => setShowSettings((s) => !s)}>
                ⚙ Settings
              </button>
              {showSettings && (
                <div className="settings-popover">
                  <div style={{ fontWeight: 600, marginBottom: '6px', fontSize: '12px' }}>Execution Mode</div>
                  <div className="mode-toggle">
                    <button
                      type="button"
                      className={`mode-btn ${mode === 'baseline' ? 'active' : ''}`}
                      onClick={() => setMode('baseline')}
                    >
                      Baseline
                    </button>
                    <button
                      type="button"
                      className={`mode-btn ${mode === 'optimized' ? 'active' : ''}`}
                      onClick={() => setMode('optimized')}
                    >
                      Optimised
                    </button>
                  </div>
                </div>
              )}
            </div>
            <button className="nav-btn primary" type="button" onClick={() => navigateTo('results')}>
              Results
            </button>
            <span className={`status-pill ${ollamaReady ? 'ok' : 'err'}`}>
              {ollamaReady ? `Local: ${health?.models?.llm || 'qwen2.5:1.5b'}` : 'Ollama Offline'}
            </span>
          </div>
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
                <div className="msg-bubble">{renderFormattedText(m.content)}</div>
                {m.role === 'assistant' && m.citations && m.citations.length > 0 && (
                  <div className="citations-box">
                    {m.citations.map((c, idx) => (
                      <span key={idx} className="citation-chip">
                        <strong>{c.policy_id}</strong> · {c.section}
                      </span>
                    ))}
                  </div>
                )}
                {m.role === 'assistant' && m.metrics && (
                  <div className="answer-strip">
                    <span>Source: <strong>{m.metrics.answer_source || 'Model'}</strong></span>
                    <span>Tokens: <strong>{m.metrics.prompt_tokens ?? 'not available'} / {m.metrics.output_tokens ?? 'not available'}</strong></span>
                    <span>Cost: <strong>{fmtCostInr(m.metrics.cost_inr)}</strong></span>
                    <span>Conversation: <strong>{fmtCostInr(m.metrics.conversation_cost_inr)}</strong></span>
                  </div>
                )}
              </div>
            ))
          )}
          {loading && (
            <div className="msg-row assistant">
              <div className="msg-label">HR Assistant</div>
              <div className="msg-bubble">Retrieving policy &amp; generating response...</div>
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
    </div>
  )
}
