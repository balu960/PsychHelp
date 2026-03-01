import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import { sendMessageStream, executePython, getCalendarEvents, createCalendarEvent } from './api'
import './App.css'

const STORAGE_KEY = 'psychhelp_conversations'

function loadConversations() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const list = JSON.parse(raw)
    return Array.isArray(list) ? list : []
  } catch {
    return []
  }
}

function saveConversations(list) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list))
  } catch (_) { }
}

function chatTitle(messages) {
  const first = messages.find(m => m.role === 'user')
  const text = first?.content?.trim() || 'New chat'
  return text.length > 36 ? text.slice(0, 36) + '…' : text
}

/** Wraps code blocks (pre) with a copy button that copies only that block's content */
function CodeBlockWithCopy({ children, ...props }) {
  const preRef = useRef(null)
  const [copied, setCopied] = useState(false)
  const copyCode = () => {
    const el = preRef.current
    const text = el?.innerText ?? (typeof children === 'string' ? children : '')
    if (text) {
      navigator.clipboard.writeText(text).then(() => {
        setCopied(true)
        setTimeout(() => setCopied(false), 2000)
      }).catch(() => { })
    }
  }
  return (
    <div className="code-block-wrapper">
      <button
        type="button"
        className="code-block-copy-btn"
        onClick={copyCode}
        title="Copy code"
        aria-label="Copy code"
      >
        {copied ? 'Copied!' : 'Copy'}
      </button>
      <pre ref={preRef} {...props}>{children}</pre>
    </div>
  )
}

function App() {
  const [conversations, setConversations] = useState(loadConversations)
  const [currentId, setCurrentId] = useState(null) // null = new/current chat
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [editingIndex, setEditingIndex] = useState(null)
  const [editText, setEditText] = useState('')
  const [view, setView] = useState('chat')
  const [replCode, setReplCode] = useState('print("Hello")\nfrom datetime import datetime\nprint(datetime.now())')
  const [replOutput, setReplOutput] = useState(null)
  const [replLoading, setReplLoading] = useState(false)
  const [calendarEvents, setCalendarEvents] = useState([])
  const [calendarLoading, setCalendarLoading] = useState(false)
  const [calendarError, setCalendarError] = useState(null)
  const [createTitle, setCreateTitle] = useState('')
  const [createStart, setCreateStart] = useState('')
  const [createDesc, setCreateDesc] = useState('')
  const [createEnd, setCreateEnd] = useState('')
  const [creating, setCreating] = useState(false)
  const messagesEndRef = useRef(null)
  const textareaRef = useRef(null)
  const editTextareaRef = useRef(null)
  const abortRef = useRef(null)

  // Persist conversations when messages change (after send or edit)
  useEffect(() => {
    if (messages.length === 0) return
    const title = chatTitle(messages)
    const id = currentId || `c-${Date.now()}`
    setConversations(prev => {
      const rest = prev.filter(c => c.id !== id)
      const next = [{ id, title, messages, updatedAt: Date.now() }, ...rest].slice(0, 50)
      saveConversations(next)
      return next
    })
    if (!currentId) setCurrentId(id)
  }, [messages])

  function startNewChat() {
    abortRef.current?.()
    setCurrentId(null)
    setMessages([])
    setError(null)
    setEditingIndex(null)
  }

  function selectChat(conv) {
    abortRef.current?.()
    setCurrentId(conv.id)
    setMessages(conv.messages || [])
    setError(null)
    setEditingIndex(null)
  }

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }
  useEffect(() => {
    scrollToBottom()
  }, [messages, loading])

  useEffect(() => {
    if (editingIndex !== null && editTextareaRef.current) {
      editTextareaRef.current.focus()
      editTextareaRef.current.select()
    }
  }, [editingIndex])

  function handleSubmit(e) {
    e?.preventDefault()
    const text = input.trim()
    if (!text || loading) return
    setInput('')
    setError(null)
    setMessages((m) => [...m, { role: 'user', content: text }, { role: 'assistant', content: '' }])
    setLoading(true)
    abortRef.current = sendMessageStream(text, {
      onChunk(chunk) {
        setMessages((m) => {
          const next = [...m]
          const last = next[next.length - 1]
          if (last?.role === 'assistant') next[next.length - 1] = { ...last, content: last.content + chunk }
          return next
        })
      },
      onDone() {
        setLoading(false)
        abortRef.current = null
      },
      onError(err) {
        setError(err.message || 'Something went wrong')
        setLoading(false)
        setMessages((m) => (m[m.length - 1]?.role === 'assistant' && !m[m.length - 1].content ? m.slice(0, -1) : m))
        abortRef.current = null
      },
    })
  }

  function onKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit()
    }
  }

  function copyToClipboard(text) {
    navigator.clipboard.writeText(text).catch(err => {
      console.error('Failed to copy text: ', err)
    })
  }

  function startEditing(index) {
    setEditingIndex(index)
    setEditText(messages[index].content)
  }

  function cancelEdit() {
    setEditingIndex(null)
    setEditText('')
  }

  function saveEdit(index) {
    if (editText.trim()) {
      setMessages(prev => prev.map((msg, i) =>
        i === index ? { ...msg, content: editText.trim() } : msg
      ))
    }
    setEditingIndex(null)
    setEditText('')
  }

  function onEditKeyDown(e, index) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      saveEdit(index)
    } else if (e.key === 'Escape') {
      cancelEdit()
    }
  }

  function handleRunCode(e) {
    e?.preventDefault()
    if (!replCode.trim() || replLoading) return
    setReplLoading(true)
    setReplOutput(null)
    executePython(replCode)
      .then((data) => setReplOutput(data))
      .catch((err) => setReplOutput({ stdout: '', stderr: '', error: err.message || 'Failed to run' }))
      .finally(() => setReplLoading(false))
  }

  useEffect(() => {
    if (view !== 'calendar') return
    setCalendarLoading(true)
    setCalendarError(null)
    const now = new Date()
    const to = new Date(now.getTime() + 30 * 24 * 60 * 60 * 1000)
    getCalendarEvents(now.toISOString(), to.toISOString())
      .then((data) => setCalendarEvents(data.events || []))
      .catch((e) => setCalendarError(e.message || 'Failed to load calendar'))
      .finally(() => setCalendarLoading(false))
  }, [view])

  function handleCreateEvent(e) {
    e?.preventDefault()
    if (!createTitle.trim() || !createStart.trim() || creating) return
    setCreating(true)
    setCalendarError(null)
    createCalendarEvent({
      title: createTitle.trim(),
      start_at: new Date(createStart).toISOString(),
      description: createDesc.trim() || undefined,
      end_at: createEnd.trim() ? new Date(createEnd).toISOString() : undefined,
    })
      .then(() => {
        setCreateTitle('')
        setCreateStart('')
        setCreateDesc('')
        setCreateEnd('')
        const now = new Date()
        const to = new Date(now.getTime() + 30 * 24 * 60 * 60 * 1000)
        return getCalendarEvents(now.toISOString(), to.toISOString())
      })
      .then((data) => setCalendarEvents(data.events || []))
      .catch((e) => setCalendarError(e.message || 'Failed to create event'))
      .finally(() => setCreating(false))
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-header">
          <button type="button" className="new-chat-btn" onClick={startNewChat}>
            + New chat
          </button>
        </div>
        <div className="sidebar-nav">
          <button
            type="button"
            className={`sidebar-item ${view === 'chat' ? 'active' : ''}`}
            onClick={() => setView('chat')}
          >
            <span className="sidebar-item-title">💬 Chat</span>
          </button>
          <button
            type="button"
            className={`sidebar-item ${view === 'calendar' ? 'active' : ''}`}
            onClick={() => setView('calendar')}
          >
            <span className="sidebar-item-title">📅 Calendar</span>
          </button>
          <button
            type="button"
            className={`sidebar-item ${view === 'repl' ? 'active' : ''}`}
            onClick={() => setView('repl')}
          >
            <span className="sidebar-item-title">🐍 Run code</span>
          </button>
        </div>
        <div className="sidebar-list">
          {conversations.map((conv) => (
            <button
              key={conv.id}
              type="button"
              className={`sidebar-item ${view === 'chat' && currentId === conv.id ? 'active' : ''}`}
              onClick={() => { selectChat(conv); setView('chat'); }}
            >
              <span className="sidebar-item-title">{conv.title || 'Chat'}</span>
            </button>
          ))}
        </div>
      </aside>

      <div className="main-wrap">
        <header className="header">
          <div className="header-inner">
            <h1>PsychHelp</h1>
            <span className="tagline">Psychological guidance assistant</span>
          </div>
        </header>

        <main className="main">
        {view === 'calendar' ? (
          <div className="calendar-view">
            <div className="calendar-section">
              <h2 className="calendar-heading">Upcoming events</h2>
              {calendarLoading && <p className="calendar-muted">Loading…</p>}
              {calendarError && <p className="calendar-error">{calendarError}</p>}
              {!calendarLoading && !calendarError && calendarEvents.length === 0 && (
                <p className="calendar-muted">No upcoming events. Create one below or ask in chat (e.g. &quot;create an event in 30 minutes&quot;).</p>
              )}
              <ul className="calendar-event-list">
                {calendarEvents.map((ev) => (
                  <li key={ev.id} className="calendar-event-item">
                    <strong>{ev.title}</strong>
                    <span className="calendar-event-time">{ev.start_at}</span>
                    {ev.description && <span className="calendar-event-desc">{ev.description}</span>}
                  </li>
                ))}
              </ul>
            </div>
            <div className="calendar-section">
              <h2 className="calendar-heading">Create event</h2>
              <form className="calendar-form" onSubmit={handleCreateEvent}>
                <label>
                  Title <input type="text" value={createTitle} onChange={(e) => setCreateTitle(e.target.value)} placeholder="Event title" required />
                </label>
                <label>
                  Start <input type="datetime-local" value={createStart} onChange={(e) => setCreateStart(e.target.value)} required />
                </label>
                <label>
                  End <input type="datetime-local" value={createEnd} onChange={(e) => setCreateEnd(e.target.value)} />
                </label>
                <label>
                  Description <input type="text" value={createDesc} onChange={(e) => setCreateDesc(e.target.value)} placeholder="Optional" />
                </label>
                <button type="submit" disabled={creating || !createTitle.trim() || !createStart.trim()}>
                  {creating ? 'Creating…' : 'Create event'}
                </button>
              </form>
            </div>
          </div>
        ) : view === 'repl' ? (
          <div className="repl-view">
            <h2 className="repl-heading">Python (sandbox)</h2>
            <p className="repl-hint">Allowed: math, datetime, json, random, statistics. No file or network. Timeout 5s.</p>
            <form className="repl-form" onSubmit={handleRunCode}>
              <textarea
                className="repl-textarea"
                value={replCode}
                onChange={(e) => setReplCode(e.target.value)}
                placeholder="# Python code..."
                rows={12}
                spellCheck={false}
              />
              <button type="submit" disabled={replLoading || !replCode.trim()}>
                {replLoading ? 'Running…' : 'Run'}
              </button>
            </form>
            {replOutput && (
              <div className="repl-output">
                {replOutput.stdout && <pre className="repl-stdout">{replOutput.stdout}</pre>}
                {replOutput.stderr && <pre className="repl-stderr">{replOutput.stderr}</pre>}
                {replOutput.error && <pre className="repl-error">{replOutput.error}</pre>}
                {replOutput.timed_out && <p className="repl-error">Execution timed out.</p>}
                {!replOutput.stdout && !replOutput.stderr && !replOutput.error && !replOutput.timed_out && (
                  <p className="repl-muted">No output.</p>
                )}
              </div>
            )}
          </div>
        ) : (
        <>
        <div className="messages">
          {messages.length === 0 && (
              <div className="welcome">
                <div className="welcome-icon" aria-hidden>💬</div>
                <h2>How can I help you today?</h2>
                <p>
                  Share what’s on your mind. This assistant offers support and reflection, not diagnosis or treatment.
                  If you’re in crisis, please reach out to a mental health professional or crisis line.
                </p>
              </div>
            )}
            {messages.map((msg, i) => (
              <div key={i} className={`message-row ${msg.role}`}>
                <div className="message-avatar" aria-hidden>
                  {msg.role === 'user' ? '👤' : '🤖'}
                </div>
                <div className="message-content">
                  {editingIndex === i ? (
                    <div className="edit-container">
                      <textarea
                        ref={editTextareaRef}
                        value={editText}
                        onChange={(e) => setEditText(e.target.value)}
                        onKeyDown={(e) => onEditKeyDown(e, i)}
                        className="edit-textarea"
                        rows={Math.min(10, Math.max(2, editText.split('\n').length))}
                      />
                      <div className="edit-actions">
                        <button onClick={() => saveEdit(i)} className="edit-save">Save</button>
                        <button onClick={cancelEdit} className="edit-cancel">Cancel</button>
                      </div>
                    </div>
                  ) : msg.role === 'assistant' ? (
                    msg.content ? (
                      <div className="markdown-body">
                        <ReactMarkdown components={{ pre: CodeBlockWithCopy }}>
                          {msg.content}
                        </ReactMarkdown>
                      </div>
                    ) : loading && i === messages.length - 1 ? (
                      <div className="typing-indicator">
                        <span></span><span></span><span></span>
                      </div>
                    ) : null
                  ) : (
                    <div className="message-text">{msg.content}</div>
                  )}
                </div>
                {msg.role === 'user' && editingIndex !== i && (
                  <div className="message-actions">
                    <button
                      onClick={() => copyToClipboard(msg.content)}
                      className="action-btn copy-btn"
                      title="Copy message"
                    >
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                      </svg>
                    </button>
                    <button
                      onClick={() => startEditing(i)}
                      className="action-btn edit-btn"
                      title="Edit message"
                    >
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path>
                        <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path>
                      </svg>
                    </button>
                  </div>
                )}
                {msg.role === 'assistant' && msg.content && (
                  <div className="message-actions message-actions-assistant">
                    <button
                      onClick={() => copyToClipboard(msg.content)}
                      className="action-btn copy-btn"
                      title="Copy full response"
                    >
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                      </svg>
                    </button>
                  </div>
                )}
              </div>
            ))}
            <div ref={messagesEndRef} className="scroll-anchor" />
          </div>

          {error && (
            <div className="error-banner">
              {error}
            </div>
          )}

          <div className="input-wrap">
            <form className="input-form" onSubmit={handleSubmit}>
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={onKeyDown}
                placeholder="Message PsychHelp…"
                disabled={loading}
                rows={1}
                autoComplete="off"
                aria-label="Message"
              />
              <button
                type="submit"
                className="send-btn"
                disabled={loading || !input.trim()}
                aria-label="Send"
              >
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z" />
                </svg>
              </button>
            </form>
            <p className="input-hint">Enter to send, Shift+Enter for new line.</p>
          </div>
        </>
        )}
        </main>
      </div>
    </div>
  )
}

export default App
