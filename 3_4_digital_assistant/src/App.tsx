import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent, ReactNode, RefObject } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import './App.css'

type ChatMode = 'general' | 'corrections'
type Provider = 'openai' | 'claude'
type HelpTab = 'assistants' | 'project'

type Visualization =
  | { kind: 'bar'; title: string; unit: string; points: { label: string; value: number }[] }
  | { kind: 'table'; title: string; headers: string[]; rows: string[][] }

type DownloadAttachment = {
  file_id: string
  filename: string
  download_url: string
  content_type: string
  bytes: number
}

type Message = {
  id: string
  role: 'user' | 'assistant'
  content: string
  visualizations?: Visualization[]
  attachments?: DownloadAttachment[]
}

type IconName = 'compose' | 'arrow' | 'sparkles' | 'ring' | 'arrowUpRight' | 'copy' | 'check'

const icons: Record<IconName, ReactNode> = {
  compose: <><path d="M12 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-6" /><path d="m14 5 3-3 5 5-3 3-7 7-5 1 1-5Z" /><path d="m14 5 5 5" /></>,
  arrow: <path d="M12 19V5m-6 6 6-6 6 6" />,
  sparkles: <><path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5Z" /><path d="m20 2 .5 1.5L22 4l-1.5.5L20 6l-.5-1.5L18 4l1.5-.5Z" /></>,
  ring: <circle cx="12" cy="12" r="8.6" strokeWidth="2.8" />,
  arrowUpRight: <path d="M7 17 17 7M8 7h9v9" />,
  copy: <><rect x="8" y="8" width="12" height="12" rx="2" /><path d="M16 8V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v11a1 1 0 0 0 1 1h4" /></>,
  check: <path d="m5 12 4 4L19 6" />,
}

function Icon({ name }: { name: IconName }) {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {icons[name]}
    </svg>
  )
}

function DataVisualization({ visual }: { visual: Visualization }) {
  const [visibleRows, setVisibleRows] = useState(20)
  if (visual.kind === 'table') {
    const shown = Math.min(visibleRows, visual.rows.length)
    return (
      <div className="data-visualization">
        <h3>{visual.title}</h3>
        <div className="data-table-wrap">
          <table>
            <thead><tr>{visual.headers.map((header) => <th key={header}>{header}</th>)}</tr></thead>
            <tbody>{visual.rows.slice(0, shown).map((row, index) => (
              <tr key={index}>{row.map((value, column) => <td key={column}>{value}</td>)}</tr>
            ))}</tbody>
          </table>
          {visual.rows.length === 0 && <p>No matching records.</p>}
        </div>
        {visual.rows.length > 20 && (
          <div className="data-table-footer">
            <span>Showing {shown} of {visual.rows.length} results</span>
            {shown < visual.rows.length && (
              <button type="button" className="data-table-more" onClick={() => setVisibleRows((n) => n + 20)}>
                Show {Math.min(20, visual.rows.length - shown)} more
              </button>
            )}
          </div>
        )}
      </div>
    )
  }
  const max = Math.max(1, ...visual.points.map((point) => point.value))
  return (
    <div className="data-visualization" role="img" aria-label={visual.title}>
      <h3>{visual.title}</h3>
      <div className="data-bars">
        {visual.points.map((point) => (
          <div className="data-bar-row" key={point.label}>
            <span className="data-bar-label">{point.label}</span>
            <div className="data-bar-track"><div className="data-bar-fill" style={{ width: `${Math.max(0, Math.min(100, point.value / max * 100))}%` }} /></div>
            <span className="data-bar-number">{point.value.toLocaleString(undefined, { maximumFractionDigits: 2 })}</span>
          </div>
        ))}
      </div>
      <p className="data-bar-unit">{visual.unit} · calculated from source CSV</p>
    </div>
  )
}

function CopyButton({ content }: { content: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'error'>('idle')

  useEffect(() => {
    if (status === 'idle') return
    const timer = window.setTimeout(() => setStatus('idle'), 2000)
    return () => window.clearTimeout(timer)
  }, [status])

  async function copy() {
    try {
      await navigator.clipboard.writeText(content)
      setStatus('copied')
    } catch {
      setStatus('error')
    }
  }

  return (
    <div className="message-actions">
      <button className="icon-button copy-button" type="button" onClick={copy} aria-label={status === 'copied' ? 'Copied' : 'Copy response'} title="Copy response">
        <Icon name={status === 'copied' ? 'check' : 'copy'} />
      </button>
      <span className="copy-status" role="status">
        {status === 'copied' ? 'Copied' : status === 'error' ? 'Could not copy. Select the text to copy it.' : ''}
      </span>
    </div>
  )
}

const suggestedQuestions: Record<ChatMode, string[]> = {
  general: [
    'Show the number of events handled by each user as a bar chart.',
    'Show claims involving User_A with total Cost above 500 as a table.',
    'Which activities have the longest average waiting times?',
    'Which claims have the highest total Cost?',
    'Summarize Case_88 and identify possible bottlenecks.',
    'Summarize Case_5 and explain any timestamp inconsistencies.',
  ],
  corrections: [
    'How many timestamp errors were detected?',
    'Correct Case_5 using Statistical Analysis.',
    'Correct Case_5 using Random Forest.',
    'Compare both correction methods for Case_5.',
    'Validate the Random Forest correction.',
    'Export the corrected Random Forest log as XES.',
  ],
}

function HelpDialog({ dialogRef, tab, onTabChange }: {
  dialogRef: RefObject<HTMLDialogElement | null>
  tab: HelpTab
  onTabChange: (tab: HelpTab) => void
}) {
  function selectTab(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    const next = tab === 'assistants' ? 'project' : 'assistants'
    onTabChange(next)
    const button = event.currentTarget.parentElement?.querySelector<HTMLButtonElement>(`#help-tab-${next}`)
    button?.focus()
  }

  return (
    <dialog ref={dialogRef} className="help-dialog" aria-labelledby="help-title" onClick={(event) => {
      if (event.target === event.currentTarget) dialogRef.current?.close()
    }}>
      <div className="help-panel">
        <div className="help-heading">
          <div>
            <h2 id="help-title">Help</h2>
            <p>How to use the assistants and understand the event log.</p>
          </div>
          <button type="button" className="help-close" aria-label="Close help" onClick={() => dialogRef.current?.close()}>×</button>
        </div>
        <div className="help-tabs" role="tablist" aria-label="Help topics">
          <button id="help-tab-assistants" type="button" role="tab" aria-selected={tab === 'assistants'} aria-controls="help-panel-assistants" tabIndex={tab === 'assistants' ? 0 : -1} className={tab === 'assistants' ? 'help-tab active' : 'help-tab'} onClick={() => onTabChange('assistants')} onKeyDown={selectTab}>Assistants</button>
          <button id="help-tab-project" type="button" role="tab" aria-selected={tab === 'project'} aria-controls="help-panel-project" tabIndex={tab === 'project' ? 0 : -1} className={tab === 'project' ? 'help-tab active' : 'help-tab'} onClick={() => onTabChange('project')} onKeyDown={selectTab}>Project Overview</button>
        </div>
        <section id="help-panel-assistants" role="tabpanel" aria-labelledby="help-tab-assistants" className="help-content" hidden={tab !== 'assistants'}>
          <div className="help-section">
            <div className="help-section-title"><h3>General Assistant</h3><span>Assignment Tasks 3 &amp; 4</span></div>
            <p className="help-subtitle">Process Analysis &amp; Trace Summarization</p>
            <p>Explore the insurance claims process through natural-language questions. You can investigate claim activities, employee involvement, costs, and processing times, with findings presented through clear tables and interactive charts.</p>
            <p>You can also examine individual claims, follow their sequence of activities, and receive detailed summaries highlighting potential bottlenecks, unusual delays, and opportunities for process improvement.</p>
            <p><strong>How it works:</strong> The assistant uses read-only Python analysis tools to retrieve and calculate information directly from the original event log. The LLM interprets the results and explains them in natural language, while the interface presents the corresponding visualizations.</p>
          </div>
          <div className="help-section">
            <div className="help-section-title"><h3>Timestamp Corrections</h3><span>Assignment Task 5</span></div>
            <p className="help-subtitle">Statistical Analysis &amp; Machine Learning</p>
            <p>Investigate and correct missing, incomplete, and out-of-order timestamps through two approaches: Statistical Analysis and Random Forest machine learning.</p>
            <p>You can interact with either GPT-6 Luna or Claude Haiku 5.5 to examine detected errors, request corrections, and explore the reasoning behind each method. Results are presented through side-by-side timestamp comparisons and validation reports, with corrected event logs available for download in CSV and XES formats.</p>
            <p><strong>How it works:</strong> The selected LLM communicates with dedicated Python tools that execute the statistical and machine-learning methods. The assistant interprets and explains their results, while the interface organizes the findings into structured comparisons, validation tables, and downloadable files.</p>
          </div>
        </section>
        <section id="help-panel-project" role="tabpanel" aria-labelledby="help-tab-project" className="help-content" hidden={tab !== 'project'}>
          <div className="help-section">
            <h3>Project Overview</h3>
            <p>BPM-GenAI is an interactive application for analyzing an insurance claims process using <strong>Process Mining</strong> and <strong>Generative AI</strong>. It works with a synthetic event log representing how insurance claims progress from registration to closure.</p>
          </div>
          <div className="help-section">
            <h3>Understanding the Data</h3>
            <p>The dataset contains <strong>100 insurance claims and 500 recorded events</strong>, with each claim following five activities:</p>
            <p className="help-process">Register Claim → Verify Documents → Evaluate Claim → Approve Claim → Close Claim</p>
            <p>Each event contains five attributes:</p>
            <ul className="help-fields">
              <li><strong>CaseID:</strong> Identifies the insurance claim to which the event belongs.</li>
              <li><strong>Activity:</strong> The step performed in the claims process.</li>
              <li><strong>Timestamp:</strong> The recorded date and time of the activity.</li>
              <li><strong>User:</strong> The employee associated with the activity.</li>
              <li><strong>Cost:</strong> The recorded cost associated with that activity.</li>
            </ul>
            <p>A single claim consists of multiple events. For example, when examining the total cost of a claim, the application sums the costs of its individual activities.</p>
          </div>
          <div className="help-section">
            <h3>Timestamps and Process Analysis</h3>
            <p>Timestamps are used to establish the order of activities and measure the elapsed time between them. These measurements help identify unusually long intervals within the claims process.</p>
            <p>The original event log contains <strong>15 timestamp inconsistencies</strong>: 5 missing timestamps, 5 incomplete timestamps, and 5 timestamps recorded out of order.</p>
            <p>The application allows you to examine the original records alongside estimates generated through Statistical Analysis and Random Forest, making it possible to compare how the two approaches handle the same inconsistencies.</p>
          </div>
        </section>
      </div>
    </dialog>
  )
}

function q5RequestHistory(conversation: Message[]) {
  let start = 0
  let characters = conversation.reduce((total, message) => total + message.content.length, 0)

  while ((conversation.length - start > 200 || characters > 240000) && start + 2 < conversation.length) {
    characters -= conversation[start].content.length + conversation[start + 1].content.length
    start += 2
  }

  return conversation.slice(start).map(({ role, content }) => ({ role, content }))
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [draft, setDraft] = useState('')
  const [isReplying, setIsReplying] = useState(false)
  const [chatError, setChatError] = useState('')
  const [chatMode, setChatMode] = useState<ChatMode>('general')
  const [provider, setProvider] = useState<Provider>('openai')
  const [helpTab, setHelpTab] = useState<HelpTab>('assistants')
  const helpDialogRef = useRef<HTMLDialogElement>(null)
  const composerRef = useRef<HTMLTextAreaElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const activeRequest = useRef<AbortController | null>(null)

  useEffect(() => {
    const container = scrollRef.current
    if (container) container.scrollTop = container.scrollHeight
  }, [messages.length, isReplying, chatError])

  useEffect(() => {
    const input = composerRef.current
    if (!input) return
    input.style.height = 'auto'
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`
  }, [draft])

  useEffect(() => () => {
    activeRequest.current?.abort()
    activeRequest.current = null
  }, [])

  function newChat() {
    activeRequest.current?.abort()
    activeRequest.current = null
    setMessages([])
    setDraft('')
    setChatError('')
    setIsReplying(false)
    composerRef.current?.focus()
  }

  async function requestReply(conversation: Message[]) {
    if (activeRequest.current) return

    const controller = new AbortController()
    activeRequest.current = controller
    setIsReplying(true)
    setChatError('')

    let timedOut = false
    const timeout = window.setTimeout(() => {
      timedOut = true
      controller.abort()
    }, 900000)

    try {
      const endpoint = chatMode === 'corrections' ? '/api/q5/chat' : '/api/chat'
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...(chatMode === 'corrections' ? { provider } : {}),
          messages: chatMode === 'corrections'
            ? q5RequestHistory(conversation)
            : conversation.map(({ role, content }) => ({ role, content })),
        }),
        signal: controller.signal,
      })
      const data: { reply?: unknown; detail?: unknown; visualizations?: Visualization[]; attachments?: DownloadAttachment[] } | null = await response.json().catch(() => null)

      if (!response.ok) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : 'Could not get a reply. Please try again.')
      }
      if (typeof data?.reply !== 'string' || !data.reply.trim()) {
        throw new Error('The assistant returned an empty response. Please try again.')
      }
      if (activeRequest.current !== controller) return

      const reply: Message = { id: crypto.randomUUID(), role: 'assistant', content: data.reply, visualizations: data.visualizations, attachments: data.attachments }
      setMessages([...conversation, reply])
    } catch (error) {
      if (activeRequest.current !== controller) return
      if (timedOut) {
        setChatError('The assistant took too long to respond. Please try again.')
      } else if (!controller.signal.aborted) {
        setChatError(error instanceof TypeError
          ? 'Cannot reach the assistant. Check that the Python API is running, then retry.'
          : error instanceof Error ? error.message : 'Could not get a reply. Please try again.')
      }
    } finally {
      window.clearTimeout(timeout)
      if (activeRequest.current === controller) {
        activeRequest.current = null
        setIsReplying(false)
      }
    }
  }

  function sendMessage(text: string) {
    const content = text.trim()
    if (!content || activeRequest.current) return
    const message: Message = { id: crypto.randomUUID(), role: 'user', content }
    const conversation = [...messages, message]

    setMessages(conversation)
    setDraft('')
    composerRef.current?.focus()
    void requestReply(conversation)
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      sendMessage(draft)
    }
  }

  return (
    <main className="chat-main">
      <header className="chat-header">
        <div className="header-title">
          <h1>BPM-GenAI <span>Assistant</span></h1>
        </div>
        <div className="header-actions">
          <div className="chat-controls">
            <label className="sr-only" htmlFor="chat-mode">Assistant task</label>
            <select
              className="chat-select"
              id="chat-mode"
              value={chatMode}
              onChange={(event) => {
                setChatMode(event.target.value as ChatMode)
                setProvider('openai')
                newChat()
              }}
              aria-label="Assistant task"
            >
              <option value="general">General assistant</option>
              <option value="corrections">Timestamp corrections</option>
            </select>
            <label className="sr-only" htmlFor="chat-provider">AI model</label>
            <select
              className="chat-select"
              id="chat-provider"
              value={provider}
              disabled={chatMode === 'general'}
              onChange={(event) => {
                setProvider(event.target.value as Provider)
                newChat()
              }}
              aria-label="AI model"
            >
              <option value="openai">GPT-6 Luna</option>
              <option value="claude">Claude Haiku 5.5</option>
            </select>
          </div>
          <button className="help-trigger" type="button" aria-label="Help" title="Help" onClick={() => {
            setHelpTab('assistants')
            helpDialogRef.current?.showModal()
          }}>?</button>
          <button className="new-chat" type="button" onClick={newChat}>
            <Icon name="compose" />
            <span>New Chat</span>
          </button>
        </div>
      </header>

      <HelpDialog dialogRef={helpDialogRef} tab={helpTab} onTabChange={setHelpTab} />

      <div className="conversation-scroll" ref={scrollRef}>
        {messages.length === 0 ? (
          <section className="empty-state" aria-labelledby="welcome-heading">
            <span className="welcome-mark"><Icon name="ring" /></span>
            <h2 id="welcome-heading">What would you like to analyze?</h2>
            <p>Ask about claims, process activities, and timestamp corrections.</p>
            <div className="suggestions">
              <h3>Suggested questions</h3>
              <div className="suggestions-grid">
                {suggestedQuestions[chatMode].map((question) => (
                  <button
                    className="suggestion-card"
                    key={question}
                    type="button"
                    disabled={isReplying}
                    onClick={() => sendMessage(question)}
                  >
                    <span>{question}</span>
                    <Icon name="arrowUpRight" />
                  </button>
                ))}
              </div>
            </div>
          </section>
        ) : (
          <section className="messages" aria-label="Chat conversation">
            {messages.map((message) => (
              <article className={`message message-${message.role}`} key={message.id} aria-label={message.role === 'user' ? 'You' : 'Assistant'}>
                {message.role === 'assistant' && <span className="assistant-avatar"><Icon name="sparkles" /></span>}
                <div className="message-body">
                  {message.role === 'assistant' && <span className="message-author">BPM-GenAI</span>}
                  <div className="message-content">
                    {message.role === 'assistant' ? (
                      <Markdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]} skipHtml>
                        {message.content}
                      </Markdown>
                    ) : message.content}
                  </div>
                  {message.role === 'assistant' && message.visualizations?.map((visual, index) => (
                    <DataVisualization key={`${visual.title}-${index}`} visual={visual} />
                  ))}
                  {message.role === 'assistant' && message.attachments?.filter((file) =>
                    /^\/api\/q5\/download\/[a-z_]+$/.test(file.download_url)
                  ).map((file) => (
                    <a className="download-attachment" key={file.file_id} href={file.download_url} download={file.filename}>
                      <span className="download-attachment-name">{file.filename}</span>
                      <span className="download-attachment-action">Download · {(file.bytes / 1024).toFixed(1)} KB ↓</span>
                    </a>
                  ))}
                  {message.role === 'assistant' && <CopyButton content={message.content} />}
                </div>
              </article>
            ))}
            {isReplying && (
              <div className="message message-assistant" role="status">
                <span className="assistant-avatar"><Icon name="sparkles" /></span>
                <span className="thinking">
                  <span className="thinking-dots" aria-hidden="true"><span /><span /><span /></span>
                  <span className="thinking-label">Generating response...</span>
                </span>
              </div>
            )}
          </section>
        )}
      </div>

      <div className="composer-area">
        {chatError && (
          <div className="chat-error" role="alert">
            <p>{chatError}</p>
            <button type="button" onClick={() => { void requestReply(messages) }} disabled={isReplying}>Try again</button>
          </div>
        )}
        <form className="composer" onSubmit={(event) => { event.preventDefault(); sendMessage(draft) }}>
          <label className="sr-only" htmlFor="message">Message BPM-GenAI</label>
          <textarea id="message" ref={composerRef} value={draft} onChange={(event) => setDraft(event.target.value)} onKeyDown={handleKeyDown} placeholder="Message BPM-GenAI" maxLength={chatMode === 'corrections' ? 12000 : undefined} rows={1} />
          <div className="composer-bottom">
            <span className="composer-hint">Shift + Enter for a new line</span>
            <button className="send-button" type="submit" disabled={!draft.trim() || isReplying} aria-label="Send message" title="Send message">
              <Icon name="arrow" />
            </button>
          </div>
        </form>
        <p className="composer-note">New Chat or changing selections clears this conversation.</p>
        <span className="sr-only" role="status">{isReplying ? 'Waiting for the assistant' : messages.at(-1)?.role === 'assistant' ? 'Assistant response ready' : ''}</span>
      </div>
    </main>
  )
}

export default App
