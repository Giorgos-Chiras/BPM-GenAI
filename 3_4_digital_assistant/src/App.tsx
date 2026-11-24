import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent, ReactNode } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import './App.css'

type ChatMode = 'general' | 'corrections'
type Provider = 'openai' | 'claude'

type Message = {
  id: string
  role: 'user' | 'assistant'
  content: string
}

type IconName = 'compose' | 'arrow' | 'sparkles' | 'activity' | 'arrowUpRight' | 'copy' | 'check'

const icons: Record<IconName, ReactNode> = {
  compose: <><path d="M12 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-6" /><path d="m14 5 3-3 5 5-3 3-7 7-5 1 1-5Z" /><path d="m14 5 5 5" /></>,
  arrow: <path d="M12 19V5m-6 6 6-6 6 6" />,
  sparkles: <><path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5Z" /><path d="m20 2 .5 1.5L22 4l-1.5.5L20 6l-.5-1.5L18 4l1.5-.5Z" /></>,
  activity: <path d="M3 12h4l3-8 4 16 3-8h4" />,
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
    'Summarize the activities in Case_5.',
    'How many claims are in the dataset?',
    'Show the events handled by User_A.',
    'Which activities have the longest average waiting times?',
  ],
  corrections: [
    'How many timestamp errors were detected?',
    'Correct Case_5 using Statistical Analysis.',
    'Correct Case_5 using Random Forest.',
    'Compare both correction methods for Case_5.',
  ],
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
      const data: { reply?: unknown; detail?: unknown } | null = await response.json().catch(() => null)

      if (!response.ok) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : 'Could not get a reply. Please try again.')
      }
      if (typeof data?.reply !== 'string' || !data.reply.trim()) {
        throw new Error('The assistant returned an empty response. Please try again.')
      }
      if (activeRequest.current !== controller) return

      const reply: Message = { id: crypto.randomUUID(), role: 'assistant', content: data.reply }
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
          <button className="new-chat" type="button" onClick={newChat}>
            <Icon name="compose" />
            <span>New Chat</span>
          </button>
        </div>
      </header>

      <div className="conversation-scroll" ref={scrollRef}>
        {messages.length === 0 ? (
          <section className="empty-state" aria-labelledby="welcome-heading">
            <span className="welcome-mark"><Icon name="activity" /></span>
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
