import { useState, type FormEvent } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import rehypeKatex from 'rehype-katex'
import ReactMarkdown from 'react-markdown'
import remarkMath from 'remark-math'
import './App.css'
import 'katex/dist/katex.min.css'

type Source = {
  citation: number
  distance: number
  content: string
  metadata: Record<string, unknown>
}

type AnswerResponse = {
  answer: string
  sources: Source[]
}

type AgentSubmission = {
  task_id: string
  status: string
  status_url: string
}

type AgentTaskStatus = {
  task_id: string
  status: string
  answer: string | null
  sources: Source[]
  error: string | null
}

type QuestionRequest = {
  query: string
  metadata_filter?: Record<string, string>
  top_k: number
  candidate_pool_size?: number
}

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '')
const TERMINAL_TASK_STATES = new Set(['SUCCESS', 'FAILURE', 'REVOKED'])

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  let response: Response
  try {
    response = await fetch(apiUrl(path), options)
  } catch {
    throw new Error('Could not reach the API. Check that the backend is running.')
  }

  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as
      | { detail?: unknown }
      | null
    const detail =
      typeof body?.detail === 'string'
        ? body.detail
        : `The API returned an error (${response.status}).`
    throw new Error(detail)
  }

  return (await response.json()) as T
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong.'
}

function addCitationLinks(answer: string, sources: Source[]): string {
  const citations = new Set(sources.map((source) => source.citation))
  const segments = answer.split(
    /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)/g,
  )

  return segments
    .map((segment, index) => {
      if (index % 2 === 1) return segment
      const formatted = formatLatexDelimiters(segment)
      return formatted
        .split(/(\$\$[\s\S]*?\$\$|\$(?!\$)[^$\n]*?\$)/g)
        .map((part, partIndex) => {
          if (partIndex % 2 === 1) return part
          return part.replace(/\[(\d+)\](?!\()/g, (match, value: string) =>
            citations.has(Number(value))
              ? `[${value}](#source-${value})`
              : match,
          )
        })
        .join('')
    })
    .join('')
}

function formatLatexDelimiters(content: string): string {
  const protectedMath = content.split(
    /(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])/g,
  )
  const withEscapedCurrency = protectedMath
    .map((segment, index) => {
      if (index % 2 === 1) return segment
      return segment.replace(
        /(^|[^\\])\$(?=\s?\d)/g,
        (_match, prefix: string) => `${prefix}\\$`,
      )
    })
    .join('')

  return withEscapedCurrency
    .replace(
      /\\\[([\s\S]+?)\\\]/g,
      (_match, math: string) => `\n\n$$\n${math}\n$$\n\n`,
    )
    .replace(/\\\(([\s\S]+?)\\\)/g, (_match, math: string) => `$${math}$`)
}

function MarkdownText({
  content,
  sources = [],
  linkCitations = false,
}: {
  content: string
  sources?: Source[]
  linkCitations?: boolean
}) {
  const markdown = linkCitations
    ? addCitationLinks(content, sources)
    : content
        .split(/(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)/g)
        .map((segment, index) =>
          index % 2 === 1 ? segment : formatLatexDelimiters(segment),
        )
        .join('')

  return (
    <ReactMarkdown
      remarkPlugins={[remarkMath]}
      rehypePlugins={[[rehypeKatex, { throwOnError: false }]]}
      components={{
        a: ({ href, children }) => {
          const isCitation = href?.startsWith('#source-') ?? false
          return (
            <a
              className={isCitation ? 'inline-citation' : 'markdown-link'}
              href={href}
              {...(!isCitation ? { target: '_blank', rel: 'noreferrer' } : {})}
            >
              {children}
            </a>
          )
        },
      }}
    >
      {markdown}
    </ReactMarkdown>
  )
}

function App() {
  const [mode, setMode] = useState<'agent' | 'direct'>('agent')
  const [prompt, setPrompt] = useState('')
  const [ticker, setTicker] = useState('')
  const [filingForm, setFilingForm] = useState('')
  const [topK, setTopK] = useState(5)
  const [candidatePoolSize, setCandidatePoolSize] = useState(40)
  const [diversified, setDiversified] = useState(true)

  const healthQuery = useQuery({
    queryKey: ['api-health'],
    queryFn: () => requestJson<{ status: string }>('/health'),
    refetchInterval: 30_000,
    retry: false,
  })

  const questionMutation = useMutation({
    mutationFn: ({
      request,
      useDiversifiedSearch,
    }: {
      request: QuestionRequest
      useDiversifiedSearch: boolean
    }) =>
      requestJson<AnswerResponse>(
        useDiversifiedSearch ? '/questions/diversified' : '/questions',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(request),
        },
      ),
  })

  const agentMutation = useMutation({
    mutationFn: (agentPrompt: string) =>
      requestJson<AgentSubmission>('/agent/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: agentPrompt }),
      }),
  })

  const submission = agentMutation.data
  const taskQuery = useQuery({
    queryKey: ['agent-task', submission?.task_id],
    queryFn: () => requestJson<AgentTaskStatus>(submission!.status_url),
    enabled: Boolean(submission?.status_url),
    refetchInterval: (query) => {
      if (query.state.status === 'error') return false
      const status = query.state.data?.status
      return status && TERMINAL_TASK_STATES.has(status) ? false : 1500
    },
  })

  const taskStatus = taskQuery.data?.status
  const agentWorking =
    Boolean(submission) &&
    !taskQuery.isError &&
    (!taskStatus || !TERMINAL_TASK_STATES.has(taskStatus))
  const isBusy =
    mode === 'agent'
      ? agentMutation.isPending || agentWorking
      : questionMutation.isPending
  const answer =
    mode === 'agent'
      ? taskStatus === 'SUCCESS'
        ? taskQuery.data?.answer
        : null
      : questionMutation.data?.answer
  const sources =
    mode === 'agent'
      ? taskStatus === 'SUCCESS'
        ? taskQuery.data?.sources ?? []
        : []
      : questionMutation.data?.sources ?? []
  const currentError =
    mode === 'agent'
      ? agentMutation.error ??
        taskQuery.error ??
        (taskStatus === 'FAILURE' || taskStatus === 'REVOKED'
          ? new Error(taskQuery.data?.error || 'The agent task failed.')
          : null)
      : questionMutation.error

  function submitResearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const query = prompt.trim()
    if (!query || isBusy) return

    questionMutation.reset()
    agentMutation.reset()

    if (mode === 'agent') {
      agentMutation.mutate(query)
      return
    }

    const metadataFilter: Record<string, string> = {}
    if (ticker.trim()) metadataFilter.ticker = ticker.trim().toUpperCase()
    if (filingForm) metadataFilter.form = filingForm

    const request: QuestionRequest = {
      query,
      top_k: topK,
      ...(Object.keys(metadataFilter).length > 0
        ? { metadata_filter: metadataFilter }
        : {}),
      ...(diversified ? { candidate_pool_size: candidatePoolSize } : {}),
    }
    questionMutation.mutate({
      request,
      useDiversifiedSearch: diversified,
    })
  }

  function setExamplePrompt() {
    setPrompt(
      mode === 'agent'
        ? "Compare Apple's revenue growth across recent 10-K filings."
        : "What were Apple's main revenue drivers?",
    )
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Filing Room home">
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span className="brand-name">
            filing<span>room</span>
          </span>
        </a>
        <div className="topbar-right">
          <a
            className="docs-link"
            href={`${API_BASE_URL}/docs`}
            target="_blank"
            rel="noreferrer"
          >
            API docs
            <span aria-hidden="true">↗</span>
          </a>
          <div
            className={`service-status ${
              healthQuery.isSuccess
                ? 'is-online'
                : healthQuery.isError
                  ? 'is-offline'
                  : ''
            }`}
            aria-live="polite"
          >
            <span className="status-dot" />
            {healthQuery.isSuccess
              ? 'API connected'
              : healthQuery.isError
                ? 'API offline'
                : 'Checking API'}
          </div>
        </div>
      </header>

      <main className="page-content">
        <section className="hero">
          <div>
            <p className="eyebrow">
              <span className="eyebrow-line" />
              SEC FILING INTELLIGENCE
            </p>
            <h1>
              Research the filing.
              <br />
              <span>Not the noise.</span>
            </h1>
            <p className="hero-copy">
              Ask questions across EDGAR filings and get answers grounded in
              the source material.
            </p>
          </div>
          <div className="hero-note">
            <div className="hero-note-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none">
                <path
                  d="M5 4.75h9.5L19 9.3v9.95a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V4.75Z"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinejoin="round"
                />
                <path
                  d="M14 4.75V9h4.5M8 12.5h8M8 16h5"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div>
              <strong>Evidence, in context</strong>
              <span>Every answer links back to retrieved filing excerpts.</span>
            </div>
          </div>
        </section>

        <section className="workspace-grid" aria-label="Research workspace">
          <div className="composer-card">
            <div className="composer-heading">
              <div>
                <p className="section-kicker">RESEARCH WORKSPACE</p>
                <h2>What would you like to know?</h2>
              </div>
              <span className="secure-label">
                <span className="secure-dot" />
                SEC filings
              </span>
            </div>

            <div className="mode-tabs" role="tablist" aria-label="Answer mode">
              <button
                className={mode === 'agent' ? 'mode-tab active' : 'mode-tab'}
                type="button"
                role="tab"
                aria-selected={mode === 'agent'}
                onClick={() => setMode('agent')}
              >
                <span className="mode-icon agent-icon" aria-hidden="true">
                  ✳
                </span>
                DeepAgent
                <span className="mode-badge">Plans search</span>
              </button>
              <button
                className={mode === 'direct' ? 'mode-tab active' : 'mode-tab'}
                type="button"
                role="tab"
                aria-selected={mode === 'direct'}
                onClick={() => setMode('direct')}
              >
                <span className="mode-icon direct-icon" aria-hidden="true">
                  ↗
                </span>
                Direct Q&amp;A
                <span className="mode-badge">You set filters</span>
              </button>
            </div>

            <form onSubmit={submitResearch}>
              <label className="field-label" htmlFor="research-prompt">
                YOUR QUESTION
              </label>
              <textarea
                id="research-prompt"
                className="prompt-input"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder={
                  mode === 'agent'
                    ? 'Compare revenue growth across recent filings and explain the main drivers...'
                    : 'What were the main revenue drivers in the latest 10-K?'
                }
                rows={4}
                required
              />

              {mode === 'direct' ? (
                <div className="filters-panel">
                  <div className="filters-heading">
                    <span className="filter-mark" aria-hidden="true">
                      ◈
                    </span>
                    <div>
                      <strong>Refine your search</strong>
                      <span>Optional filing metadata and retrieval settings</span>
                    </div>
                  </div>
                  <div className="filter-fields">
                    <label className="form-field">
                      <span>Ticker</span>
                      <input
                        value={ticker}
                        onChange={(event) => setTicker(event.target.value)}
                        placeholder="e.g. AAPL"
                        autoComplete="off"
                      />
                    </label>
                    <label className="form-field">
                      <span>Filing type</span>
                      <select
                        value={filingForm}
                        onChange={(event) => setFilingForm(event.target.value)}
                      >
                        <option value="">All forms</option>
                        <option value="10-K">10-K · Annual</option>
                        <option value="10-Q">10-Q · Quarterly</option>
                        <option value="8-K">8-K · Current</option>
                      </select>
                    </label>
                    <label className="form-field compact-field">
                      <span>Sources</span>
                      <input
                        type="number"
                        min={1}
                        max={20}
                        value={topK}
                        onChange={(event) => {
                          const next = Math.min(
                            20,
                            Math.max(1, Number(event.target.value) || 1),
                          )
                          setTopK(next)
                          setCandidatePoolSize((current) =>
                            Math.max(current, next),
                          )
                        }}
                      />
                    </label>
                  </div>
                  <div className="retrieval-options">
                    <label className="switch-row">
                      <input
                        type="checkbox"
                        checked={diversified}
                        onChange={(event) => setDiversified(event.target.checked)}
                      />
                      <span className="toggle" aria-hidden="true" />
                      <span>
                        <strong>Spread across filings</strong>
                        <small>Prefer relevant excerpts from more filings</small>
                      </span>
                    </label>
                    {diversified && (
                      <label className="pool-field">
                        Candidate pool
                        <input
                          type="number"
                          min={topK}
                          max={200}
                          value={candidatePoolSize}
                          onChange={(event) =>
                            setCandidatePoolSize(
                              Math.min(
                                200,
                                Math.max(topK, Number(event.target.value) || topK),
                              ),
                            )
                          }
                        />
                      </label>
                    )}
                  </div>
                </div>
              ) : (
                <div className="agent-hint">
                  <span className="agent-hint-icon" aria-hidden="true">
                    ✳
                  </span>
                  The agent will choose the search query, filing filters, and
                  source count from your prompt. Include a company or filing
                  type if you want to narrow the research.
                </div>
              )}

              <div className="submit-row">
                <button
                  className="example-button"
                  type="button"
                  onClick={setExamplePrompt}
                >
                  Try an example
                </button>
                <button
                  className="submit-button"
                  type="submit"
                  disabled={!prompt.trim() || isBusy}
                >
                  {isBusy ? (
                    <>
                      <span className="button-spinner" />
                      {mode === 'agent' ? 'Researching' : 'Searching'}
                    </>
                  ) : (
                    <>
                      {mode === 'agent' ? 'Start research' : 'Get answer'}
                      <span aria-hidden="true">→</span>
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>

          <aside className="guide-card">
            <div className="guide-top">
              <span className="guide-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none">
                  <path
                    d="M12 3.5 13.7 9l5.5 1.7-5.5 1.8-1.7 5.5-1.8-5.5-5.5-1.8L10.2 9 12 3.5Z"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinejoin="round"
                  />
                  <path
                    d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z"
                    fill="currentColor"
                  />
                </svg>
              </span>
              <span className="guide-label">A BETTER WAY TO RESEARCH</span>
            </div>
            <h3>
              From question
              <br />
              to evidence.
            </h3>
            <div className="guide-steps">
              <div className="guide-step">
                <span>01</span>
                <p>
                  <strong>Ask naturally</strong>
                  <small>Use a focused question or comparison.</small>
                </p>
              </div>
              <div className="guide-step">
                <span>02</span>
                <p>
                  <strong>Search the filings</strong>
                  <small>Find relevant passages in indexed SEC reports.</small>
                </p>
              </div>
              <div className="guide-step">
                <span>03</span>
                <p>
                  <strong>Verify the answer</strong>
                  <small>Follow citations back to source excerpts.</small>
                </p>
              </div>
            </div>
            <div className="guide-foot">
              <span className="guide-foot-dot" />
              Grounded in your indexed EDGAR collection
            </div>
          </aside>
        </section>

        <section className="results-section" aria-live="polite">
          {mode === 'agent' && agentMutation.isPending && (
            <div className="task-banner">
              <span className="large-spinner" />
              <div>
                <strong>Sending your research brief</strong>
                <span>Connecting to the background agent...</span>
              </div>
            </div>
          )}

          {mode === 'agent' && submission && agentWorking && (
            <div className="task-banner">
              <span className="large-spinner" />
              <div>
                <strong>
                  {taskStatus === 'STARTED'
                    ? 'The agent is researching your question'
                    : 'Your research is queued'}
                </strong>
                <span>
                  {taskStatus === 'STARTED'
                    ? 'Searching filings and preparing a cited response...'
                    : 'A worker will pick up your request shortly.'}
                </span>
              </div>
              <span className="task-id">JOB {submission.task_id.slice(0, 8)}</span>
            </div>
          )}

          {currentError && (
            <div className="error-banner" role="alert">
              <span className="error-symbol" aria-hidden="true">
                !
              </span>
              <div>
                <strong>We couldn’t complete that request</strong>
                <span>{errorText(currentError)}</span>
              </div>
            </div>
          )}

          {answer && (
            <AnswerPanel answer={answer} sources={sources} />
          )}

          {!answer && !isBusy && !currentError && (
            <div className="empty-state">
              <div className="empty-icon" aria-hidden="true">
                <svg viewBox="0 0 48 48" fill="none">
                  <path
                    d="M11 8.5h18l8 8v22H11v-30Z"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinejoin="round"
                  />
                  <path
                    d="M29 8.5v8h8M17 24h14M17 30h10"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                  />
                  <circle cx="35" cy="34" r="7" fill="#F5F4EF" />
                  <path
                    d="m40 39 4 4"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                  />
                </svg>
              </div>
              <div>
                <h3>Your next insight starts with a question.</h3>
                <p>
                  Ask about a company, a filing, or a trend. Answers appear here
                  with the source excerpts behind them.
                </p>
              </div>
              <span className="empty-index">01 / RESEARCH</span>
            </div>
          )}
        </section>
      </main>

      <footer className="page-footer">
        <span>FILING ROOM</span>
        <span>Research with receipts.</span>
      </footer>
    </div>
  )
}

function AnswerPanel({
  answer,
  sources,
}: {
  answer: string
  sources: Source[]
}) {
  return (
    <div className="answer-panel">
      <div className="answer-heading">
        <div>
          <p className="section-kicker">RESEARCH RESULT</p>
          <h2>Your answer</h2>
        </div>
        <span className="source-count">
          <span className="source-count-mark">↳</span>
          {sources.length} {sources.length === 1 ? 'source' : 'sources'}
        </span>
      </div>
      <div className="answer-copy">
        <MarkdownText content={answer} sources={sources} linkCitations />
      </div>

      <div className="sources-heading">
        <div>
          <p className="section-kicker">THE EVIDENCE</p>
          <h3>Source excerpts</h3>
        </div>
        <span>{sources.length.toString().padStart(2, '0')} retrieved</span>
      </div>
      {sources.length > 0 ? (
        <div className="source-list">
          {sources.map((source) => (
            <SourceCard key={source.citation} source={source} />
          ))}
        </div>
      ) : (
        <p className="no-sources">
          The agent returned no filing excerpts for this answer.
        </p>
      )}
    </div>
  )
}

function SourceCard({ source }: { source: Source }) {
  const metadataEntries = Object.entries(source.metadata).filter(
    ([, value]) =>
      value !== null &&
      value !== undefined &&
      ['string', 'number', 'boolean'].includes(typeof value),
  )

  return (
    <article className="source-card" id={`source-${source.citation}`}>
      <div className="source-card-top">
        <span className="citation-number">[{source.citation}]</span>
        <span className="source-label">FILING EXCERPT</span>
        <span className="distance-label">
          DISTANCE <strong>{source.distance.toFixed(3)}</strong>
        </span>
      </div>
      <div className="source-content">
        <MarkdownText content={source.content} />
      </div>
      <div className="source-card-bottom">
        <div className="metadata-pills">
          {metadataEntries.slice(0, 4).map(([key, value]) => (
            <span className="metadata-pill" key={key}>
              <span>{key.replace(/_/g, ' ')}</span>
              <strong>{String(value)}</strong>
            </span>
          ))}
        </div>
        <details className="metadata-details">
          <summary>All metadata</summary>
          <pre>{JSON.stringify(source.metadata, null, 2)}</pre>
        </details>
      </div>
    </article>
  )
}

export default App
