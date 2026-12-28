import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowRight,
  ArrowUp,
  BadgeCheck,
  GitCompareArrows,
  ExternalLink,
  FileText,
  GitBranch,
  Loader2,
  Search,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react'
import {
  askQuestion,
  deleteDocument,
  fetchDocuments,
  fetchGraph,
  fetchHealth,
  formatDocSubtitle,
  formatFileSize,
  formatLatency,
  shortDocName,
} from './api'
import { LexGraphAnswer } from './components/LexGraphAnswer'
import { LexGraphCanvas } from './components/LexGraphCanvas'
import { LexGraphConstellation } from './components/LexGraphConstellation'
import { LexGraphPdfModal } from './components/LexGraphPdfModal'
import { TiltCard } from './components/TiltCard'
import { UploadContractCard } from './components/UploadContractCard'
import { loadActivity, saveActivity } from './lib/storage'
import type {
  ActivityEntry,
  AskResponse,
  CitationRef,
  DocumentItem,
  GraphRenderMode,
  GraphResponse,
  HealthResponse,
} from './types'

const SAMPLE_QUESTIONS = [
  'Chase agreement termination',
  'Cybergy renewal and notice periods',
  'Indemnification and liability obligations',
  'Referral fees surviving termination',
]

const LOADING_STAGES = [
  'Searching Qdrant (Dense + BM25 RRF)',
  'Cross-encoder reranking top excerpts',
  'Traversing Neo4j knowledge graph',
  'Synthesizing cited answer',
]

const NAV_ITEMS = [
  { id: 'answer-view', label: 'Workspace' },
  { id: 'documents', label: 'Documents' },
  { id: 'knowledge-graph', label: 'Knowledge Graph' },
  { id: 'activity', label: 'Activity' },
] as const

const PLANE_SECTIONS = [
  { id: 'hero', label: 'Overview' },
  { id: 'answer-view', label: 'Answer' },
  { id: 'documents', label: 'Documents' },
  { id: 'knowledge-graph', label: 'Graph' },
  { id: 'clause-compare', label: 'Compare' },
  { id: 'activity', label: 'Activity' },
] as const

const DOC_BADGE_STYLES = [
  'bg-[#FFEEDA] text-[#432C00]',
  'bg-[#EDF0FF] text-[#002D6D]',
  'bg-[#E6F7F1] text-[#003828]',
  'bg-[#FCEEE8] text-[#5C210E]',
  'bg-[#EFECE4] text-[#141A2B]',
]

const DOC_TILTS = [-0.6, 0.35, 0.7, -0.3, 0.5]

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [graph, setGraph] = useState<GraphResponse | null>(null)
  const [corpusGraphCounts, setCorpusGraphCounts] = useState<{ nodes: number; edges: number }>({
    nodes: 0,
    edges: 0,
  })
  const [graphDocFilter, setGraphDocFilter] = useState<string | null>(null)
  const [graphLoading, setGraphLoading] = useState(false)
  const [graphMode, setGraphMode] = useState<GraphRenderMode>('2d')

  const [question, setQuestion] = useState('')
  const [selectedDoc, setSelectedDoc] = useState<string | null>(null)
  const [useGraph, setUseGraph] = useState(true)
  const [topK, setTopK] = useState(6)
  const [retrievalOpen, setRetrievalOpen] = useState(false)
  const [confirmDeleteDoc, setConfirmDeleteDoc] = useState<string | null>(null)
  const [deletingDoc, setDeletingDoc] = useState<string | null>(null)

  const [loading, setLoading] = useState(false)
  const [loadingStage, setLoadingStage] = useState(0)
  const [askError, setAskError] = useState<string | null>(null)
  const [activeResponse, setActiveResponse] = useState<AskResponse | null>(null)
  const [activeSourceIdx, setActiveSourceIdx] = useState(0)

  const [pdfCitation, setPdfCitation] = useState<CitationRef | null>(null)
  const [docSearch, setDocSearch] = useState('')
  const [docSort, setDocSort] = useState<'name' | 'chunks' | 'size'>('chunks')
  const [activity, setActivity] = useState<ActivityEntry[]>(() => loadActivity())

  const [activeSection, setActiveSection] = useState<string>('hero')
  const [scrollPct, setScrollPct] = useState(0)
  const [showBackToTop, setShowBackToTop] = useState(false)

  const [toast, setToast] = useState<{ tone: 'ok' | 'err'; text: string } | null>(null)

  const searchInputRef = useRef<HTMLInputElement | null>(null)
  const retrievalRef = useRef<HTMLDivElement | null>(null)
  const graphRequestIdRef = useRef(0)

  const showToast = useCallback((tone: 'ok' | 'err', text: string) => {
    setToast({ tone, text })
    window.setTimeout(() => {
      setToast((prev) => (prev?.text === text ? null : prev))
    }, 3600)
  }, [])

  // Persist activity
  useEffect(() => {
    saveActivity(activity)
  }, [activity])

  // Load initial backend data
  const refreshHealth = useCallback(async () => {
    try {
      const next = await fetchHealth()
      setHealth(next)
      setHealthError(null)
    } catch (err) {
      setHealth(null)
      setHealthError(err instanceof Error ? err.message : 'Backend unavailable')
    }
  }, [])

  useEffect(() => {
    void refreshHealth()
    fetchDocuments()
      .then(setDocuments)
      .catch((err: Error) => showToast('err', `Documents unavailable: ${err.message}`))
    fetchGraph(null, 500)
      .then((g) => setCorpusGraphCounts({ nodes: g.nodes.length, edges: g.edges.length }))
      .catch(() => undefined)
  }, [refreshHealth, showToast])

  useEffect(() => {
    const requestId = ++graphRequestIdRef.current
    setGraphLoading(true)
    fetchGraph(graphDocFilter, 150)
      .then((nextGraph) => {
        if (graphRequestIdRef.current === requestId) setGraph(nextGraph)
      })
      .catch((err: Error) => {
        if (graphRequestIdRef.current === requestId) {
          showToast('err', `Graph unavailable: ${err.message}`)
        }
      })
      .finally(() => {
        if (graphRequestIdRef.current === requestId) setGraphLoading(false)
      })
    return () => {
      if (graphRequestIdRef.current === requestId) graphRequestIdRef.current += 1
    }
  }, [graphDocFilter, showToast])

  // Loading stage ticker
  useEffect(() => {
    if (!loading) return
    setLoadingStage(0)
    const timer = window.setInterval(() => {
      setLoadingStage((s) => Math.min(s + 1, LOADING_STAGES.length - 1))
    }, 900)
    return () => window.clearInterval(timer)
  }, [loading])

  // Close retrieval popover on outside click
  useEffect(() => {
    if (!retrievalOpen) return
    const onDown = (e: MouseEvent) => {
      if (retrievalRef.current && !retrievalRef.current.contains(e.target as Node)) {
        setRetrievalOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setRetrievalOpen(false)
    }
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [retrievalOpen])

  // Ctrl+K / Cmd+K focuses search
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        window.scrollTo({ top: 0, behavior: 'smooth' })
        window.setTimeout(() => searchInputRef.current?.focus(), 180)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Scroll progress & back-to-top
  useEffect(() => {
    const onScroll = () => {
      const docHeight = document.documentElement.scrollHeight - window.innerHeight
      setScrollPct(docHeight > 0 ? Math.min(100, (window.scrollY / docHeight) * 100) : 0)
      setShowBackToTop(window.scrollY > 420)
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  // Track active section
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting && entry.target.id) {
            setActiveSection(entry.target.id)
          }
        }
      },
      { rootMargin: '-25% 0px -55% 0px' },
    )
    for (const s of PLANE_SECTIONS) {
      const el = document.getElementById(s.id)
      if (el) observer.observe(el)
    }
    return () => observer.disconnect()
  }, [])

  const scrollTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const runAsk = async (rawQuery: string) => {
    const trimmed = rawQuery.trim()
    if (trimmed.length < 3 || loading) return
    setQuestion(trimmed)
    setRetrievalOpen(false)
    setLoading(true)
    setAskError(null)
    scrollTo('answer-view')

    try {
      const result = await askQuestion({
        question: trimmed,
        top_k: topK,
        doc_name: selectedDoc,
        use_graph: useGraph,
      })
      setActiveResponse(result)
      setActiveSourceIdx(0)
      setActivity((prev) =>
        [
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            timestamp: new Date().toISOString(),
            response: result,
          },
          ...prev,
        ].slice(0, 30),
      )
      showToast('ok', `Verified answer ready · ${result.sources.length} sources`)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Query failed'
      setAskError(msg)
      showToast('err', msg)
    } finally {
      setLoading(false)
    }
  }

  const refreshCorpusData = useCallback(async () => {
    const requestId = ++graphRequestIdRef.current
    const filteredGraphRequest = fetchGraph(graphDocFilter, 150)
      .then((nextGraph) => {
        if (graphRequestIdRef.current === requestId) setGraph(nextGraph)
      })
      .catch((err: Error) => {
        if (graphRequestIdRef.current === requestId) {
          showToast('err', `Graph unavailable: ${err.message}`)
        }
      })

    await Promise.all([
      refreshHealth(),
      fetchDocuments()
        .then(setDocuments)
        .catch((err: Error) => showToast('err', `Documents unavailable: ${err.message}`)),
      fetchGraph(null, 500)
        .then((g) => setCorpusGraphCounts({ nodes: g.nodes.length, edges: g.edges.length }))
        .catch(() => undefined),
      filteredGraphRequest,
    ])
  }, [refreshHealth, graphDocFilter, showToast])

  const handleDeleteContract = async (docName: string) => {
    if (deletingDoc) return
    setDeletingDoc(docName)
    try {
      const res = await deleteDocument(docName)
      setConfirmDeleteDoc(null)
      if (selectedDoc === docName) setSelectedDoc(null)
      if (graphDocFilter === docName) setGraphDocFilter(null)
      if (pdfCitation?.doc_name === docName) setPdfCitation(null)
      await refreshCorpusData()
      showToast(
        'ok',
        res.graph_cleanup_note
          ? `Deleted ${shortDocName(res.deleted)} · removed ${res.qdrant_deleted} chunks. ${res.graph_cleanup_note}`
          : `Deleted ${shortDocName(res.deleted)} · removed ${res.qdrant_deleted} chunks`,
      )
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : 'Delete failed.')
    } finally {
      setDeletingDoc(null)
    }
  }

  const filteredDocuments = useMemo(() => {
    const term = docSearch.trim().toLowerCase()
    return documents
      .filter(
        (d) =>
          !term ||
          d.doc_name.toLowerCase().includes(term) ||
          shortDocName(d.doc_name).toLowerCase().includes(term),
      )
      .sort((a, b) => {
        if (docSort === 'chunks') return b.chunk_count - a.chunk_count
        if (docSort === 'size') return b.size_kb - a.size_kb
        return a.doc_name.localeCompare(b.doc_name)
      })
  }, [documents, docSearch, docSort])

  const totalChunks = useMemo(
    () => health?.qdrant_chunks ?? documents.reduce((acc, d) => acc + d.chunk_count, 0),
    [health, documents],
  )

  const activeSource = activeResponse?.sources[activeSourceIdx] ?? null

  const subgraphNodeIds = useMemo(() => {
    const ids = new Set<string>()
    if (activeResponse?.subgraph.nodes) {
      for (const n of activeResponse.subgraph.nodes) ids.add(n.id)
    }
    return ids
  }, [activeResponse])

  const graphSourceLabel =
    graph?.source === 'neo4j'
      ? 'Neo4j AuraDB'
      : graph?.source === 'local_json'
        ? 'Local JSON fallback'
        : undefined

  return (
    <div className="relative min-h-screen text-[#141A2B]">
      {/* Ambient gradient blobs */}
      <div
        className="ambient-blob -top-32 -left-24 h-[520px] w-[520px] bg-[#F8D8C6]"
        aria-hidden="true"
      />
      <div
        className="ambient-blob top-12 right-0 h-[580px] w-[580px] bg-[#D4E6FA]"
        aria-hidden="true"
      />
      <div
        className="ambient-blob top-[980px] left-1/3 h-[500px] w-[500px] bg-[#CDEEE0]"
        aria-hidden="true"
      />

      {/* Gold Scroll Progress Line */}
      <div
        className="pointer-events-none fixed top-0 right-0 left-0 z-50 h-[3px] bg-transparent"
        aria-hidden="true"
      >
        <div
          className="h-full bg-[#B8893B] transition-[width] duration-150"
          style={{ width: `${scrollPct}%` }}
        />
      </div>

      {/* 1. FROSTED GLASS NAVBAR */}
      <header className="pointer-events-none fixed top-4 right-0 left-0 z-40 flex justify-center px-4 sm:px-6">
        <nav
          aria-label="Primary navigation"
          className="glass-pill pointer-events-auto flex w-full max-w-[1320px] items-center justify-between gap-3 rounded-full px-3.5 py-2"
        >
          {/* Logo */}
          <button
            type="button"
            onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
            className="flex shrink-0 cursor-pointer items-center gap-2.5 rounded-full pr-1 text-left"
          >
            <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#141A2B] text-[#B8893B]">
              <GitBranch className="h-4 w-4" />
            </span>
            <span className="flex items-baseline gap-1.5 whitespace-nowrap">
              <span className="text-sm font-semibold tracking-wider text-[#141A2B]">
                LEXGRAPH
              </span>
              <span className="hidden text-[#D8D2C5] sm:inline">·</span>
              <span className="hidden text-xs text-[#4F586B] sm:inline">
                Legal Intelligence
              </span>
            </span>
          </button>

          {/* Center Nav */}
          <div className="hidden items-center gap-1 rounded-full border border-[#E8E4DA] bg-[#EFECE4]/75 p-1 md:flex">
            {NAV_ITEMS.map((item) => {
              const isActive =
                activeSection === item.id ||
                (item.id === 'answer-view' && activeSection === 'hero')
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => scrollTo(item.id)}
                  className={`cursor-pointer rounded-full px-3.5 py-1.5 text-xs font-medium whitespace-nowrap transition-all ${
                    isActive
                      ? 'bg-white text-[#141A2B] shadow-sm'
                      : 'text-[#4F586B] hover:text-[#141A2B]'
                  }`}
                >
                  {item.label}
                </button>
              )
            })}
          </div>

          {/* Right Status + Ctrl K */}
          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={() => void refreshHealth()}
              title={healthError ? `Backend error: ${healthError}` : 'Refresh system health'}
              className="hidden cursor-pointer items-center gap-3 rounded-full border border-[#E8E4DA] bg-white/80 px-3.5 py-1.5 xl:flex"
            >
              <span className="inline-flex items-center gap-1.5 font-tech text-[11px] text-[#4F586B]">
                <span
                  className={`h-2 w-2 rounded-full ${health?.status === 'ok' ? 'bg-[#0D8060]' : 'bg-[#BA1A1A]'}`}
                />
                API
              </span>
              <span className="inline-flex items-center gap-1.5 font-tech text-[11px] text-[#4F586B]">
                <span
                  className={`h-2 w-2 rounded-full ${(health?.qdrant_chunks ?? 0) > 0 ? 'bg-[#0D8060]' : 'bg-[#8F6A2E]'}`}
                />
                Qdrant
              </span>
              <span className="inline-flex items-center gap-1.5 font-tech text-[11px] text-[#4F586B]">
                <span
                  className={`h-2 w-2 rounded-full ${health?.neo4j_connected ? 'bg-[#0D8060]' : 'bg-[#8F6A2E]'}`}
                />
                Neo4j
              </span>
            </button>

            <button
              type="button"
              onClick={() => {
                window.scrollTo({ top: 0, behavior: 'smooth' })
                window.setTimeout(() => searchInputRef.current?.focus(), 180)
              }}
              className="inline-flex cursor-pointer items-center rounded-full border border-[#E8E4DA] bg-white px-3 py-1.5 font-tech text-[11px] text-[#4F586B] transition hover:border-[#B8893B] hover:text-[#141A2B]"
            >
              Ctrl K
            </button>
          </div>
        </nav>
      </header>

      {/* Right-Edge Tilted Planes Jumper */}
      <aside
        aria-label="Section navigation"
        className="fixed top-1/2 right-5 z-30 hidden -translate-y-1/2 flex-col items-end gap-3 lg:flex"
      >
        {PLANE_SECTIONS.map((s) => {
          const active = activeSection === s.id
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => scrollTo(s.id)}
              aria-label={`Jump to ${s.label}`}
              className={`plane-nav-item group flex cursor-pointer items-center gap-2 ${active ? 'active' : ''}`}
            >
              <span className="rounded border border-[#E8E4DA] bg-white px-2 py-0.5 font-tech text-[11px] text-[#141A2B] opacity-0 shadow-sm transition-opacity group-hover:opacity-100">
                {s.label}
              </span>
              <span
                className={`plane-dot shadow-sm ${active ? 'bg-[#B8893B]' : 'bg-[#D8D2C5]'}`}
              />
            </button>
          )
        })}
      </aside>

      {/* Toast Notification */}
      {toast && (
        <div
          role="status"
          className={`fixed bottom-6 left-1/2 z-50 -translate-x-1/2 rounded-full border px-4 py-2 text-xs font-medium shadow-lg backdrop-blur-md ${
            toast.tone === 'ok'
              ? 'border-[#0F8F6B]/30 bg-[#E6F7F1]/95 text-[#003828]'
              : 'border-[#C4623F]/30 bg-[#FCEEE8]/95 text-[#5C210E]'
          }`}
        >
          {toast.text}
        </div>
      )}

      <main className="relative z-10 mx-auto flex max-w-[1320px] flex-col gap-20 px-5 pt-28 pb-20 sm:px-8 lg:px-12">
        {/* 2. HERO (Split Layout) */}
        <section id="hero" className="pt-6 pb-2">
          <div className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
            <div className="flex flex-col gap-6 lg:col-span-6">
              <div className="inline-flex items-center gap-2 self-start rounded-full border border-[#E8E4DA] bg-white/85 px-3.5 py-1.5 shadow-sm">
                <span className="h-2 w-2 rounded-full bg-[#B8893B]" />
                <span className="font-tech text-[11px] text-[#4F586B]">
                  {health?.model ?? 'gemini-3.5-flash-lite'} · Qdrant Hybrid · Neo4j Graph
                </span>
              </div>

              <h1 className="font-editorial text-[clamp(3.25rem,6vw,4.75rem)] leading-[1.03] tracking-tight text-[#141A2B]">
                Legal intelligence,{' '}
                <span className="italic text-[#8A6420]">connected.</span>
              </h1>

              <p className="max-w-lg text-[17px] leading-relaxed text-[#4F586B]">
                Search contracts, uncover Neo4j relationships, and verify every answer
                directly against the source PDF pages.
              </p>

              {/* Frosted Glass Search Bar */}
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  void runAsk(question)
                }}
                className="glass-surface relative mt-1 flex items-center gap-2 rounded-full p-2 pl-3"
              >
                {/* Retrieval Settings Popover */}
                <div ref={retrievalRef} className="relative shrink-0">
                  <button
                    type="button"
                    aria-label="Retrieval settings"
                    aria-expanded={retrievalOpen}
                    onClick={() => setRetrievalOpen((v) => !v)}
                    className={`flex h-9 w-9 cursor-pointer items-center justify-center rounded-full transition ${
                      retrievalOpen || selectedDoc || !useGraph
                        ? 'bg-[#FFEEDA] text-[#432C00]'
                        : 'text-[#4F586B] hover:bg-[#EFECE4]'
                    }`}
                  >
                    <SlidersHorizontal className="h-4 w-4" />
                  </button>

                  {retrievalOpen && (
                    <div className="absolute top-12 left-0 z-30 w-72 rounded-[18px] border border-[#E8E4DA] bg-white p-4 shadow-xl">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#141A2B]">
                          Retrieval mode
                        </span>
                        <button
                          type="button"
                          onClick={() => setUseGraph((v) => !v)}
                          className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 font-tech text-[11px] font-medium transition ${
                            useGraph
                              ? 'border-[#1F6FEB]/40 bg-[#EDF0FF] text-[#002D6D]'
                              : 'border-[#D8D2C5] bg-[#EFECE4] text-[#4F586B]'
                          }`}
                        >
                          <GitBranch className="h-3 w-3" />
                          {useGraph ? 'Hybrid GraphRAG' : 'Vector-Only'}
                        </button>
                      </div>

                      <label className="mt-3 block">
                        <span className="mb-1 block font-tech text-[11px] text-[#4F586B]">
                          Contract scope
                        </span>
                        <select
                          value={selectedDoc ?? ''}
                          onChange={(e) => setSelectedDoc(e.target.value || null)}
                          className="w-full rounded-xl border border-[#D8D2C5] bg-[#F7F5F0] px-2.5 py-2 text-xs text-[#141A2B] outline-none focus:border-[#B8893B]"
                        >
                          <option value="">All Contracts ({documents.length})</option>
                          {documents.map((doc) => (
                            <option key={doc.doc_name} value={doc.doc_name}>
                              {shortDocName(doc.doc_name)}
                            </option>
                          ))}
                        </select>
                      </label>

                      <div className="mt-3 flex items-center justify-between">
                        <span className="font-tech text-[11px] text-[#4F586B]">
                          Top excerpts (top_k)
                        </span>
                        <select
                          value={topK}
                          onChange={(e) => setTopK(Number(e.target.value))}
                          className="rounded-xl border border-[#D8D2C5] bg-[#F7F5F0] px-2.5 py-1 font-tech text-xs text-[#141A2B] outline-none"
                        >
                          {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                            <option key={n} value={n}>
                              {n}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                  )}
                </div>

                <input
                  ref={searchInputRef}
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask a question across your contracts..."
                  aria-label="Ask a legal intelligence question"
                  className="min-w-0 flex-1 bg-transparent px-1 text-[15px] text-[#141A2B] outline-none placeholder:text-[#6F7787]"
                />

                <button
                  type="submit"
                  disabled={loading || question.trim().length < 3}
                  className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-full bg-[#7E5708] px-5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-[#6a4906] disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {loading ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <>
                      <span>Ask</span>
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </button>
              </form>

              {/* Query Suggestion Chips */}
              <div className="flex flex-wrap items-center gap-2">
                {SAMPLE_QUESTIONS.map((q) => {
                  const isActive = activeResponse?.question === q || question === q
                  return (
                    <button
                      key={q}
                      type="button"
                      onClick={() => void runAsk(q)}
                      className={`cursor-pointer rounded-full border px-3.5 py-1.5 text-xs font-medium shadow-sm transition ${
                        isActive
                          ? 'border-[#B8893B] bg-[#FFEEDA] text-[#432C00]'
                          : 'border-[#E8E4DA] bg-white text-[#141A2B] hover:border-[#B8893B]'
                      }`}
                    >
                      {q}
                    </button>
                  )
                })}
              </div>
            </div>

            {/* 3D Floating Glass Constellation */}
            <div className="hidden lg:col-span-6 lg:block">
              <LexGraphConstellation
                docCount={documents.length}
                nodeCount={corpusGraphCounts.nodes}
                edgeCount={corpusGraphCounts.edges}
                chunkCount={totalChunks}
              />
            </div>
          </div>
        </section>

        {/* 3. STATS STRIP (100% Live Metrics) */}
        <section aria-label="Corpus metrics">
          <div className="grid grid-cols-2 divide-y divide-[#E8E4DA] rounded-[20px] border border-[#E8E4DA] bg-white px-7 py-6 paper-shadow md:grid-cols-4 md:divide-x md:divide-y-0">
            <div className="flex flex-col gap-1 py-2 pr-5">
              <span className="font-tech text-[44px] leading-none font-normal text-[#141A2B]">
                {documents.length || '—'}
              </span>
              <span className="text-xs font-medium text-[#4F586B]">
                Contracts indexed
              </span>
            </div>
            <div className="flex flex-col gap-1 py-2 md:px-6">
              <span className="font-tech text-[44px] leading-none font-normal text-[#8A6420]">
                {corpusGraphCounts.nodes || '—'}
              </span>
              <span className="text-xs font-medium text-[#4F586B]">
                Knowledge graph nodes
              </span>
            </div>
            <div className="flex flex-col gap-1 py-2 md:px-6">
              <span className="font-tech text-[44px] leading-none font-normal text-[#1F6FEB]">
                {corpusGraphCounts.edges || '—'}
              </span>
              <span className="text-xs font-medium text-[#4F586B]">
                Verified relationships
              </span>
            </div>
            <div className="flex flex-col gap-1 py-2 md:pl-6">
              <span className="font-tech text-[44px] leading-none font-normal text-[#0F8F6B]">
                {totalChunks || '—'}
              </span>
              <span className="text-xs font-medium text-[#4F586B]">
                Hybrid vector chunks
              </span>
            </div>
          </div>
        </section>

        {/* 4. GROUNDED ANSWER & SOURCE CLAUSE */}
        <section id="answer-view" className="scroll-mt-24 flex flex-col gap-6">
          {health && !health.neo4j_connected && (
            <div className="rounded-2xl border border-[#B8893B]/40 bg-[#FFEEDA]/70 px-5 py-3 text-xs text-[#432C00]">
              Neo4j graph database is currently paused — showing the bundled graph snapshot
              and answering queries in <strong>Vector-Only</strong> mode.
            </div>
          )}
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                {activeResponse
                  ? `Verified Synthesis · ${activeResponse.used_graph ? 'Hybrid GraphRAG' : 'Vector-Only'}`
                  : 'Verified Synthesis · Ready'}
              </span>
              <h2 className="font-editorial mt-1 text-[40px] leading-tight text-[#141A2B]">
                Grounded answer &amp; source clause
              </h2>
            </div>

            <button
              type="button"
              onClick={() => {
                setGraphDocFilter(activeResponse?.doc_filter ?? selectedDoc ?? null)
                scrollTo('knowledge-graph')
              }}
              className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-[#D8D2C5] bg-white px-4 py-2 text-sm font-medium text-[#141A2B] transition hover:border-[#B8893B]"
            >
              <GitBranch className="h-4 w-4 text-[#8A6420]" />
              Show in graph
            </button>
          </div>

          {loading ? (
            <div className="rounded-[20px] border border-[#E8E4DA] bg-white p-8 paper-shadow">
              <div className="flex items-center gap-3">
                <Loader2 className="h-5 w-5 animate-spin text-[#8A6420]" />
                <span className="font-editorial text-2xl text-[#141A2B]">
                  {LOADING_STAGES[loadingStage]}
                </span>
              </div>
              <div className="mt-5 grid grid-cols-4 gap-2">
                {LOADING_STAGES.map((stage, idx) => (
                  <div
                    key={stage}
                    className={`h-1 rounded-full transition-colors ${
                      idx <= loadingStage ? 'bg-[#B8893B]' : 'bg-[#EFECE4]'
                    }`}
                  />
                ))}
              </div>
            </div>
          ) : askError ? (
            <div className="rounded-[20px] border border-[#C4623F]/40 bg-[#FCEEE8] px-6 py-5 text-sm text-[#5C210E]">
              <strong>Query failed:</strong> {askError}
            </div>
          ) : activeResponse ? (
            <div className="grid grid-cols-1 items-stretch gap-6 lg:grid-cols-12">
              {/* Left: Answer Sheet */}
              <TiltCard className="flex flex-col justify-between gap-6 rounded-[20px] border border-[#E8E4DA] bg-white p-7 paper-shadow lg:col-span-7">
                <div className="flex flex-col gap-5">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E8E4DA] pb-4">
                    <div className="flex min-w-0 items-center gap-2.5">
                      <BadgeCheck className="h-5 w-5 shrink-0 text-[#8A6420]" />
                      <h3 className="truncate font-editorial text-[26px] leading-tight text-[#141A2B]">
                        {activeResponse.question}
                      </h3>
                    </div>
                    <span className="shrink-0 rounded-full bg-[#E6F7F1] px-3 py-1 font-tech text-[11px] font-medium text-[#003828]">
                      {activeResponse.sources.length} source
                      {activeResponse.sources.length === 1 ? '' : 's'}
                    </span>
                  </div>

                  <LexGraphAnswer
                    text={activeResponse.answer}
                    sources={activeResponse.sources}
                    activeCitationIndex={activeSourceIdx}
                    onSelectCitation={(cit, idx) => {
                      if (typeof idx === 'number' && idx >= 0) {
                        setActiveSourceIdx(idx)
                      } else {
                        setPdfCitation(cit)
                      }
                    }}
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E8E4DA] pt-4 font-tech text-[11px] text-[#4F586B]">
                  <span>
                    {activeResponse.model} · {formatLatency(activeResponse.latency_ms)} ·{' '}
                    {activeResponse.graph_facts.length} graph facts
                  </span>
                  <span className="text-[#8A6420]">
                    Click numbered chips to inspect clause
                  </span>
                </div>
              </TiltCard>

              {/* Right: Source Clause Sheet */}
              <TiltCard className="flex flex-col justify-between gap-5 rounded-[20px] border border-[#1F6FEB]/35 bg-white p-7 paper-shadow lg:col-span-5">
                {activeSource ? (
                  <>
                    <div className="flex flex-col gap-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="rounded-full bg-[#EDF0FF] px-3 py-1 font-tech text-[11px] font-medium text-[#002D6D]">
                          Source [{activeSource.rank}] · RRF #{activeSource.rrf_rank}
                        </span>
                        <span className="truncate font-tech text-[11px] text-[#4F586B]">
                          {shortDocName(activeSource.doc_name)}
                        </span>
                      </div>

                      {/* Source switcher pills */}
                      {activeResponse.sources.length > 1 && (
                        <div className="flex flex-wrap gap-1.5">
                          {activeResponse.sources.map((src, i) => (
                            <button
                              key={`${src.doc_name}-${src.page_number}-${src.rank}`}
                              type="button"
                              onClick={() => setActiveSourceIdx(i)}
                              className={`cursor-pointer rounded-full border px-2.5 py-0.5 font-tech text-[11px] transition ${
                                i === activeSourceIdx
                                  ? 'border-[#1F6FEB] bg-[#1F6FEB] text-white'
                                  : 'border-[#E8E4DA] bg-[#F7F5F0] text-[#4F586B] hover:border-[#1F6FEB]'
                              }`}
                            >
                              [{src.rank}] p.{src.page_number}
                            </button>
                          ))}
                        </div>
                      )}

                      <blockquote className="max-h-[260px] overflow-y-auto rounded-2xl border border-[#1F6FEB]/20 bg-[#EDF0FF]/45 p-4 text-[14px] leading-relaxed text-[#141A2B]">
                        {activeSource.text}
                      </blockquote>
                    </div>

                    <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E8E4DA] pt-3">
                      <div className="font-tech text-[11px] text-[#4F586B]">
                        Page {activeSource.page_number} · Rerank{' '}
                        <span className="font-medium text-[#003828]">
                          {activeSource.rerank_score.toFixed(3)}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          setPdfCitation({
                            doc_name: activeSource.doc_name,
                            page_number: activeSource.page_number,
                          })
                        }
                        className="inline-flex cursor-pointer items-center gap-1 font-tech text-[11px] font-medium text-[#1F6FEB] hover:underline"
                      >
                        Open PDF
                        <ExternalLink className="h-3 w-3" />
                      </button>
                    </footer>
                  </>
                ) : (
                  <div className="my-auto text-center text-sm text-[#4F586B]">
                    No matching source excerpts returned.
                  </div>
                )}
              </TiltCard>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="flex flex-col justify-center gap-4 rounded-[20px] border border-[#E8E4DA] bg-white p-8 paper-shadow lg:col-span-7">
                <span className="inline-flex w-fit items-center gap-2 rounded-full bg-[#FFEEDA] px-3 py-1 font-tech text-[11px] text-[#432C00]">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#B8893B]" />
                  Ready to query {documents.length || 5} indexed agreements
                </span>
                <p className="font-editorial text-[28px] leading-snug text-[#141A2B]">
                  Ask a compliance question above, or choose one of the quick prompts to
                  run live Hybrid GraphRAG synthesis.
                </p>
                <div className="flex flex-wrap gap-2 pt-1">
                  {SAMPLE_QUESTIONS.slice(0, 3).map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => void runAsk(q)}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#D8D2C5] bg-[#F7F5F0] px-3.5 py-1.5 text-xs font-medium text-[#141A2B] transition hover:border-[#B8893B] hover:bg-[#FFEEDA]"
                    >
                      <span>{q}</span>
                      <ArrowRight className="h-3 w-3 text-[#8A6420]" />
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex flex-col justify-between gap-4 rounded-[20px] border border-[#1F6FEB]/30 bg-white p-8 paper-shadow lg:col-span-5">
                <span className="w-fit rounded-full bg-[#EDF0FF] px-3 py-1 font-tech text-[11px] font-medium text-[#002D6D]">
                  Citation Inspector
                </span>
                <p className="text-sm leading-relaxed text-[#4F586B]">
                  When you run a query, every inline citation chip links to its exact
                  reranked PDF excerpt right here — with a one-click jump to the original
                  page.
                </p>
                <span className="font-tech text-[11px] text-[#6F7787]">
                  Dense (bge-small) + BM25 RRF + Cross-Encoder
                </span>
              </div>
            </div>
          )}
        </section>

        {/* 5. LIVING CONTRACT LIBRARY */}
        <section id="documents" className="scroll-mt-24 flex flex-col gap-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                Contract Repository · Live Qdrant Index
              </span>
              <h2 className="font-editorial mt-1 text-[40px] leading-tight text-[#141A2B]">
                Living contract library
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-2 rounded-full border border-[#E8E4DA] bg-white px-3.5 py-1.5">
                <Search className="h-3.5 w-3.5 text-[#6F7787]" />
                <input
                  type="text"
                  value={docSearch}
                  onChange={(e) => setDocSearch(e.target.value)}
                  placeholder="Filter contracts..."
                  aria-label="Filter contracts"
                  className="w-40 bg-transparent text-xs text-[#141A2B] outline-none placeholder:text-[#6F7787]"
                />
              </div>
              <select
                value={docSort}
                onChange={(e) => setDocSort(e.target.value as 'name' | 'chunks' | 'size')}
                aria-label="Sort contracts"
                className="cursor-pointer rounded-full border border-[#E8E4DA] bg-white px-3.5 py-1.5 text-xs font-medium text-[#141A2B] outline-none focus:border-[#B8893B]"
              >
                <option value="chunks">Sort: Most chunks</option>
                <option value="size">Sort: File size</option>
                <option value="name">Sort: Title A–Z</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
            {filteredDocuments.map((doc, idx) => (
              <TiltCard
                key={doc.doc_name}
                style={{ transform: `rotate(${DOC_TILTS[idx % DOC_TILTS.length]}deg)` }}
                className="flex flex-col justify-between gap-4 rounded-[20px] border border-[#E8E4DA] bg-white p-6 paper-shadow"
              >
                  <div className="flex items-center justify-between gap-2">
                  <span
                    className={`flex h-10 w-10 items-center justify-center rounded-xl ${DOC_BADGE_STYLES[idx % DOC_BADGE_STYLES.length]}`}
                  >
                    <FileText className="h-5 w-5" />
                  </span>
                  <div className="flex items-center gap-1.5">
                    {doc.is_uploaded && health?.upload_enabled !== false && (
                      <span className="inline-flex items-center rounded-full bg-[#FFEEDA] px-2.5 py-1 text-[11px] font-semibold text-[#432C00]">
                        Uploaded
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E6F7F1] px-2.5 py-1 text-[11px] font-semibold text-[#003828]">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#0F8F6B]" />
                      Indexed
                    </span>
                  </div>
                </div>

                <div>
                  <h3 className="font-editorial text-[26px] leading-snug text-[#141A2B]">
                    {shortDocName(doc.doc_name)}
                  </h3>
                  <p className="mt-1 text-xs text-[#4F586B]">
                    {formatDocSubtitle(doc.doc_name)}
                  </p>
                </div>

                <div className="flex items-center justify-between border-t border-[#E8E4DA] pt-3 font-tech text-[11px] text-[#4F586B]">
                  <span>{doc.chunk_count} chunks</span>
                  <span>PDF · {formatFileSize(doc.size_kb)}</span>
                </div>

                {doc.is_uploaded && health?.upload_enabled !== false && confirmDeleteDoc === doc.doc_name ? (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={deletingDoc === doc.doc_name}
                      onClick={() => void handleDeleteContract(doc.doc_name)}
                      className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-full bg-[#BA1A1A] px-3 py-1.5 text-xs font-medium text-white transition hover:bg-[#991515] disabled:opacity-50"
                    >
                      {deletingDoc === doc.doc_name ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Trash2 className="h-3 w-3" />
                      )}
                      Confirm Delete
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteDoc(null)}
                      className="inline-flex cursor-pointer items-center justify-center rounded-full border border-[#D8D2C5] bg-white px-3 py-1.5 text-xs font-medium text-[#4F586B] hover:border-[#141A2B]"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setPdfCitation({ doc_name: doc.doc_name, page_number: 1 })}
                      className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-full border border-[#D8D2C5] bg-[#F7F5F0] px-3 py-1.5 text-xs font-medium text-[#141A2B] transition hover:border-[#B8893B] hover:bg-[#FFEEDA]"
                    >
                      <ExternalLink className="h-3 w-3" />
                      Inspect PDF
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setGraphDocFilter(doc.doc_name)
                        scrollTo('knowledge-graph')
                      }}
                      className="inline-flex cursor-pointer items-center justify-center rounded-full border border-[#E8E4DA] bg-white px-3 py-1.5 text-xs font-medium text-[#1F6FEB] transition hover:border-[#1F6FEB]"
                    >
                      Graph
                    </button>
                    {doc.is_uploaded && health?.upload_enabled !== false && (
                      <button
                        type="button"
                        aria-label={`Delete ${doc.doc_name}`}
                        title="Delete uploaded contract"
                        onClick={() => setConfirmDeleteDoc(doc.doc_name)}
                        className="inline-flex cursor-pointer items-center justify-center rounded-full border border-[#E8E4DA] bg-white p-1.5 text-[#6F7787] transition hover:border-[#BA1A1A] hover:text-[#BA1A1A]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                )}
              </TiltCard>
            ))}

            {health?.upload_enabled === false ? (
              <div className="flex flex-col justify-center gap-3 rounded-[20px] border border-dashed border-[#D8D2C5] bg-[#FAF8F4]/90 p-7 text-center">
                <span className="mx-auto inline-flex items-center rounded-full bg-[#FFEEDA] px-3 py-1 font-tech text-[11px] font-medium text-[#432C00]">
                  Read-only demo
                </span>
                <p className="font-editorial text-[24px] leading-snug text-[#141A2B]">
                  Public contract showcase
                </p>
                <p className="text-xs leading-relaxed text-[#4F586B]">
                  Read-only public demo — exploring the 5 pre-indexed CUAD contracts. Run
                  locally to upload your own PDFs.
                </p>
              </div>
            ) : (
              <UploadContractCard
                onUploaded={(res) => {
                  void refreshCorpusData()
                  showToast(
                    'ok',
                    `Uploaded ${shortDocName(res.doc_name)} · ${res.chunk_count} chunks indexed`,
                  )
                }}
                onInspectPdf={(docName) =>
                  setPdfCitation({ doc_name: docName, page_number: 1 })
                }
                onAskAboutDoc={(docName) => {
                  setSelectedDoc(docName)
                  setQuestion(`Summarize the key obligations and termination terms in ${shortDocName(docName)}.`)
                  window.scrollTo({ top: 0, behavior: 'smooth' })
                  window.setTimeout(() => searchInputRef.current?.focus(), 220)
                }}
                onViewGraph={(docName) => {
                  setGraphDocFilter(docName)
                  scrollTo('knowledge-graph')
                }}
              />
            )}
          </div>
        </section>

        {/* 6. NEO4J OBSERVATORY (Live Interactive ForceGraph2D / ForceGraph3D) */}
        <section id="knowledge-graph" className="scroll-mt-24 flex flex-col gap-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                Neo4j Observatory · {graphLoading ? 'Loading…' : graphSourceLabel ?? 'Live'}
              </span>
              <h2 className="font-editorial mt-1 text-[40px] leading-tight text-[#141A2B]">
                Connected legal entities
              </h2>
            </div>

            <div className="flex items-center gap-2">
              <select
                value={graphDocFilter ?? ''}
                onChange={(e) => setGraphDocFilter(e.target.value || null)}
                aria-label="Filter graph by contract"
                className="cursor-pointer rounded-full border border-[#E8E4DA] bg-white px-3.5 py-2 text-xs font-medium text-[#141A2B] outline-none focus:border-[#B8893B]"
              >
                <option value="">All Contracts ({documents.length})</option>
                {documents.map((doc) => (
                  <option key={doc.doc_name} value={doc.doc_name}>
                    {shortDocName(doc.doc_name)}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <LexGraphCanvas
            nodes={graph?.nodes ?? []}
            edges={graph?.edges ?? []}
            mode={graphMode}
            onModeChange={setGraphMode}
            onOpenEvidence={(cit) => setPdfCitation(cit)}
            dataSource={graphSourceLabel}
            highlightedIds={subgraphNodeIds}
          />
        </section>

        {/* 7. SIDE-BY-SIDE CLAUSE COMPARE (Live from retrieved sources) */}
        <section id="clause-compare" className="scroll-mt-24 flex flex-col gap-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                Side-by-Side Excerpts · {activeResponse ? 'Live Results' : 'Sample Preview'}
              </span>
              <h2 className="font-editorial mt-1 text-[40px] leading-tight text-[#141A2B]">
                Clause compare
              </h2>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#FCEEE8] px-3.5 py-1 text-xs font-medium text-[#5C210E]">
              <GitCompareArrows className="h-3.5 w-3.5" />
              {activeResponse && activeResponse.sources.length >= 2
                ? 'Top 2 Reranked Excerpts'
                : 'Cross-Contract Comparison'}
            </span>
          </div>

          {activeResponse && activeResponse.sources.length >= 2 ? (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              {activeResponse.sources.slice(0, 2).map((src, i) => (
                <TiltCard
                  key={`${src.doc_name}-${src.page_number}-${i}`}
                  className={`flex flex-col gap-4 rounded-[20px] border bg-white p-7 paper-shadow ${
                    i === 0 ? 'border-[#E8E4DA]' : 'border-[#C4623F]/40'
                  }`}
                >
                  <div className="flex items-center justify-between border-b border-[#E8E4DA] pb-3">
                    <span className="font-editorial text-[26px] text-[#141A2B]">
                      {shortDocName(src.doc_name)} · p.{src.page_number}
                    </span>
                    <span
                      className={`rounded-full px-3 py-0.5 font-tech text-[11px] font-medium ${
                        i === 0
                          ? 'bg-[#EDF0FF] text-[#002D6D]'
                          : 'bg-[#FCEEE8] text-[#5C210E]'
                      }`}
                    >
                      Rank #{src.rank} · {src.rerank_score.toFixed(2)}
                    </span>
                  </div>
                  <p className="text-[14px] leading-relaxed text-[#141A2B]">{src.text}</p>
                  <button
                    type="button"
                    onClick={() =>
                      setPdfCitation({ doc_name: src.doc_name, page_number: src.page_number })
                    }
                    className="mt-auto inline-flex w-fit cursor-pointer items-center gap-1 font-tech text-[11px] font-medium text-[#1F6FEB] hover:underline"
                  >
                    Inspect original PDF page <ExternalLink className="h-3 w-3" />
                  </button>
                </TiltCard>
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <TiltCard className="flex flex-col gap-3 rounded-[20px] border border-[#E8E4DA] bg-white p-7 paper-shadow">
                <div className="flex items-center justify-between border-b border-[#E8E4DA] pb-3">
                  <span className="font-editorial text-[26px] text-[#141A2B]">
                    Sample · Clause A
                  </span>
                  <span className="rounded-full bg-[#EDF0FF] px-3 py-0.5 font-tech text-[11px] text-[#002D6D]">
                    60 Days
                  </span>
                </div>
                <p className="text-[14px] leading-relaxed text-[#4F586B]">
                  Run any compliance query above to automatically compare the top two
                  reranked contract excerpts side-by-side here.
                </p>
              </TiltCard>
              <TiltCard className="flex flex-col gap-3 rounded-[20px] border border-[#C4623F]/35 bg-white p-7 paper-shadow">
                <div className="flex items-center justify-between border-b border-[#E8E4DA] pb-3">
                  <span className="font-editorial text-[26px] text-[#141A2B]">
                    Sample · Clause B
                  </span>
                  <span className="rounded-full bg-[#FCEEE8] px-3 py-0.5 font-tech text-[11px] text-[#5C210E]">
                    90 Days
                  </span>
                </div>
                <p className="text-[14px] leading-relaxed text-[#4F586B]">
                  Asymmetric notice periods, survival tails, and liability caps appear
                  directly from your indexed CUAD PDFs with clickable page links.
                </p>
              </TiltCard>
            </div>
          )}
        </section>

        {/* 8. WORKSPACE ACTIVITY (Vertical Gold Timeline) */}
        <section id="activity" className="scroll-mt-24 flex flex-col gap-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                Audit Trail · Local Browser History
              </span>
              <h2 className="font-editorial mt-1 text-[40px] leading-tight text-[#141A2B]">
                Workspace activity
              </h2>
            </div>
            {activity.length > 0 && (
              <button
                type="button"
                onClick={() => setActivity([])}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#E8E4DA] bg-white px-3.5 py-1.5 text-xs font-medium text-[#4F586B] transition hover:border-[#C4623F] hover:text-[#5C210E]"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear history
              </button>
            )}
          </div>

          <div className="rounded-[20px] border border-[#E8E4DA] bg-white p-7 paper-shadow">
            {activity.length === 0 ? (
              <p className="py-6 text-center text-sm text-[#4F586B]">
                No queries recorded yet. Ask a question above to build your audit trail.
              </p>
            ) : (
              <ol className="relative flex flex-col gap-6 border-l-2 border-[#B8893B] pl-7">
                {activity.slice(0, 12).map((entry, idx) => (
                  <li key={entry.id} className="relative">
                    <span
                      className={`absolute top-1.5 -left-[35px] h-3 w-3 rounded-full border-2 border-white ${
                        idx % 3 === 0
                          ? 'bg-[#B8893B]'
                          : idx % 3 === 1
                            ? 'bg-[#1F6FEB]'
                            : 'bg-[#0F8F6B]'
                      }`}
                    />
                    <button
                      type="button"
                      onClick={() => {
                        setActiveResponse(entry.response)
                        setActiveSourceIdx(0)
                        scrollTo('answer-view')
                      }}
                      className="w-full cursor-pointer text-left transition hover:opacity-85"
                    >
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <p className="text-[16px] font-semibold text-[#141A2B]">
                          {entry.response.question}
                        </p>
                        <span className="font-tech text-[11px] text-[#4F586B]">
                          {new Date(entry.timestamp).toLocaleString()}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-[#4F586B]">
                        {entry.response.used_graph ? 'Hybrid GraphRAG' : 'Vector-Only'} ·{' '}
                        {entry.response.sources.length} sources ·{' '}
                        {entry.response.graph_facts.length} graph facts ·{' '}
                        {formatLatency(entry.response.latency_ms)}
                      </p>
                    </button>
                  </li>
                ))}
              </ol>
            )}
          </div>
        </section>
      </main>

      {/* FOOTER */}
      <footer className="relative z-10 border-t border-[#E8E4DA] bg-[#F7F5F0]/85 px-6 py-7">
        <div className="mx-auto flex max-w-[1320px] flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2 text-xs text-[#4F586B]">
            <span className="font-semibold tracking-wider text-[#141A2B]">LEXGRAPH</span>
            <span className="text-[#D8D2C5]">·</span>
            <span>Living legal paper · Powered by Qdrant, Neo4j &amp; Gemini</span>
          </div>
          <p className="font-tech text-[11px] text-[#4F586B]">
            Not legal advice. Verify every extracted clause against the executed original.
          </p>
        </div>
      </footer>

      {/* Back to top */}
      <button
        type="button"
        aria-label="Back to top"
        onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
        className={`glass-pill fixed right-6 bottom-6 z-40 flex h-11 w-11 cursor-pointer items-center justify-center rounded-full text-[#8A6420] transition-opacity ${
          showBackToTop ? 'opacity-100' : 'pointer-events-none opacity-0'
        }`}
      >
        <ArrowUp className="h-4 w-4" />
      </button>

      {/* Light-Themed PDF Viewer Modal */}
      <LexGraphPdfModal
        citation={pdfCitation}
        onClose={() => setPdfCitation(null)}
        onChangePage={(pageNumber) => {
          if (pdfCitation) setPdfCitation({ ...pdfCitation, page_number: pageNumber })
        }}
      />
    </div>
  )
}
