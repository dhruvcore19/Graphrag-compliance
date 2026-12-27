import { lazy, Suspense, useEffect, useState } from 'react'
import { AlertCircle, ChevronDown, Loader2, RefreshCw } from 'lucide-react'
import { fetchGraph, shortDocName } from '../api'
import type {
  CitationRef,
  DocumentItem,
  GraphRenderMode,
  GraphResponse,
} from '../types'

const LazyKnowledgeGraphView = lazy(() => import('./KnowledgeGraphView'))

interface GraphExplorerViewProps {
  documents: DocumentItem[]
  selectedDoc: string | null
  onSelectDoc: (docName: string | null) => void
  mode: GraphRenderMode
  onModeChange: (mode: GraphRenderMode) => void
  onOpenEvidence: (citation: CitationRef) => void
}

export function GraphExplorerView({
  documents,
  selectedDoc,
  onSelectDoc,
  mode,
  onModeChange,
  onOpenEvidence,
}: GraphExplorerViewProps) {
  const [graph, setGraph] = useState<GraphResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [limit, setLimit] = useState(150)
  const [reloadTick, setReloadTick] = useState(0)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError(null)
    fetchGraph(selectedDoc, limit)
      .then((res) => {
        if (active) setGraph(res)
      })
      .catch((err: Error) => {
        if (active) {
          setGraph(null)
          setError(err.message)
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [selectedDoc, limit, reloadTick])

  const sourceLabel =
    graph?.source === 'neo4j'
      ? 'Neo4j Live'
      : graph?.source === 'local_json'
        ? 'Local JSON Fallback'
        : graph?.source === 'unavailable'
          ? 'Unavailable'
          : undefined

  return (
    <div className="mx-auto flex h-[620px] max-w-[1440px] flex-col px-4 py-5 sm:h-[720px] sm:px-6">
      {/* Header row */}
      <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-editorial text-3xl tracking-tight text-[#F4F2ED] sm:text-4xl">
            Knowledge Graph Explorer
          </h1>
          <p className="mt-1 text-sm text-[#9A9DA5]">
            Spatial view of contracts, parties, clauses, requirements, and verified evidence links.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Contract selector */}
          <div className="relative">
            <select
              aria-label="Filter graph by contract"
              value={selectedDoc ?? ''}
              onChange={(e) => onSelectDoc(e.target.value || null)}
              className="appearance-none rounded-lg border border-white/[0.1] bg-[#131519] py-2 pr-8 pl-3 text-xs text-[#F4F2ED] outline-none transition hover:border-white/[0.18] focus:border-[#C9A66B]/60"
            >
              <option value="">All Contracts ({documents.length})</option>
              {documents.map((d) => (
                <option key={d.doc_name} value={d.doc_name}>
                  {shortDocName(d.doc_name)}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[#9A9DA5]" />
          </div>

          {/* Edge limit selector */}
          <div className="relative">
            <select
              aria-label="Relationship limit"
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="appearance-none rounded-lg border border-white/[0.1] bg-[#131519] py-2 pr-8 pl-3 font-tech text-xs text-[#F4F2ED] outline-none transition hover:border-white/[0.18] focus:border-[#C9A66B]/60"
            >
              <option value={60}>Limit 60</option>
              <option value={150}>Limit 150</option>
              <option value={300}>Limit 300</option>
            </select>
            <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[#9A9DA5]" />
          </div>

          <button
            type="button"
            onClick={() => setReloadTick((t) => t + 1)}
            aria-label="Reload graph"
            title="Reload graph from backend"
            className="rounded-lg border border-white/[0.1] bg-[#131519] p-2 text-[#9A9DA5] transition hover:border-white/[0.18] hover:text-[#F4F2ED]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Graph Canvas Container */}
      <div className="relative min-h-[420px] flex-1 overflow-hidden rounded-xl border border-white/[0.08] bg-[#0C0D0F]">
        {loading && !graph ? (
          <div className="flex h-full items-center justify-center gap-2.5 text-sm text-[#9A9DA5]">
            <Loader2 className="h-4 w-4 animate-spin text-[#38BDF8]" />
            <span>Loading graph relationships…</span>
          </div>
        ) : error ? (
          <div className="flex h-full flex-col items-center justify-center px-6 text-center">
            <AlertCircle className="h-6 w-6 text-rose-400" />
            <p className="mt-2 text-sm font-medium text-[#F4F2ED]">
              Could not load knowledge graph
            </p>
            <p className="mt-1 max-w-md text-xs text-[#9A9DA5]">{error}</p>
            <button
              type="button"
              onClick={() => setReloadTick((t) => t + 1)}
              className="mt-4 rounded-md border border-white/[0.12] bg-[#131519] px-3 py-1.5 text-xs text-[#F4F2ED] transition hover:bg-[#191C21]"
            >
              Retry
            </button>
          </div>
        ) : graph ? (
          <Suspense
            fallback={
              <div className="flex h-full items-center justify-center gap-2.5 text-sm text-[#9A9DA5]">
                <Loader2 className="h-4 w-4 animate-spin text-[#38BDF8]" />
                <span>Initializing graph renderer…</span>
              </div>
            }
          >
            <LazyKnowledgeGraphView
              nodes={graph.nodes}
              edges={graph.edges}
              mode={mode}
              onModeChange={onModeChange}
              onOpenEvidence={onOpenEvidence}
              dataSourceLabel={sourceLabel}
            />
          </Suspense>
        ) : null}
      </div>
    </div>
  )
}
