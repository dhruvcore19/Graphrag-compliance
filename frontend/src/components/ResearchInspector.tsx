import { lazy, Suspense } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { FileText, Loader2, Network, X } from 'lucide-react'
import { shortDocName } from '../api'
import { PdfInspector } from './PdfInspector'
import type {
  AskResponse,
  CitationRef,
  GraphRenderMode,
} from '../types'

const LazyKnowledgeGraphView = lazy(() => import('./KnowledgeGraphView'))

interface ResearchInspectorProps {
  activeResponse: AskResponse
  tab: 'graph' | 'pdf'
  onTabChange: (tab: 'graph' | 'pdf') => void
  citation: CitationRef | null
  onSelectCitation: (citation: CitationRef) => void
  onChangePdfPage: (pageNumber: number) => void
  graphMode: GraphRenderMode
  onGraphModeChange: (mode: GraphRenderMode) => void
  onExpandPdf: () => void
  mobileOpen: boolean
  onCloseMobile: () => void
}

function InspectorBody({
  activeResponse,
  tab,
  onTabChange,
  citation,
  onSelectCitation,
  onChangePdfPage,
  graphMode,
  onGraphModeChange,
  onExpandPdf,
  onCloseMobile,
}: Omit<ResearchInspectorProps, 'mobileOpen'>) {
  const { subgraph, graph_facts, sources, used_graph } = activeResponse

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#131519]">
      {/* Tab bar */}
      <div className="flex shrink-0 items-center justify-between border-b border-white/[0.08] px-3 py-2">
        <div className="flex flex-1 items-center gap-1 rounded-md bg-[#0C0D0F] p-0.5">
          <button
            type="button"
            onClick={() => onTabChange('graph')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded px-2.5 py-1.5 text-xs font-medium transition ${
              tab === 'graph'
                ? 'bg-[#191C21] text-[#38BDF8]'
                : 'text-[#9A9DA5] hover:text-[#F4F2ED]'
            }`}
          >
            <Network className="h-3.5 w-3.5" />
            <span>Graph</span>
            <span className="font-tech text-[10px] opacity-75">
              {subgraph.edges.length}
            </span>
          </button>
          <button
            type="button"
            onClick={() => onTabChange('pdf')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded px-2.5 py-1.5 text-xs font-medium transition ${
              tab === 'pdf'
                ? 'bg-[#191C21] text-[#C9A66B]'
                : 'text-[#9A9DA5] hover:text-[#F4F2ED]'
            }`}
          >
            <FileText className="h-3.5 w-3.5" />
            <span>PDF Evidence</span>
          </button>
        </div>

        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close inspector"
            className="ml-2 rounded p-1.5 text-[#9A9DA5] transition hover:bg-white/[0.06] hover:text-[#F4F2ED] lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Tab Content */}
      {tab === 'graph' ? (
        <div className="flex min-h-0 flex-1 flex-col">
          {/* Embedded compact interactive graph */}
          <div className="h-[340px] shrink-0 border-b border-white/[0.08] bg-[#0C0D0F]">
            {used_graph && subgraph.nodes.length > 0 ? (
              <Suspense
                fallback={
                  <div className="flex h-full items-center justify-center gap-2 text-xs text-[#9A9DA5]">
                    <Loader2 className="h-4 w-4 animate-spin text-[#38BDF8]" />
                    <span>Loading graph engine…</span>
                  </div>
                }
              >
                <LazyKnowledgeGraphView
                  nodes={subgraph.nodes}
                  edges={subgraph.edges}
                  mode={graphMode}
                  onModeChange={onGraphModeChange}
                  onOpenEvidence={onSelectCitation}
                  compact
                  showCategoryFilters={false}
                />
              </Suspense>
            ) : (
              <div className="flex h-full flex-col items-center justify-center px-6 text-center">
                <Network className="h-5 w-5 text-[#6E727C]" />
                <p className="mt-2 text-xs font-medium text-[#F4F2ED]">
                  {used_graph ? 'No graph facts matched' : 'Vector-Only mode active'}
                </p>
                <p className="mt-1 text-[11px] text-[#9A9DA5]">
                  {used_graph
                    ? 'No 1–2 hop relationships were returned for this query.'
                    : 'Switch to Hybrid GraphRAG to surface linked Neo4j clauses.'}
                </p>
              </div>
            )}
          </div>

          {/* Graph relationships list */}
          <div className="min-h-0 flex-1 overflow-y-auto px-3.5 py-3">
            <div className="mb-2 flex items-center justify-between font-tech text-[10px] uppercase tracking-wider text-[#6E727C]">
              <span>Linked Relationships</span>
              <span>{graph_facts.length}</span>
            </div>

            {graph_facts.length === 0 ? (
              <p className="text-xs text-[#9A9DA5]">
                No linked relationships for this answer.
              </p>
            ) : (
              <div className="space-y-2">
                {graph_facts.map((fact, idx) => (
                  <button
                    key={`${fact.source_id}-${fact.relation}-${fact.target_id}-${idx}`}
                    type="button"
                    onClick={() =>
                      onSelectCitation({
                        doc_name: fact.doc_name,
                        page_number: fact.page_number,
                      })
                    }
                    className="w-full rounded-lg border border-white/[0.06] bg-[#0C0D0F]/75 p-2.5 text-left transition hover:border-[#38BDF8]/35 hover:bg-[#191C21]"
                  >
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span className="font-medium text-[#F4F2ED]">
                        {fact.source_name}
                      </span>
                      <span className="rounded bg-[#38BDF8]/10 px-1.5 py-0.5 font-tech text-[9px] text-[#38BDF8]">
                        {fact.relation}
                      </span>
                      <span className="font-medium text-[#F4F2ED]">
                        {fact.target_name}
                      </span>
                    </div>
                    {fact.evidence && (
                      <p className="mt-1.5 text-[11px] leading-snug text-[#9A9DA5]">
                        “{fact.evidence}”
                      </p>
                    )}
                    <div className="mt-1.5 font-tech text-[10px] text-[#C9A66B]">
                      {shortDocName(fact.doc_name)} · p.{fact.page_number}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="min-h-0 flex-1">
          <PdfInspector
            citation={citation}
            sources={sources}
            onChangePage={onChangePdfPage}
            onToggleExpand={onExpandPdf}
          />
        </div>
      )}
    </div>
  )
}

export function ResearchInspector(props: ResearchInspectorProps) {
  return (
    <>
      {/* Desktop docked right inspector */}
      <aside className="hidden min-h-0 overflow-hidden rounded-xl border border-white/[0.08] lg:sticky lg:top-[76px] lg:flex lg:h-[calc(100vh-96px)] lg:flex-col">
        <InspectorBody {...props} />
      </aside>

      {/* Mobile / tablet slide-over drawer */}
      <AnimatePresence>
        {props.mobileOpen && (
          <div className="fixed inset-0 z-50 flex justify-end lg:hidden" role="dialog" aria-modal="true">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16 }}
              onClick={props.onCloseMobile}
              className="absolute inset-0 bg-black/65 backdrop-blur-[2px]"
            />
            <motion.aside
              initial={{ x: '100%' }}
              animate={{ x: 0 }}
              exit={{ x: '100%' }}
              transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
              className="relative z-10 h-full w-full max-w-[440px] border-l border-white/[0.1] bg-[#131519] shadow-2xl"
            >
              <InspectorBody {...props} />
            </motion.aside>
          </div>
        )}
      </AnimatePresence>
    </>
  )
}
