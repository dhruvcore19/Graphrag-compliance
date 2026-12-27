import { useEffect, useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Maximize2,
  Minimize2,
  X,
} from 'lucide-react'
import { buildPdfUrl, formatDocSubtitle, shortDocName } from '../api'
import type { CitationRef, SourceChunk } from '../types'

interface PdfInspectorProps {
  citation: CitationRef | null
  sources?: SourceChunk[]
  onChangePage: (pageNumber: number) => void
  onClose?: () => void
  expanded?: boolean
  onToggleExpand?: () => void
}

export function PdfInspector({
  citation,
  sources = [],
  onChangePage,
  onClose,
  expanded = false,
  onToggleExpand,
}: PdfInspectorProps) {
  const [pageInput, setPageInput] = useState('')

  useEffect(() => {
    setPageInput(citation ? String(citation.page_number || 1) : '')
  }, [citation])

  if (!citation) {
    return (
      <div className="flex h-full min-h-[260px] flex-col items-center justify-center px-6 text-center">
        <p className="text-sm font-medium text-[#F4F2ED]">No document selected</p>
        <p className="mt-1.5 max-w-[240px] text-xs leading-relaxed text-[#9A9DA5]">
          Click any gold citation chip, evidence row, or knowledge graph edge to inspect the exact contract page.
        </p>
      </div>
    )
  }

  const currentPage = Math.max(1, citation.page_number || 1)
  const pdfUrl = buildPdfUrl(citation.doc_name, currentPage)
  const matchingSources = sources.filter(
    (s) => s.doc_name === citation.doc_name && s.page_number === currentPage,
  )

  const commitPageInput = () => {
    const parsed = Number.parseInt(pageInput, 10)
    if (!Number.isNaN(parsed) && parsed >= 1) {
      onChangePage(parsed)
    } else {
      setPageInput(String(currentPage))
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#131519]">
      {/* Toolbar */}
      <div className="shrink-0 border-b border-white/[0.08] px-3.5 py-2.5">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="truncate text-xs font-semibold text-[#F4F2ED]">
              {shortDocName(citation.doc_name)}
            </div>
            <div className="mt-0.5 truncate font-tech text-[10px] text-[#9A9DA5]">
              {formatDocSubtitle(citation.doc_name)}
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            <a
              href={pdfUrl}
              target="_blank"
              rel="noreferrer"
              title="Open full PDF in new tab"
              className="inline-flex items-center gap-1 rounded border border-white/[0.1] bg-[#191C21] px-2 py-1 text-[11px] text-[#F4F2ED] transition hover:border-[#C9A66B]/45 hover:text-[#C9A66B]"
            >
              <span className="hidden sm:inline">Open PDF</span>
              <ExternalLink className="h-3 w-3" />
            </a>
            {onToggleExpand && (
              <button
                type="button"
                onClick={onToggleExpand}
                title={expanded ? 'Exit expanded view' : 'Expand PDF inspector'}
                aria-label={expanded ? 'Exit expanded view' : 'Expand PDF inspector'}
                className="rounded border border-white/[0.08] p-1 text-[#9A9DA5] transition hover:bg-white/[0.06] hover:text-[#F4F2ED]"
              >
                {expanded ? (
                  <Minimize2 className="h-3.5 w-3.5" />
                ) : (
                  <Maximize2 className="h-3.5 w-3.5" />
                )}
              </button>
            )}
            {onClose && (
              <button
                type="button"
                onClick={onClose}
                title="Close PDF inspector"
                aria-label="Close PDF inspector"
                className="rounded border border-white/[0.08] p-1 text-[#9A9DA5] transition hover:bg-white/[0.06] hover:text-[#F4F2ED]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Page navigation */}
        <div className="mt-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={currentPage <= 1}
              onClick={() => onChangePage(Math.max(1, currentPage - 1))}
              aria-label="Previous page"
              className="rounded border border-white/[0.08] bg-[#0C0D0F] p-1 text-[#9A9DA5] transition hover:text-[#F4F2ED] disabled:cursor-not-allowed disabled:opacity-35"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <div className="flex items-center gap-1.5 px-1 font-tech text-[11px] text-[#9A9DA5]">
              <span>Page</span>
              <input
                type="number"
                min={1}
                aria-label="Page number"
                value={pageInput}
                onChange={(e) => setPageInput(e.target.value)}
                onBlur={commitPageInput}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') commitPageInput()
                }}
                className="w-12 rounded border border-white/[0.1] bg-[#0C0D0F] px-1.5 py-0.5 text-center font-tech text-[11px] text-[#C9A66B] outline-none focus:border-[#C9A66B]/60"
              />
            </div>
            <button
              type="button"
              onClick={() => onChangePage(currentPage + 1)}
              aria-label="Next page"
              className="rounded border border-white/[0.08] bg-[#0C0D0F] p-1 text-[#9A9DA5] transition hover:text-[#F4F2ED]"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <span
            className="max-w-[160px] truncate font-tech text-[10px] text-[#6E727C]"
            title={citation.doc_name}
          >
            {citation.doc_name}
          </span>
        </div>
      </div>

      {/* Matching excerpt strip (collapsible/scrollable if present) */}
      {matchingSources.length > 0 && (
        <div className="max-h-36 shrink-0 overflow-y-auto border-b border-white/[0.08] bg-[#0C0D0F]/70 px-3.5 py-2.5">
          <div className="mb-1.5 flex items-center justify-between font-tech text-[10px] uppercase tracking-wider text-[#C9A66B]">
            <span>Matched Evidence · p.{currentPage}</span>
            <span className="text-[#34D399]">
              {matchingSources.length} {matchingSources.length === 1 ? 'excerpt' : 'excerpts'}
            </span>
          </div>
          <div className="space-y-2">
            {matchingSources.map((src) => (
              <div
                key={`pdf-match-${src.rank}`}
                className="border-l-2 border-[#C9A66B]/60 pl-2.5 text-[11px] leading-relaxed text-[#D6D3CB]"
              >
                <div className="mb-0.5 font-tech text-[10px] text-[#9A9DA5]">
                  Rank #{src.rank} · score{' '}
                  <span className="text-[#34D399]">
                    {src.rerank_score >= 0 ? '+' : ''}
                    {src.rerank_score.toFixed(2)}
                  </span>{' '}
                  · RRF #{src.rrf_rank}
                </div>
                {src.text}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Embedded PDF */}
      <div className="relative min-h-[300px] flex-1 bg-[#0C0D0F]">
        <iframe
          key={`${citation.doc_name}-${currentPage}`}
          src={pdfUrl}
          title={`${citation.doc_name} page ${currentPage}`}
          className="h-full w-full border-0"
        />
      </div>
    </div>
  )
}
