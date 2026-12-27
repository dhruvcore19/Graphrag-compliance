import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, ExternalLink, FileText, X } from 'lucide-react'
import { buildPdfUrl, shortDocName } from '../api'
import type { CitationRef } from '../types'

interface LexGraphPdfModalProps {
  citation: CitationRef | null
  onClose: () => void
  onChangePage: (pageNumber: number) => void
}

export function LexGraphPdfModal({
  citation,
  onClose,
  onChangePage,
}: LexGraphPdfModalProps) {
  const [pageInput, setPageInput] = useState('1')

  useEffect(() => {
    if (citation) {
      setPageInput(String(citation.page_number || 1))
    }
  }, [citation])

  useEffect(() => {
    if (!citation) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [citation, onClose])

  if (!citation) return null

  const pdfUrl = buildPdfUrl(citation.doc_name, citation.page_number)
  const page = Math.max(1, citation.page_number || 1)

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#141A2B]/45 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={`PDF viewer for ${citation.doc_name}`}
      onClick={onClose}
    >
      <div
        className="flex h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-[20px] border border-[#E8E4DA] bg-white paper-shadow"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E8E4DA] bg-[#F7F5F0] px-5 py-3">
          <div className="flex min-w-0 items-center gap-3">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#FFEEDA] text-[#432C00]">
              <FileText className="h-4 w-4" />
            </span>
            <div className="min-w-0">
              <div className="truncate font-editorial text-xl leading-tight text-[#141A2B]">
                {shortDocName(citation.doc_name)}
              </div>
              <div className="truncate font-tech text-[11px] text-[#4F586B]">
                {citation.doc_name}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="inline-flex items-center gap-1 rounded-full border border-[#D8D2C5] bg-white px-2 py-1">
              <button
                type="button"
                aria-label="Previous page"
                disabled={page <= 1}
                onClick={() => onChangePage(Math.max(1, page - 1))}
                className="cursor-pointer rounded-full p-1 text-[#4F586B] hover:bg-[#EFECE4] hover:text-[#141A2B] disabled:opacity-35"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  const parsed = Number.parseInt(pageInput, 10)
                  if (!Number.isNaN(parsed) && parsed > 0) onChangePage(parsed)
                }}
                className="flex items-center gap-1 font-tech text-xs text-[#4F586B]"
              >
                <span>p.</span>
                <input
                  value={pageInput}
                  onChange={(e) => setPageInput(e.target.value)}
                  aria-label="Page number"
                  className="w-10 rounded border border-[#E8E4DA] bg-[#F7F5F0] px-1 py-0.5 text-center text-xs text-[#141A2B] outline-none focus:border-[#B8893B]"
                />
              </form>
              <button
                type="button"
                aria-label="Next page"
                onClick={() => onChangePage(page + 1)}
                className="cursor-pointer rounded-full p-1 text-[#4F586B] hover:bg-[#EFECE4] hover:text-[#141A2B]"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>

            <a
              href={pdfUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-full border border-[#D8D2C5] bg-white px-3 py-1.5 text-xs font-medium text-[#141A2B] transition hover:border-[#B8893B]"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              New tab
            </a>

            <button
              type="button"
              aria-label="Close PDF viewer"
              onClick={onClose}
              className="inline-flex cursor-pointer items-center justify-center rounded-full border border-[#D8D2C5] bg-white p-1.5 text-[#4F586B] transition hover:border-[#141A2B] hover:text-[#141A2B]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Embedded PDF */}
        <div className="min-h-0 flex-1 bg-[#EFECE4]">
          <iframe
            key={pdfUrl}
            src={pdfUrl}
            title={citation.doc_name}
            className="h-full w-full border-0"
          />
        </div>
      </div>
    </div>
  )
}
