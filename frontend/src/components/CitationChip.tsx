import { useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { ArrowUpRight, FileText } from 'lucide-react'
import { shortDocName } from '../api'
import type { CitationRef, SourceChunk } from '../types'

interface CitationChipProps {
  docName: string
  pageNumber: number
  sources?: SourceChunk[]
  onOpen: (citation: CitationRef) => void
}

export function CitationChip({
  docName,
  pageNumber,
  sources = [],
  onOpen,
}: CitationChipProps) {
  const [hovered, setHovered] = useState(false)
  const leaveTimer = useRef<number | null>(null)

  const matchedSource = sources.find(
    (s) => s.doc_name === docName && s.page_number === pageNumber,
  )

  const openHover = () => {
    if (leaveTimer.current) {
      window.clearTimeout(leaveTimer.current)
      leaveTimer.current = null
    }
    setHovered(true)
  }

  const closeHover = () => {
    leaveTimer.current = window.setTimeout(() => setHovered(false), 120)
  }

  return (
    <span
      className="relative inline-block align-baseline"
      onMouseEnter={openHover}
      onMouseLeave={closeHover}
    >
      <button
        type="button"
        onClick={() => onOpen({ doc_name: docName, page_number: pageNumber })}
        onFocus={openHover}
        onBlur={closeHover}
        className="mx-0.5 inline-flex items-center gap-1 rounded border border-[#C9A66B]/30 bg-[#C9A66B]/[0.09] px-1.5 py-[1px] font-tech text-[11px] font-medium leading-[1.35] text-[#C9A66B] transition hover:border-[#C9A66B]/60 hover:bg-[#C9A66B]/[0.16]"
      >
        <FileText className="h-2.5 w-2.5 shrink-0 opacity-85" />
        <span>
          {shortDocName(docName)} · p.{pageNumber}
        </span>
      </button>

      <AnimatePresence>
        {hovered && (
          <motion.span
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 3 }}
            transition={{ duration: 0.14, ease: 'easeOut' }}
            className="absolute bottom-full left-1/2 z-40 mb-2 block w-72 -translate-x-1/2 rounded-lg border border-white/[0.12] bg-[#191C21] p-3 text-left font-sans shadow-2xl shadow-black/75"
          >
            <span className="flex items-start justify-between gap-2">
              <span className="block min-w-0">
                <span className="block truncate text-xs font-semibold text-[#F4F2ED]">
                  {shortDocName(docName)}
                </span>
                <span className="mt-0.5 block truncate font-tech text-[10px] text-[#9A9DA5]">
                  {docName}
                </span>
              </span>
              <span className="shrink-0 rounded border border-[#C9A66B]/30 bg-[#C9A66B]/10 px-1.5 py-0.5 font-tech text-[10px] text-[#C9A66B]">
                p.{pageNumber}
              </span>
            </span>

            {matchedSource ? (
              <span className="mt-2 block border-t border-white/[0.08] pt-2">
                <span className="mb-1 flex items-center justify-between font-tech text-[10px] text-[#9A9DA5]">
                  <span className="text-[#34D399]">Verified chunk #{matchedSource.rank}</span>
                  <span>
                    score {matchedSource.rerank_score >= 0 ? '+' : ''}
                    {matchedSource.rerank_score.toFixed(2)}
                  </span>
                </span>
                <span className="line-clamp-3 block text-[11px] leading-snug text-[#D6D3CB]">
                  {matchedSource.text}
                </span>
              </span>
            ) : (
              <span className="mt-2 block border-t border-white/[0.08] pt-2 text-[11px] text-[#9A9DA5]">
                Referenced via knowledge graph or document citation.
              </span>
            )}

            <button
              type="button"
              onClick={() => {
                setHovered(false)
                onOpen({ doc_name: docName, page_number: pageNumber })
              }}
              className="mt-2.5 flex w-full items-center justify-between rounded-md border border-[#C9A66B]/30 bg-[#C9A66B]/10 px-2.5 py-1.5 text-[11px] font-medium text-[#C9A66B] transition hover:bg-[#C9A66B]/20"
            >
              <span>Open evidence</span>
              <ArrowUpRight className="h-3 w-3" />
            </button>
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  )
}
