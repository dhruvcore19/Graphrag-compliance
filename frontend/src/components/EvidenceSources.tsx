import { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { ArrowUpRight, ChevronDown, FileCheck2 } from 'lucide-react'
import { shortDocName } from '../api'
import type { CitationRef, SourceChunk } from '../types'

interface EvidenceSourcesProps {
  sources: SourceChunk[]
  onSelectSource: (citation: CitationRef) => void
  defaultOpen?: boolean
}

function normalizeScore(score: number, min: number, max: number): number {
  if (max <= min) return score >= 0 ? 0.78 : 0.35
  const ratio = (score - min) / (max - min)
  return Math.max(0.18, Math.min(1, 0.25 + ratio * 0.75))
}

export function EvidenceSources({
  sources,
  onSelectSource,
  defaultOpen = true,
}: EvidenceSourcesProps) {
  const [open, setOpen] = useState(defaultOpen)

  if (sources.length === 0) return null

  const scores = sources.map((s) => s.rerank_score)
  const minScore = Math.min(...scores)
  const maxScore = Math.max(...scores)

  return (
    <section className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#131519]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-white/[0.025]"
      >
        <span className="flex items-center gap-2.5">
          <FileCheck2 className="h-4 w-4 text-[#34D399]" />
          <span className="text-[13px] font-medium text-[#F4F2ED]">
            Evidence &amp; Sources
          </span>
          <span className="rounded bg-white/[0.05] px-1.5 py-0.5 font-tech text-[10px] text-[#9A9DA5]">
            {sources.length}
          </span>
        </span>
        <ChevronDown
          className={`h-4 w-4 text-[#9A9DA5] transition-transform duration-200 ${
            open ? 'rotate-180' : ''
          }`}
        />
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden border-t border-white/[0.08]"
          >
            <div className="divide-y divide-white/[0.06]">
              {sources.map((src, idx) => {
                const barWidth = normalizeScore(src.rerank_score, minScore, maxScore)
                return (
                  <button
                    key={`${src.doc_name}-${src.page_number}-${src.rank}`}
                    type="button"
                    onClick={() =>
                      onSelectSource({
                        doc_name: src.doc_name,
                        page_number: src.page_number,
                      })
                    }
                    className="group flex w-full flex-col gap-2 px-4 py-3 text-left transition hover:bg-[#191C21]/75 sm:flex-row sm:items-center sm:gap-4"
                  >
                    {/* Rank + Doc */}
                    <div className="flex shrink-0 items-center gap-3 sm:w-[190px]">
                      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded border border-white/[0.1] bg-[#0C0D0F] font-tech text-[11px] text-[#C9A66B]">
                        {src.rank}
                      </span>
                      <div className="min-w-0">
                        <div className="truncate text-xs font-medium text-[#F4F2ED] group-hover:text-[#C9A66B] transition-colors">
                          {shortDocName(src.doc_name)}
                        </div>
                        <div className="font-tech text-[10px] text-[#9A9DA5]">
                          Page {src.page_number} · RRF #{src.rrf_rank}
                        </div>
                      </div>
                    </div>

                    {/* Excerpt */}
                    <p className="min-w-0 flex-1 line-clamp-2 text-xs leading-relaxed text-[#9A9DA5] group-hover:text-[#D6D3CB]">
                      {src.text}
                    </p>

                    {/* Score indicator + open */}
                    <div className="flex shrink-0 items-center gap-3 sm:w-[132px] sm:justify-end">
                      <div className="flex flex-col items-end gap-1">
                        <span className="font-tech text-[11px] font-medium text-[#34D399]">
                          {src.rerank_score >= 0 ? '+' : ''}
                          {src.rerank_score.toFixed(2)}
                        </span>
                        <div className="h-[3px] w-16 overflow-hidden rounded-full bg-white/[0.08]">
                          <motion.div
                            initial={{ scaleX: 0 }}
                            animate={{ scaleX: barWidth }}
                            transition={{
                              duration: 0.45,
                              delay: idx * 0.05,
                              ease: [0.22, 1, 0.36, 1],
                            }}
                            style={{ transformOrigin: 'left' }}
                            className="h-full w-full rounded-full bg-[#34D399]"
                          />
                        </div>
                      </div>
                      <ArrowUpRight className="h-3.5 w-3.5 text-[#6E727C] transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[#C9A66B]" />
                    </div>
                  </button>
                )
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  )
}
