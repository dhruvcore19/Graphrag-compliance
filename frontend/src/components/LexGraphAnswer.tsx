import React, { useMemo } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { shortDocName } from '../api'
import type { CitationRef, SourceChunk } from '../types'

interface LexGraphAnswerProps {
  text: string
  sources: SourceChunk[]
  activeCitationIndex: number | null
  onSelectCitation: (citation: CitationRef, sourceIndex?: number) => void
}

const CITATION_REGEX = /\[([^\]\n]+?,\s*(?:Pages?|pp?\.?)\s*\d+(?:\s*[-–]\s*\d+)?)\]/gi

function resolveDocName(rawDoc: string, sources: SourceChunk[]): string {
  const cleaned = rawDoc.trim().replace(/^["'`]|["'`]$/g, '')
  const exact = sources.find((s) => s.doc_name.toLowerCase() === cleaned.toLowerCase())
  if (exact) return exact.doc_name
  const fuzzy = sources.find(
    (s) =>
      s.doc_name.toLowerCase().includes(cleaned.toLowerCase()) ||
      shortDocName(s.doc_name).toLowerCase() === cleaned.toLowerCase(),
  )
  return fuzzy?.doc_name ?? cleaned
}

function findMatchingSourceIndex(
  docName: string,
  pageNumber: number,
  sources: SourceChunk[],
): number {
  const exact = sources.findIndex(
    (s) => s.doc_name === docName && s.page_number === pageNumber,
  )
  if (exact >= 0) return exact
  const byDoc = sources.findIndex((s) => s.doc_name === docName)
  return byDoc >= 0 ? byDoc : -1
}

function injectCitationLinks(markdown: string): string {
  return markdown.replace(CITATION_REGEX, (fullMatch, inner: string) => {
    const match = inner.match(/^(.+?),\s*(?:Pages?|pp?\.?)\s*(\d+)/i)
    if (!match) return fullMatch
    const doc = match[1].trim()
    const page = match[2].trim()
    return `[${inner}](#cite:${encodeURIComponent(doc)}:${page})`
  })
}

export function LexGraphAnswer({
  text,
  sources,
  activeCitationIndex,
  onSelectCitation,
}: LexGraphAnswerProps) {
  const processed = useMemo(() => injectCitationLinks(text), [text])

  const citeNumberMap = useMemo(() => {
    const map = new Map<string, number>()
    let next = 1
    const matches = text.matchAll(CITATION_REGEX)
    for (const m of matches) {
      const inner = m[1]
      const parsed = inner?.match(/^(.+?),\s*(?:Pages?|pp?\.?)\s*(\d+)/i)
      if (!parsed) continue
      const docName = resolveDocName(parsed[1], sources)
      const pageNumber = Number.parseInt(parsed[2], 10) || 1
      const key = `${docName}::${pageNumber}`
      if (!map.has(key)) {
        map.set(key, next++)
      }
    }
    return map
  }, [text, sources])

  return (
    <div className="legal-prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a({ href, children }) {
            if (href && href.startsWith('#cite:')) {
              const payload = href.slice('#cite:'.length)
              const lastColon = payload.lastIndexOf(':')
              const rawDoc = decodeURIComponent(payload.slice(0, lastColon))
              const pageNumber = Number.parseInt(payload.slice(lastColon + 1), 10) || 1
              const docName = resolveDocName(rawDoc, sources)
              const sourceIdx = findMatchingSourceIndex(docName, pageNumber, sources)
              const num = citeNumberMap.get(`${docName}::${pageNumber}`) ?? (sourceIdx >= 0 ? sourceIdx + 1 : 1)
              const isActive = sourceIdx >= 0 && sourceIdx === activeCitationIndex

              return (
                <button
                  type="button"
                  title={`${shortDocName(docName)} · Page ${pageNumber}`}
                  onClick={() => onSelectCitation({ doc_name: docName, page_number: pageNumber }, sourceIdx >= 0 ? sourceIdx : undefined)}
                  className={`mx-0.5 inline-flex h-[22px] min-w-[22px] cursor-pointer items-center justify-center rounded-full border px-1.5 align-middle font-tech text-[11px] font-medium transition-colors ${
                    isActive
                      ? 'border-[#1F6FEB] bg-[#1F6FEB] text-white'
                      : 'border-[#1F6FEB]/50 bg-[#EDF0FF] text-[#002D6D] hover:bg-[#1F6FEB] hover:text-white'
                  }`}
                >
                  {num}
                </button>
              )
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noreferrer"
                className="text-[#1F6FEB] underline decoration-[#1F6FEB]/40 underline-offset-2 hover:decoration-[#1F6FEB]"
              >
                {children}
              </a>
            )
          },
          code({ children, className }) {
            const isBlock = Boolean(className)
            if (isBlock) {
              return <code className={className}>{children}</code>
            }
            return (
              <code className="rounded border border-[#E8E4DA] bg-[#EFECE4] px-1.5 py-0.5 font-tech text-[0.82em] text-[#002D6D]">
                {children}
              </code>
            )
          },
          p({ children }) {
            return <p>{React.Children.toArray(children)}</p>
          },
        }}
      >
        {processed}
      </ReactMarkdown>
    </div>
  )
}
