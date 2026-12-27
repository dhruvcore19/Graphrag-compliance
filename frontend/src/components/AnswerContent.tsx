import { Children, isValidElement, type ReactNode } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { CitationChip } from './CitationChip'
import type { CitationRef, SourceChunk } from '../types'

interface AnswerContentProps {
  text: string
  sources?: SourceChunk[]
  onSelectCitation: (citation: CitationRef) => void
}

const CITATION_REGEX = /\[([^[\]]+?\.pdf)\s*,\s*(?:Page|p\.?)\s*(\d+)\]/gi

function injectCitations(
  children: ReactNode,
  sources: SourceChunk[],
  onSelectCitation: (citation: CitationRef) => void,
  keyPrefix: string,
): ReactNode {
  return Children.map(children, (child, idx) => {
    if (typeof child === 'string') {
      const nodes: ReactNode[] = []
      let lastIndex = 0
      let matchIdx = 0
      CITATION_REGEX.lastIndex = 0
      let match: RegExpExecArray | null = CITATION_REGEX.exec(child)
      while (match !== null) {
        if (match.index > lastIndex) {
          nodes.push(child.slice(lastIndex, match.index))
        }
        const docName = match[1].trim()
        const pageNumber = Number(match[2])
        nodes.push(
          <CitationChip
            key={`${keyPrefix}-${idx}-cit-${matchIdx}`}
            docName={docName}
            pageNumber={pageNumber}
            sources={sources}
            onOpen={onSelectCitation}
          />,
        )
        lastIndex = match.index + match[0].length
        matchIdx += 1
        match = CITATION_REGEX.exec(child)
      }
      if (matchIdx === 0) return child
      if (lastIndex < child.length) {
        nodes.push(child.slice(lastIndex))
      }
      return nodes
    }
    if (isValidElement<{ children?: ReactNode }>(child) && child.props.children) {
      return child
    }
    return child
  })
}

export function AnswerContent({
  text,
  sources = [],
  onSelectCitation,
}: AnswerContentProps) {
  return (
    <div className="legal-prose max-w-[74ch]">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => (
            <p>{injectCitations(children, sources, onSelectCitation, 'p')}</p>
          ),
          li: ({ children }) => (
            <li>{injectCitations(children, sources, onSelectCitation, 'li')}</li>
          ),
          td: ({ children }) => (
            <td>{injectCitations(children, sources, onSelectCitation, 'td')}</td>
          ),
          th: ({ children }) => (
            <th>{injectCitations(children, sources, onSelectCitation, 'th')}</th>
          ),
          blockquote: ({ children }) => (
            <blockquote>{injectCitations(children, sources, onSelectCitation, 'bq')}</blockquote>
          ),
          strong: ({ children }) => (
            <strong>{injectCitations(children, sources, onSelectCitation, 'st')}</strong>
          ),
          em: ({ children }) => (
            <em>{injectCitations(children, sources, onSelectCitation, 'em')}</em>
          ),
          h1: ({ children }) => (
            <h1>{injectCitations(children, sources, onSelectCitation, 'h1')}</h1>
          ),
          h2: ({ children }) => (
            <h2>{injectCitations(children, sources, onSelectCitation, 'h2')}</h2>
          ),
          h3: ({ children }) => (
            <h3>{injectCitations(children, sources, onSelectCitation, 'h3')}</h3>
          ),
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              rel="noreferrer"
              className="text-[#C9A66B] underline decoration-[#C9A66B]/40 underline-offset-2 transition hover:decoration-[#C9A66B]"
            >
              {children}
            </a>
          ),
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  )
}
