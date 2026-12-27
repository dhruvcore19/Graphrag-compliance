import { useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  ArrowRight,
  Clock,
  FileStack,
  FileText,
  GitBranch,
  Network,
  Search,
  Settings,
  Sparkles,
} from 'lucide-react'
import { shortDocName } from '../api'
import type { DocumentItem, PageRoute } from '../types'

interface PaletteAction {
  id: string
  group: string
  label: string
  hint?: string
  icon: typeof Search
  onSelect: () => void
}

interface CommandPaletteProps {
  open: boolean
  onClose: () => void
  documents: DocumentItem[]
  useGraph: boolean
  onNavigate: (route: PageRoute) => void
  onToggleGraph: () => void
  onSelectDocScope: (docName: string | null) => void
  onRunQuery: (question: string) => void
  onOpenPdf: (docName: string, page?: number) => void
  onOpenSettings: () => void
}

export function CommandPalette({
  open,
  onClose,
  documents,
  useGraph,
  onNavigate,
  onToggleGraph,
  onSelectDocScope,
  onRunQuery,
  onOpenPdf,
  onOpenSettings,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('')
  const [activeIndex, setActiveIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    if (open) {
      setQuery('')
      setActiveIndex(0)
      window.setTimeout(() => inputRef.current?.focus(), 30)
    }
  }, [open])

  const actions = useMemo<PaletteAction[]>(() => {
    const trimmed = query.trim()
    const base: PaletteAction[] = [
      {
        id: 'nav-workspace',
        group: 'Navigation',
        label: 'Go to Workspace',
        hint: 'Primary research view',
        icon: Sparkles,
        onSelect: () => onNavigate('workspace'),
      },
      {
        id: 'nav-documents',
        group: 'Navigation',
        label: 'Go to Documents',
        hint: `${documents.length} PDFs`,
        icon: FileStack,
        onSelect: () => onNavigate('documents'),
      },
      {
        id: 'nav-graph',
        group: 'Navigation',
        label: 'Go to Knowledge Graph',
        hint: '2D / 3D Explorer',
        icon: Network,
        onSelect: () => onNavigate('graph'),
      },
      {
        id: 'nav-activity',
        group: 'Navigation',
        label: 'Go to Activity',
        hint: 'Query history',
        icon: Clock,
        onSelect: () => onNavigate('activity'),
      },
      {
        id: 'toggle-mode',
        group: 'Retrieval',
        label: useGraph ? 'Switch to Vector-Only Mode' : 'Switch to Hybrid GraphRAG Mode',
        hint: useGraph ? 'Currently Hybrid GraphRAG' : 'Currently Vector-Only',
        icon: GitBranch,
        onSelect: onToggleGraph,
      },
      {
        id: 'scope-all',
        group: 'Contract Scope',
        label: 'Scope: All Contracts',
        hint: 'Search full corpus',
        icon: FileStack,
        onSelect: () => {
          onSelectDocScope(null)
          onNavigate('workspace')
        },
      },
      {
        id: 'open-settings',
        group: 'Preferences',
        label: 'Open Retrieval & UI Settings',
        icon: Settings,
        onSelect: onOpenSettings,
      },
    ]

    for (const doc of documents) {
      base.push({
        id: `doc-open-${doc.doc_name}`,
        group: 'Open Document PDF',
        label: `Open ${shortDocName(doc.doc_name)} PDF`,
        hint: `${doc.chunk_count} chunks`,
        icon: FileText,
        onSelect: () => onOpenPdf(doc.doc_name, 1),
      })
    }

    const lower = trimmed.toLowerCase()
    const filtered = lower
      ? base.filter(
          (a) =>
            a.label.toLowerCase().includes(lower) ||
            (a.hint ?? '').toLowerCase().includes(lower) ||
            a.group.toLowerCase().includes(lower),
        )
      : base

    if (trimmed.length >= 3) {
      return [
        {
          id: 'run-direct-query',
          group: 'Ask Contracts',
          label: `Ask: "${trimmed}"`,
          hint: useGraph ? 'Hybrid GraphRAG' : 'Vector-Only',
          icon: ArrowRight,
          onSelect: () => {
            onNavigate('workspace')
            onRunQuery(trimmed)
          },
        },
        ...filtered,
      ]
    }
    return filtered
  }, [query, documents, useGraph, onNavigate, onToggleGraph, onSelectDocScope, onRunQuery, onOpenPdf, onOpenSettings])

  useEffect(() => {
    setActiveIndex(0)
  }, [query])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        onClose()
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        setActiveIndex((i) => (actions.length ? (i + 1) % actions.length : 0))
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        setActiveIndex((i) => (actions.length ? (i - 1 + actions.length) % actions.length : 0))
      } else if (e.key === 'Enter' && actions[activeIndex]) {
        e.preventDefault()
        actions[activeIndex].onSelect()
        onClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, actions, activeIndex, onClose])

  return (
    <AnimatePresence>
      {open && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center px-4 pt-[14vh]"
          role="dialog"
          aria-modal="true"
          aria-label="Command Palette"
        >
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.14 }}
            onClick={onClose}
            className="absolute inset-0 bg-black/65 backdrop-blur-[2px]"
          />

          <motion.div
            initial={{ opacity: 0, y: -10, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.985 }}
            transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
            className="relative z-10 w-full max-w-xl overflow-hidden rounded-xl border border-white/[0.12] bg-[#131519] shadow-2xl shadow-black/75"
          >
            <div className="flex items-center gap-2.5 border-b border-white/[0.08] px-4 py-3">
              <Search className="h-4 w-4 shrink-0 text-[#9A9DA5]" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Type a command, document name, or ask a question..."
                className="w-full bg-transparent text-sm text-[#F4F2ED] placeholder-[#6E727C] outline-none"
              />
              <kbd className="rounded border border-white/[0.1] bg-[#191C21] px-1.5 py-0.5 font-tech text-[10px] text-[#9A9DA5]">
                ESC
              </kbd>
            </div>

            <div className="max-h-[360px] overflow-y-auto p-2">
              {actions.length === 0 ? (
                <div className="px-3 py-8 text-center text-xs text-[#9A9DA5]">
                  No matching commands.
                </div>
              ) : (
                actions.map((action, idx) => {
                  const Icon = action.icon
                  const selected = idx === activeIndex
                  return (
                    <button
                      key={action.id}
                      type="button"
                      onMouseEnter={() => setActiveIndex(idx)}
                      onClick={() => {
                        action.onSelect()
                        onClose()
                      }}
                      className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2.5 text-left transition ${
                        selected
                          ? 'bg-[#191C21] text-[#F4F2ED]'
                          : 'text-[#9A9DA5] hover:bg-[#191C21]/70 hover:text-[#F4F2ED]'
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2.5">
                        <Icon
                          className={`h-3.5 w-3.5 shrink-0 ${
                            selected ? 'text-[#C9A66B]' : 'text-[#6E727C]'
                          }`}
                        />
                        <span className="truncate text-[13px]">{action.label}</span>
                      </span>
                      <span className="shrink-0 font-tech text-[10px] text-[#6E727C]">
                        {action.hint ?? action.group}
                      </span>
                    </button>
                  )
                })
              )}
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  )
}
