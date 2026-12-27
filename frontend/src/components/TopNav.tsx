import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Clock,
  Command,
  FileStack,
  Menu,
  Network,
  RefreshCw,
  Settings,
  Sparkles,
  Trash2,
  User,
  X,
} from 'lucide-react'
import { Logo } from './ui/Logo'
import type { HealthResponse, PageRoute } from '../types'
import type { LexGraphTheme } from '../experience/theme'

interface TopNavProps {
  route: PageRoute
  onNavigate: (route: PageRoute) => void
  health: HealthResponse | null
  healthError: string | null
  onRefreshHealth: () => void
  onOpenPalette: () => void
  onOpenSettings: () => void
  onRequestClearActivity: () => void
  activityCount: number
  theme: LexGraphTheme
  onToggleTheme: () => void
}

const NAV_ITEMS: Array<{ id: PageRoute; label: string; icon: typeof Sparkles }> = [
  { id: 'workspace', label: 'Workspace', icon: Sparkles },
  { id: 'documents', label: 'Documents', icon: FileStack },
  { id: 'graph', label: 'Knowledge Graph', icon: Network },
  { id: 'activity', label: 'Activity', icon: Clock },
]

export function TopNav({
  route,
  onNavigate,
  health,
  healthError,
  onRefreshHealth,
  onOpenPalette,
  onOpenSettings,
  onRequestClearActivity,
  activityCount,
  theme,
  onToggleTheme,
}: TopNavProps) {
  const [profileOpen, setProfileOpen] = useState(false)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const profileRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!profileOpen) return
    const onOutside = (e: MouseEvent) => {
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) {
        setProfileOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setProfileOpen(false)
    }
    window.addEventListener('mousedown', onOutside)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('mousedown', onOutside)
      window.removeEventListener('keydown', onKey)
    }
  }, [profileOpen])

  const backendOnline = Boolean(health && health.status === 'ok')

  return (
    <header className="fixed inset-x-0 top-0 z-40 border-b border-white/[0.08] bg-[#0C0D0F]/88 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
        {/* Left: Brand */}
        <button
          type="button"
          onClick={() => onNavigate('workspace')}
          className="rounded-md py-1 text-left transition hover:opacity-90"
          aria-label="LEXGRAPH Home"
        >
          <Logo />
        </button>

        {/* Center: Primary Navigation */}
        <nav
          aria-label="Primary"
          className="hidden items-center gap-0.5 md:flex"
        >
          {NAV_ITEMS.map((item) => {
            const active = route === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`relative px-3.5 py-2 text-[13px] font-medium transition-colors ${
                  active ? 'text-[#F4F2ED]' : 'text-[#9A9DA5] hover:text-[#F4F2ED]'
                }`}
              >
                <span className="relative z-10">{item.label}</span>
                {active && (
                  <motion.span
                    layoutId="lexgraph-nav-indicator"
                    transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                    className="absolute inset-x-2 -bottom-[11px] h-[1.5px] bg-[#C9A66B]"
                  />
                )}
              </button>
            )
          })}
        </nav>

        {/* Right: Subtle system telemetry + Profile/Settings */}
        <div className="flex items-center gap-3">
          {/* Status bar with subtle separators */}
          <div className="hidden items-center gap-2.5 text-[11px] font-tech text-[#9A9DA5] lg:flex">
            <span
              className="inline-flex items-center gap-1.5"
              title={healthError ? `Backend offline: ${healthError}` : 'FastAPI backend status'}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backendOnline ? 'bg-[#34D399]' : 'bg-rose-400'
                }`}
              />
              <span>{backendOnline ? 'API' : 'Offline'}</span>
            </span>

            <span className="h-3 w-px bg-white/[0.1]" aria-hidden="true" />

            <span className="inline-flex items-center gap-1.5" title="Qdrant vector store">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health && health.qdrant_chunks > 0 ? 'bg-[#34D399]' : 'bg-[#6E727C]'
                }`}
              />
              <span>
                Qdrant {health ? `${health.qdrant_chunks}` : '—'}
              </span>
            </span>

            <span className="h-3 w-px bg-white/[0.1]" aria-hidden="true" />

            <span className="inline-flex items-center gap-1.5" title="Neo4j knowledge graph">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.neo4j_connected ? 'bg-[#38BDF8]' : 'bg-[#C9A66B]'
                }`}
              />
              <span>
                {health ? (health.neo4j_connected ? 'Neo4j' : 'Graph JSON') : 'Neo4j —'}
              </span>
            </span>

            {health?.model && (
              <>
                <span className="h-3 w-px bg-white/[0.1] hidden xl:block" aria-hidden="true" />
                <span
                  className="hidden max-w-[140px] truncate text-[#9A9DA5] xl:inline"
                  title={`Active model: ${health.model}`}
                >
                  {health.model}
                </span>
              </>
            )}
          </div>

          {/* Command palette trigger */}
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === 'light' ? 'Switch to dark theme' : 'Switch to light theme'}
            title={theme === 'light' ? 'Dark theme' : 'Light theme'}
            className="hidden h-8 w-8 items-center justify-center rounded-md border border-white/[0.08] bg-[#131519] text-[#9A9DA5] transition hover:text-[#F4F2ED] sm:flex"
          >
            <span className="h-2.5 w-2.5 rounded-full border border-current" />
          </button>
          <button
            type="button"
            onClick={onOpenPalette}
            title="Open command palette (Ctrl+K)"
            className="hidden items-center gap-1.5 rounded-md border border-white/[0.08] bg-[#131519] px-2 py-1 text-[11px] font-tech text-[#9A9DA5] transition hover:border-white/[0.16] hover:text-[#F4F2ED] sm:inline-flex"
          >
            <Command className="h-3 w-3" />
            <span>K</span>
          </button>

          {/* Profile / Settings dropdown */}
          <div className="relative" ref={profileRef}>
            <button
              type="button"
              onClick={() => setProfileOpen((v) => !v)}
              aria-expanded={profileOpen}
              aria-haspopup="menu"
              aria-label="Workspace menu"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-white/[0.1] bg-[#131519] text-[#F4F2ED] transition hover:border-white/[0.2] hover:bg-[#191C21]"
            >
              <User className="h-3.5 w-3.5 text-[#C9A66B]" />
            </button>

            <AnimatePresence>
              {profileOpen && (
                <motion.div
                  role="menu"
                  initial={{ opacity: 0, y: 6, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: 4, scale: 0.98 }}
                  transition={{ duration: 0.14, ease: 'easeOut' }}
                  className="absolute right-0 mt-2 w-64 overflow-hidden rounded-lg border border-white/[0.1] bg-[#131519] shadow-2xl shadow-black/60"
                >
                  <div className="border-b border-white/[0.08] px-3.5 py-3">
                    <div className="text-xs font-medium text-[#F4F2ED]">
                      Compliance Workspace
                    </div>
                    <div className="mt-0.5 text-[11px] text-[#9A9DA5]">
                      Hybrid GraphRAG · Local Proxy
                    </div>
                    <div className="mt-2.5 space-y-1 font-tech text-[10px] text-[#9A9DA5]">
                      <div className="flex justify-between">
                        <span>Backend</span>
                        <span className={backendOnline ? 'text-[#34D399]' : 'text-rose-400'}>
                          {backendOnline ? 'Connected' : 'Offline'}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Qdrant</span>
                        <span className="text-[#F4F2ED]">
                          {health ? `${health.qdrant_chunks} chunks` : '—'}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Neo4j</span>
                        <span className={health?.neo4j_connected ? 'text-[#38BDF8]' : 'text-[#C9A66B]'}>
                          {health?.neo4j_connected ? 'Live' : 'JSON Fallback'}
                        </span>
                      </div>
                      <div className="flex justify-between gap-2">
                        <span>Model</span>
                        <span className="truncate text-[#F4F2ED]">
                          {health?.model ?? '—'}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="p-1.5">
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setProfileOpen(false)
                        onOpenSettings()
                      }}
                      className="flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-xs text-[#F4F2ED] transition hover:bg-white/[0.06]"
                    >
                      <Settings className="h-3.5 w-3.5 text-[#9A9DA5]" />
                      <span>Retrieval & UI Settings</span>
                    </button>

                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setProfileOpen(false)
                        onRefreshHealth()
                      }}
                      className="flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-xs text-[#F4F2ED] transition hover:bg-white/[0.06]"
                    >
                      <RefreshCw className="h-3.5 w-3.5 text-[#9A9DA5]" />
                      <span>Check Backend Status</span>
                    </button>

                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setProfileOpen(false)
                        onOpenPalette()
                      }}
                      className="flex w-full items-center justify-between rounded-md px-2.5 py-2 text-xs text-[#F4F2ED] transition hover:bg-white/[0.06]"
                    >
                      <span className="flex items-center gap-2.5">
                        <Command className="h-3.5 w-3.5 text-[#9A9DA5]" />
                        Command Palette
                      </span>
                      <span className="font-tech text-[10px] text-[#6E727C]">Ctrl K</span>
                    </button>

                    {activityCount > 0 && (
                      <>
                        <div className="my-1 border-t border-white/[0.08]" />
                        <button
                          type="button"
                          role="menuitem"
                          onClick={() => {
                            setProfileOpen(false)
                            onRequestClearActivity()
                          }}
                          className="flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-xs text-rose-300 transition hover:bg-rose-500/10"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          <span>Clear Session Activity</span>
                        </button>
                      </>
                    )}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Mobile menu trigger */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen((v) => !v)}
            aria-label="Toggle navigation menu"
            className="flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.08] bg-[#131519] text-[#F4F2ED] md:hidden"
          >
            {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Mobile navigation drawer */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.16 }}
            className="overflow-hidden border-t border-white/[0.08] bg-[#0C0D0F] md:hidden"
          >
            <div className="flex flex-col gap-1 px-4 py-3">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon
                const active = route === item.id
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      onNavigate(item.id)
                      setMobileMenuOpen(false)
                    }}
                    className={`flex items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm transition ${
                      active
                        ? 'bg-[#191C21] text-[#F4F2ED]'
                        : 'text-[#9A9DA5] hover:bg-white/[0.04] hover:text-[#F4F2ED]'
                    }`}
                  >
                    <Icon className={`h-4 w-4 ${active ? 'text-[#C9A66B]' : 'text-[#6E727C]'}`} />
                    <span>{item.label}</span>
                  </button>
                )
              })}
              <div className="mt-2 flex items-center gap-3 border-t border-white/[0.08] pt-3 font-tech text-[11px] text-[#9A9DA5]">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      backendOnline ? 'bg-[#34D399]' : 'bg-rose-400'
                    }`}
                  />
                  {backendOnline ? 'API Connected' : 'API Offline'}
                </span>
                {health && (
                  <span>· Qdrant {health.qdrant_chunks}</span>
                )}
                {health && (
                  <span>· {health.neo4j_connected ? 'Neo4j Live' : 'Graph JSON'}</span>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  )
}
