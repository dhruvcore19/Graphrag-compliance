import { useEffect, useState, type ReactNode } from 'react'
import { LazySection } from './LazySection'
import {
  SECTION_LABELS,
  SECTION_PATHS,
  type LexGraphSection,
} from './config'

interface SinglePageLayoutProps {
  initialRoute: LexGraphSection
  onActiveChange: (route: LexGraphSection) => void
  workspace: ReactNode
  documents: ReactNode
  graph: ReactNode
  activity: ReactNode
  onDocumentsApproach?: () => void
  onGraphApproach?: () => void
}

const SECTION_ORDER: LexGraphSection[] = [
  'workspace',
  'documents',
  'graph',
  'activity',
]

export function sectionFromPath(pathname: string): LexGraphSection {
  if (pathname === SECTION_PATHS.documents) return 'documents'
  if (pathname === SECTION_PATHS.graph) return 'graph'
  if (pathname === SECTION_PATHS.activity) return 'activity'
  return 'workspace'
}

export function SinglePageLayout({
  initialRoute,
  onActiveChange,
  workspace,
  documents,
  graph,
  activity,
  onDocumentsApproach,
  onGraphApproach,
}: SinglePageLayoutProps) {
  const [positionsReady, setPositionsReady] = useState(false)

  useEffect(() => {
    const initial = initialRoute
    const frame = window.requestAnimationFrame(() => {
      const section = document.getElementById(`section-${initial}`)
      section?.scrollIntoView({ block: 'start', behavior: 'auto' })
      setPositionsReady(true)
    })
    return () => window.cancelAnimationFrame(frame)
  }, [initialRoute])

  useEffect(() => {
    if (!positionsReady) return

    let scheduled = 0
    const updateActiveSection = () => {
      const anchor = window.innerHeight * 0.32
      let active: LexGraphSection = 'workspace'
      let smallestDistance = Number.POSITIVE_INFINITY

      for (const route of SECTION_ORDER) {
        const element = document.getElementById(`section-${route}`)
        if (!element) continue
        const rect = element.getBoundingClientRect()
        if (rect.top <= anchor && rect.bottom >= anchor) {
          active = route
          smallestDistance = 0
          break
        }
        const distance = Math.min(
          Math.abs(rect.top - anchor),
          Math.abs(rect.bottom - anchor),
        )
        if (distance < smallestDistance) {
          smallestDistance = distance
          active = route
        }
      }

      onActiveChange(active)
      const nextPath = SECTION_PATHS[active]
      if (window.location.pathname !== nextPath) {
        window.history.replaceState({ route: active }, '', nextPath)
      }
    }

    const scheduleUpdate = () => {
      if (scheduled) return
      scheduled = window.requestAnimationFrame(() => {
        scheduled = 0
        updateActiveSection()
      })
    }

    scheduleUpdate()
    window.addEventListener('scroll', scheduleUpdate, { passive: true })
    window.addEventListener('resize', scheduleUpdate)

    const observer = new ResizeObserver(scheduleUpdate)
    for (const route of SECTION_ORDER) {
      const element = document.getElementById(`section-${route}`)
      if (element) observer.observe(element)
    }

    return () => {
      window.removeEventListener('scroll', scheduleUpdate)
      window.removeEventListener('resize', scheduleUpdate)
      observer.disconnect()
      if (scheduled) window.cancelAnimationFrame(scheduled)
    }
  }, [positionsReady, onActiveChange])

  useEffect(() => {
    const onPopState = () => {
      const route = sectionFromPath(window.location.pathname)
      onActiveChange(route)
      document.getElementById(`section-${route}`)?.scrollIntoView({
        block: 'start',
        behavior: 'smooth',
      })
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [onActiveChange])

  const sectionContent: Record<LexGraphSection, ReactNode> = {
    workspace,
    documents,
    graph,
    activity,
  }

  return (
    <div className="single-page-layout">
      {SECTION_ORDER.map((route) => (
        <LazySection
          key={route}
          id={`section-${route}`}
          onMount={
            route === 'documents'
              ? onDocumentsApproach
              : route === 'graph'
                ? onGraphApproach
                : undefined
          }
        >
          {sectionContent[route]}
        </LazySection>
      ))}
      <span className="sr-only">
        {SECTION_LABELS.workspace}
      </span>
    </div>
  )
}
