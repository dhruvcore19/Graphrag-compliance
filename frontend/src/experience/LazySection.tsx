import { useEffect, useRef, useState, type ReactNode } from 'react'

interface LazySectionProps {
  id: string
  children: ReactNode
  fallback?: ReactNode
  onMount?: () => void
  className?: string
}

export function LazySection({
  id,
  children,
  fallback = null,
  onMount,
  className,
}: LazySectionProps) {
  const ref = useRef<HTMLElement | null>(null)
  const [mounted, setMounted] = useState(false)

  useEffect(() => {
    const element = ref.current
    if (!element) return

    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return
        setMounted(true)
        onMount?.()
        observer.disconnect()
      },
      { rootMargin: '200px 0px' },
    )

    observer.observe(element)
    return () => observer.disconnect()
  }, [onMount])

  return (
    <section
      ref={ref}
      id={id}
      className={`scroll-mt-14 ${className ?? ''} ${!mounted ? 'lazy-section-placeholder' : ''}`}
      data-lazy-section={id}
      style={
        !mounted
          ? {
              minHeight:
                id === 'section-workspace'
                  ? '100vh'
                  : id === 'section-graph'
                    ? '760px'
                    : id === 'section-activity'
                      ? '70vh'
                      : '100vh',
            }
          : undefined
      }
    >
      {mounted ? children : fallback}
    </section>
  )
}
