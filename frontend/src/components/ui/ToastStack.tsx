import { AnimatePresence, motion } from 'framer-motion'
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react'
import type { ToastItem } from '../../types'

interface ToastStackProps {
  toasts: ToastItem[]
  onDismiss: (id: string) => void
}

const TONE_META = {
  success: {
    icon: CheckCircle2,
    border: 'border-[#34D399]/30',
    iconClass: 'text-[#34D399]',
  },
  error: {
    icon: AlertCircle,
    border: 'border-rose-400/35',
    iconClass: 'text-rose-400',
  },
  info: {
    icon: Info,
    border: 'border-[#38BDF8]/30',
    iconClass: 'text-[#38BDF8]',
  },
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed right-5 bottom-5 z-50 flex w-[340px] max-w-[calc(100vw-2.5rem)] flex-col gap-2"
    >
      <AnimatePresence initial={false}>
        {toasts.map((toast) => {
          const meta = TONE_META[toast.tone]
          const Icon = meta.icon
          return (
            <motion.div
              key={toast.id}
              initial={{ opacity: 0, y: 12, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.98 }}
              transition={{ duration: 0.18, ease: 'easeOut' }}
              className={`pointer-events-auto flex items-start gap-2.5 rounded-lg border ${meta.border} bg-[#191C21]/95 px-3.5 py-2.5 shadow-2xl shadow-black/50 backdrop-blur-md`}
            >
              <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${meta.iconClass}`} />
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-[#F4F2ED]">{toast.title}</div>
                {toast.message && (
                  <div className="mt-0.5 text-[11px] leading-snug text-[#9A9DA5]">
                    {toast.message}
                  </div>
                )}
              </div>
              <button
                type="button"
                aria-label="Dismiss notification"
                onClick={() => onDismiss(toast.id)}
                className="rounded p-0.5 text-[#9A9DA5] transition hover:bg-white/[0.06] hover:text-[#F4F2ED]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </motion.div>
          )
        })}
      </AnimatePresence>
    </div>
  )
}
