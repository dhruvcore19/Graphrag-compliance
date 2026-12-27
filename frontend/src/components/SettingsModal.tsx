import { Modal } from './ui/Modal'
import type { UserSettings } from '../types'

interface SettingsModalProps {
  open: boolean
  onClose: () => void
  settings: UserSettings
  onChange: (next: UserSettings) => void
  activityCount: number
  onRequestClearActivity: () => void
}

export function SettingsModal({
  open,
  onClose,
  settings,
  onChange,
  activityCount,
  onRequestClearActivity,
}: SettingsModalProps) {
  return (
    <Modal
      open={open}
      title="Retrieval & Workspace Settings"
      subtitle="Preferences are saved locally in your browser."
      maxWidthClass="max-w-md"
      onClose={onClose}
    >
      <div className="space-y-5">
        {/* Default top_k */}
        <div>
          <div className="flex items-center justify-between">
            <label
              htmlFor="setting-topk"
              className="text-xs font-medium text-[#F4F2ED]"
            >
              Default Retrieved Chunks (top_k)
            </label>
            <span className="font-tech text-xs text-[#C9A66B]">
              {settings.defaultTopK}
            </span>
          </div>
          <p className="mt-0.5 text-[11px] text-[#9A9DA5]">
            Number of reranked excerpts passed to synthesis.
          </p>
          <input
            id="setting-topk"
            type="range"
            min={1}
            max={8}
            value={settings.defaultTopK}
            onChange={(e) =>
              onChange({ ...settings, defaultTopK: Number(e.target.value) })
            }
            className="mt-2.5 w-full accent-[#C9A66B]"
          />
          <div className="mt-1 flex justify-between font-tech text-[10px] text-[#6E727C]">
            <span>1</span>
            <span>4</span>
            <span>8</span>
          </div>
        </div>

        {/* Default retrieval mode */}
        <div className="flex items-center justify-between gap-4 border-t border-white/[0.08] pt-4">
          <div>
            <div className="text-xs font-medium text-[#F4F2ED]">
              Hybrid GraphRAG by Default
            </div>
            <div className="mt-0.5 text-[11px] text-[#9A9DA5]">
              Augment vector retrieval with 1–2 hop Neo4j clauses.
            </div>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={settings.defaultUseGraph}
            onClick={() =>
              onChange({ ...settings, defaultUseGraph: !settings.defaultUseGraph })
            }
            className={`relative h-5 w-9 shrink-0 rounded-full transition ${
              settings.defaultUseGraph ? 'bg-[#C9A66B]' : 'bg-white/[0.14]'
            }`}
          >
            <span
              className={`absolute top-0.5 h-4 w-4 rounded-full bg-[#0C0D0F] transition-transform ${
                settings.defaultUseGraph ? 'translate-x-4' : 'translate-x-0.5'
              }`}
            />
          </button>
        </div>

        {/* Default graph render mode */}
        <div className="flex items-center justify-between gap-4 border-t border-white/[0.08] pt-4">
          <div>
            <div className="text-xs font-medium text-[#F4F2ED]">
              Graph Renderer
            </div>
            <div className="mt-0.5 text-[11px] text-[#9A9DA5]">
              Choose 2D for maximum battery efficiency on laptops.
            </div>
          </div>
          <div className="flex rounded-md border border-white/[0.1] bg-[#0C0D0F] p-0.5">
            {(['3d', '2d'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => onChange({ ...settings, defaultGraphMode: mode })}
                className={`rounded px-2.5 py-1 font-tech text-[11px] uppercase transition ${
                  settings.defaultGraphMode === mode
                    ? 'bg-[#191C21] text-[#F4F2ED]'
                    : 'text-[#9A9DA5] hover:text-[#F4F2ED]'
                }`}
              >
                {mode}
              </button>
            ))}
          </div>
        </div>

        {/* Show subtle 3D object */}
        <div className="flex items-center justify-between gap-4 border-t border-white/[0.08] pt-4">
          <div>
            <div className="text-xs font-medium text-[#F4F2ED]">
              Show Hero Lattice Object
            </div>
            <div className="mt-0.5 text-[11px] text-[#9A9DA5]">
              Subtle rotating geometric knowledge detail on landing view.
            </div>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={settings.showHeroObject}
            onClick={() =>
              onChange({ ...settings, showHeroObject: !settings.showHeroObject })
            }
            className={`relative h-5 w-9 shrink-0 rounded-full transition ${
              settings.showHeroObject ? 'bg-[#C9A66B]' : 'bg-white/[0.14]'
            }`}
          >
            <span
              className={`absolute top-0.5 h-4 w-4 rounded-full bg-[#0C0D0F] transition-transform ${
                settings.showHeroObject ? 'translate-x-4' : 'translate-x-0.5'
              }`}
            />
          </button>
        </div>

        {/* Clear session activity */}
        <div className="flex items-center justify-between gap-4 border-t border-white/[0.08] pt-4">
          <div>
            <div className="text-xs font-medium text-[#F4F2ED]">
              Session Activity
            </div>
            <div className="mt-0.5 text-[11px] text-[#9A9DA5]">
              {activityCount} recorded {activityCount === 1 ? 'query' : 'queries'} stored locally.
            </div>
          </div>
          <button
            type="button"
            disabled={activityCount === 0}
            onClick={() => {
              onClose()
              onRequestClearActivity()
            }}
            className="rounded-md border border-rose-400/30 px-2.5 py-1.5 text-xs text-rose-300 transition hover:bg-rose-500/10 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Clear History
          </button>
        </div>
      </div>
    </Modal>
  )
}
