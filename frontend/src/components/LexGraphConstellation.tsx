import { useRef, useState } from 'react'

interface LexGraphConstellationProps {
  docCount: number
  nodeCount: number
  edgeCount: number
  chunkCount: number
}

export function LexGraphConstellation({
  docCount,
  nodeCount,
  edgeCount,
  chunkCount,
}: LexGraphConstellationProps) {
  const stageRef = useRef<HTMLDivElement | null>(null)
  const [offset, setOffset] = useState({ x: 0, y: 0 })

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = stageRef.current?.getBoundingClientRect()
    if (!rect) return
    const x = (e.clientX - rect.left) / rect.width - 0.5
    const y = (e.clientY - rect.top) / rect.height - 0.5
    setOffset({ x, y })
  }

  const handleLeave = () => setOffset({ x: 0, y: 0 })

  const layerTransform = (depth: number, base: string) =>
    `${base} translate3d(${(offset.x * depth).toFixed(1)}px, ${(offset.y * depth).toFixed(1)}px, ${depth}px)`

  return (
    <div
      ref={stageRef}
      onMouseMove={handleMove}
      onMouseLeave={handleLeave}
      className="constellation-stage relative h-[440px] w-full select-none"
      aria-hidden="true"
    >
      {/* Glowing SVG connectors */}
      <svg
        className="pointer-events-none absolute inset-0 h-full w-full"
        viewBox="0 0 600 440"
        fill="none"
      >
        <defs>
          <filter id="lex-gold-glow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        <path
          d="M155 120 C245 120, 260 215, 320 218"
          stroke="#B8893B"
          strokeWidth="1.75"
          strokeOpacity="0.55"
          strokeDasharray="4 4"
        />
        <path
          d="M320 218 C390 220, 415 110, 470 108"
          stroke="#1F6FEB"
          strokeWidth="1.75"
          strokeOpacity="0.5"
        />
        <path
          d="M320 218 C270 295, 210 325, 150 335"
          stroke="#0F8F6B"
          strokeWidth="1.75"
          strokeOpacity="0.5"
        />
        <path
          d="M320 218 C395 280, 425 325, 475 335"
          stroke="#C4623F"
          strokeWidth="1.75"
          strokeOpacity="0.5"
        />
        <circle cx="320" cy="218" r="10" fill="#B8893B" filter="url(#lex-gold-glow)" />
        <circle cx="320" cy="218" r="4" fill="#FFFFFF" />
        <circle cx="155" cy="120" r="6" fill="#1F6FEB" filter="url(#lex-gold-glow)" />
        <circle cx="470" cy="108" r="6" fill="#0F8F6B" filter="url(#lex-gold-glow)" />
        <circle cx="150" cy="335" r="6" fill="#B8893B" filter="url(#lex-gold-glow)" />
        <circle cx="475" cy="335" r="6" fill="#C4623F" filter="url(#lex-gold-glow)" />
      </svg>

      {/* Top Left Clause Sheet */}
      <div
        className="glass-doc-3d absolute top-5 left-2 w-[225px] rounded-[20px] p-4"
        style={{ transform: layerTransform(16, 'rotateY(10deg) rotateX(6deg)') }}
      >
        <div className="mb-2 flex items-center justify-between">
          <span className="rounded-full bg-[#EDF0FF] px-2 py-0.5 font-tech text-[11px] font-medium text-[#002D6D]">
            Clause Retrieval
          </span>
          <span className="font-tech text-[11px] text-[#4F586B]">RRF</span>
        </div>
        <p className="font-editorial text-[20px] leading-snug text-[#141A2B]">
          Hybrid Vector + BM25
        </p>
        <p className="mt-1 text-xs text-[#4F586B]">
          {chunkCount || 308} sentence-aware chunks reranked live.
        </p>
      </div>

      {/* Center Focal Card */}
      <div
        className="glass-doc-3d absolute top-28 left-1/2 z-20 w-[268px] rounded-[20px] p-6"
        style={{ transform: layerTransform(32, 'translateX(-50%) rotateY(-5deg) rotateX(4deg)') }}
      >
        <div className="mb-3 flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#FFEEDA] px-2.5 py-0.5 font-tech text-[11px] font-medium text-[#432C00]">
            <span className="h-1.5 w-1.5 rounded-full bg-[#B8893B]" />
            Verified Link
          </span>
          <span className="font-tech text-[11px] text-[#8A6420]">Live</span>
        </div>
        <p className="font-editorial text-[28px] leading-tight text-[#141A2B]">
          Citation &amp; Graph
        </p>
        <p className="mt-2 text-xs leading-relaxed text-[#4F586B]">
          Cross-references <span className="font-semibold text-[#002D6D]">{edgeCount || 53} links</span>{' '}
          across <span className="font-semibold text-[#003828]">{docCount || 5} contracts</span>.
        </p>
        <div className="mt-3 flex items-center justify-between border-t border-[#E8E4DA] pt-2 font-tech text-[11px] text-[#4F586B]">
          <span>Neo4j · {nodeCount || 49} nodes</span>
          <span>Qdrant</span>
        </div>
      </div>

      {/* Top Right Party Node */}
      <div
        className="glass-doc-3d absolute top-4 right-1 w-[205px] rounded-[20px] p-4"
        style={{ transform: layerTransform(22, 'rotateY(-11deg) rotateX(7deg)') }}
      >
        <div className="mb-1.5 flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-[#0F8F6B]" />
          <span className="text-[11px] font-semibold text-[#003828]">Party Entity</span>
        </div>
        <p className="font-editorial text-[20px] leading-snug text-[#141A2B]">
          Counterparties
        </p>
        <p className="mt-1 font-tech text-[11px] text-[#4F586B]">Neo4j AuraDB · TLS</p>
      </div>

      {/* Bottom Left Survival Card */}
      <div
        className="glass-doc-3d absolute bottom-6 left-5 w-[215px] rounded-[20px] p-4"
        style={{ transform: layerTransform(20, 'rotateY(8deg) rotateX(-5deg)') }}
      >
        <div className="mb-1.5 flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-[#B8893B]" />
          <span className="text-[11px] font-semibold text-[#432C00]">Legal Concept</span>
        </div>
        <p className="font-editorial text-[20px] leading-snug text-[#141A2B]">
          Survival &amp; Rights
        </p>
        <p className="mt-1 text-xs text-[#4F586B]">Grounded to exact PDF pages.</p>
      </div>

      {/* Bottom Right Requirement Node */}
      <div
        className="glass-doc-3d absolute right-3 bottom-4 w-[215px] rounded-[20px] p-4"
        style={{ transform: layerTransform(26, 'rotateY(-9deg) rotateX(-5deg)') }}
      >
        <div className="mb-1.5 flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-[#C4623F]" />
          <span className="text-[11px] font-semibold text-[#5C210E]">Requirement</span>
        </div>
        <p className="font-editorial text-[20px] leading-snug text-[#141A2B]">
          Notice &amp; Cure
        </p>
        <p className="mt-1 font-tech text-[11px] text-[#4F586B]">Cross-encoder verified</p>
      </div>
    </div>
  )
}
