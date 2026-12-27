import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import ForceGraph2D, { type ForceGraphMethods as ForceGraph2DMethods } from 'react-force-graph-2d'
import ForceGraph3D, { type ForceGraphMethods as ForceGraph3DMethods } from 'react-force-graph-3d'
import * as THREE from 'three'
import {
  ArrowRight,
  ExternalLink,
  Maximize2,
  Minimize2,
  RotateCcw,
  X,
} from 'lucide-react'
import { getCategoryMeta, shortDocName } from '../api'
import type {
  CitationRef,
  GraphEdgeDTO,
  GraphNodeDTO,
  GraphRenderMode,
} from '../types'

interface SimNode extends GraphNodeDTO {
  x?: number
  y?: number
  z?: number
  degree: number
}

interface SimLink {
  source: string | SimNode
  target: string | SimNode
  relation: string
  evidence: string
  doc_name: string
  page_number: number
}

interface KnowledgeGraphViewProps {
  nodes: GraphNodeDTO[]
  edges: GraphEdgeDTO[]
  mode: GraphRenderMode
  onModeChange?: (mode: GraphRenderMode) => void
  onOpenEvidence: (citation: CitationRef) => void
  compact?: boolean
  showCategoryFilters?: boolean
  dataSourceLabel?: string
}

function getEndpointId(endpoint: string | SimNode): string {
  return typeof endpoint === 'string' ? endpoint : endpoint.id
}

function createTextSprite(text: string, color: string, opacity: number): THREE.Sprite {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')
  const fontSize = 36
  const paddingX = 20
  const paddingY = 10
  const truncated = text.length > 28 ? `${text.slice(0, 26)}…` : text

  if (ctx) {
    ctx.font = `500 ${fontSize}px Inter, system-ui, sans-serif`
    const textWidth = ctx.measureText(truncated).width
    canvas.width = Math.ceil(textWidth + paddingX * 2)
    canvas.height = Math.ceil(fontSize + paddingY * 2)

    ctx.fillStyle = 'rgba(12, 13, 15, 0.78)'
    ctx.beginPath()
    const r = 10
    ctx.roundRect(1, 1, canvas.width - 2, canvas.height - 2, r)
    ctx.fill()
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)'
    ctx.lineWidth = 2
    ctx.stroke()

    ctx.font = `500 ${fontSize}px Inter, system-ui, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = color
    ctx.fillText(truncated, canvas.width / 2, canvas.height / 2 + 1)
  }

  const texture = new THREE.CanvasTexture(canvas)
  texture.minFilter = THREE.LinearFilter
  texture.magFilter = THREE.LinearFilter
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    opacity,
    depthWrite: false,
  })
  const sprite = new THREE.Sprite(material)
  const scaleFactor = 0.12
  sprite.scale.set((canvas.width || 120) * scaleFactor, (canvas.height || 40) * scaleFactor, 1)
  return sprite
}

export default function KnowledgeGraphView({
  nodes,
  edges,
  mode,
  onModeChange,
  onOpenEvidence,
  compact = false,
  showCategoryFilters = true,
  dataSourceLabel,
}: KnowledgeGraphViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const fg3dRef = useRef<ForceGraph3DMethods<SimNode, SimLink> | undefined>(undefined)
  const fg2dRef = useRef<ForceGraph2DMethods<SimNode, SimLink> | undefined>(undefined)

  const [size, setSize] = useState({ width: compact ? 360 : 900, height: compact ? 340 : 580 })
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [activeCategories, setActiveCategories] = useState<Set<string>>(new Set())
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null)
  const [hoveredLinkKey, setHoveredLinkKey] = useState<string | null>(null)
  const [selectedNode, setSelectedNode] = useState<SimNode | null>(null)
  const [selectedLink, setSelectedLink] = useState<SimLink | null>(null)
  const [showLabels, setShowLabels] = useState(true)

  // Clean up Three.js sprites we created
  const disposablesRef = useRef<Array<{ dispose: () => void }>>([])
  useEffect(() => {
    return () => {
      for (const d of disposablesRef.current) {
        try {
          d.dispose()
        } catch {
          // ignore disposal errors
        }
      }
      disposablesRef.current = []
    }
  }, [])

  // Resize observer
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const update = () => {
      const rect = el.getBoundingClientRect()
      if (rect.width > 10 && rect.height > 10) {
        setSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) })
      }
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => observer.disconnect()
  }, [isFullscreen])

  // Sync fullscreenchange
  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement === containerRef.current))
    }
    document.addEventListener('fullscreenchange', onFsChange)
    return () => document.removeEventListener('fullscreenchange', onFsChange)
  }, [])

  // Escape closes contextual popups
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedNode(null)
        setSelectedLink(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Available categories & counts
  const categoryCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const n of nodes) {
      counts.set(n.label, (counts.get(n.label) ?? 0) + 1)
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1])
  }, [nodes])

  // Filtered, cloned graphData (d3-force mutates objects in place)
  const graphData = useMemo(() => {
    const allowedNodes =
      activeCategories.size === 0
        ? nodes
        : nodes.filter((n) => activeCategories.has(n.label))
    const allowedIds = new Set(allowedNodes.map((n) => n.id))

    const degreeMap = new Map<string, number>()
    const filteredLinks: SimLink[] = []
    for (const e of edges) {
      if (!allowedIds.has(e.source) || !allowedIds.has(e.target)) continue
      degreeMap.set(e.source, (degreeMap.get(e.source) ?? 0) + 1)
      degreeMap.set(e.target, (degreeMap.get(e.target) ?? 0) + 1)
      filteredLinks.push({
        source: e.source,
        target: e.target,
        relation: e.relation,
        evidence: e.evidence,
        doc_name: e.doc_name,
        page_number: e.page_number,
      })
    }

    const simNodes: SimNode[] = allowedNodes.map((n) => ({
      ...n,
      degree: degreeMap.get(n.id) ?? 0,
    }))

    return { nodes: simNodes, links: filteredLinks }
  }, [nodes, edges, activeCategories])

  // Clear stale selection if data changes
  useEffect(() => {
    const ids = new Set(graphData.nodes.map((n) => n.id))
    if (selectedNode && !ids.has(selectedNode.id)) {
      setSelectedNode(null)
    }
    if (selectedLink) {
      const s = getEndpointId(selectedLink.source)
      const t = getEndpointId(selectedLink.target)
      if (!ids.has(s) || !ids.has(t)) setSelectedLink(null)
    }
  }, [graphData, selectedNode, selectedLink])

  // Neighbor highlights
  const highlightedNodeIds = useMemo(() => {
    const set = new Set<string>()
    const focusId = selectedNode?.id ?? hoveredNodeId
    if (focusId) {
      set.add(focusId)
      for (const l of graphData.links) {
        const s = getEndpointId(l.source)
        const t = getEndpointId(l.target)
        if (s === focusId) set.add(t)
        if (t === focusId) set.add(s)
      }
    } else if (selectedLink) {
      set.add(getEndpointId(selectedLink.source))
      set.add(getEndpointId(selectedLink.target))
    }
    return set
  }, [selectedNode, hoveredNodeId, selectedLink, graphData.links])

  const hasFocus = highlightedNodeIds.size > 0

  const handleResetCamera = useCallback(() => {
    if (mode === '3d') {
      fg3dRef.current?.zoomToFit(450, compact ? 28 : 54)
    } else {
      fg2dRef.current?.zoomToFit(450, compact ? 28 : 54)
    }
  }, [mode, compact])

  const flyToNode = useCallback(
    (node: SimNode) => {
      if (mode === '3d' && fg3dRef.current) {
        const x = node.x ?? 0
        const y = node.y ?? 0
        const z = node.z ?? 0
        const dist = Math.hypot(x, y, z) || 1
        const ratio = 1 + 95 / dist
        fg3dRef.current.cameraPosition(
          { x: x * ratio, y: y * ratio, z: z * ratio },
          { x, y, z },
          700,
        )
      } else if (mode === '2d' && fg2dRef.current) {
        fg2dRef.current.centerAt(node.x ?? 0, node.y ?? 0, 500)
        fg2dRef.current.zoom(2.6, 500)
      }
    },
    [mode],
  )

  const handleToggleFullscreen = useCallback(() => {
    const el = containerRef.current
    if (!el) return
    if (document.fullscreenElement === el) {
      document.exitFullscreen().catch(() => undefined)
    } else if (el.requestFullscreen) {
      el.requestFullscreen().catch(() => setIsFullscreen((v) => !v))
    } else {
      setIsFullscreen((v) => !v)
    }
  }, [])

  // Gentle auto-zoom to fit after engine stabilizes once
  useEffect(() => {
    const timer = window.setTimeout(() => {
      handleResetCamera()
    }, 650)
    return () => window.clearTimeout(timer)
  }, [mode, graphData.nodes.length, handleResetCamera])

  // Node/Link accessors
  const getNodeColor = useCallback(
    (node: SimNode) => {
      const base = getCategoryMeta(node.label).color
      if (!hasFocus) return base
      return highlightedNodeIds.has(node.id) ? base : 'rgba(154,157,165,0.22)'
    },
    [hasFocus, highlightedNodeIds],
  )

  const getLinkColor = useCallback(
    (link: SimLink) => {
      const s = getEndpointId(link.source)
      const t = getEndpointId(link.target)
      const key = `${s}|${link.relation}|${t}`
      const isSelected =
        selectedLink &&
        getEndpointId(selectedLink.source) === s &&
        getEndpointId(selectedLink.target) === t &&
        selectedLink.relation === link.relation
      if (isSelected || hoveredLinkKey === key) return '#C9A66B'
      if (hasFocus) {
        return highlightedNodeIds.has(s) && highlightedNodeIds.has(t)
          ? 'rgba(56, 189, 248, 0.72)'
          : 'rgba(255, 255, 255, 0.04)'
      }
      return 'rgba(56, 189, 248, 0.24)'
    },
    [selectedLink, hoveredLinkKey, hasFocus, highlightedNodeIds],
  )

  const getLinkWidth = useCallback(
    (link: SimLink) => {
      const s = getEndpointId(link.source)
      const t = getEndpointId(link.target)
      const key = `${s}|${link.relation}|${t}`
      if (hoveredLinkKey === key) return 1.8
      if (
        selectedLink &&
        getEndpointId(selectedLink.source) === s &&
        getEndpointId(selectedLink.target) === t &&
        selectedLink.relation === link.relation
      ) {
        return 2.0
      }
      return hasFocus && highlightedNodeIds.has(s) && highlightedNodeIds.has(t) ? 1.2 : 0.7
    },
    [hoveredLinkKey, selectedLink, hasFocus, highlightedNodeIds],
  )

  const getLinkParticles = useCallback(
    (link: SimLink) => {
      const s = getEndpointId(link.source)
      const t = getEndpointId(link.target)
      if (
        selectedLink &&
        getEndpointId(selectedLink.source) === s &&
        getEndpointId(selectedLink.target) === t &&
        selectedLink.relation === link.relation
      ) {
        return 2
      }
      if (hasFocus && highlightedNodeIds.has(s) && highlightedNodeIds.has(t)) {
        return 1
      }
      return compact ? 1 : 0
    },
    [selectedLink, hasFocus, highlightedNodeIds, compact],
  )

  const nodeThreeObject = useCallback(
    (node: SimNode) => {
      const group = new THREE.Group()
      const meta = getCategoryMeta(node.label)
      const dimmed = hasFocus && !highlightedNodeIds.has(node.id)
      const radius =
        node.label === 'Contract' ? 4.8 : Math.min(4.2, 2.3 + node.degree * 0.28)

      const sphereGeo = new THREE.SphereGeometry(radius, 14, 14)
      const sphereMat = new THREE.MeshBasicMaterial({
        color: meta.color,
        transparent: true,
        opacity: dimmed ? 0.16 : 0.92,
      })
      const sphere = new THREE.Mesh(sphereGeo, sphereMat)
      group.add(sphere)
      disposablesRef.current.push(sphereGeo, sphereMat)

      const shouldLabel =
        showLabels &&
        !dimmed &&
        (node.label === 'Contract' ||
          node.id === selectedNode?.id ||
          node.id === hoveredNodeId ||
          graphData.nodes.length <= 28)

      if (shouldLabel) {
        const sprite = createTextSprite(
          node.name,
          node.id === selectedNode?.id ? '#C9A66B' : '#F4F2ED',
          node.id === selectedNode?.id || node.id === hoveredNodeId ? 0.98 : 0.78,
        )
        sprite.position.set(0, radius + 4.4, 0)
        group.add(sprite)
        if (sprite.material.map) disposablesRef.current.push(sprite.material.map)
        disposablesRef.current.push(sprite.material)
      }

      return group
    },
    [hasFocus, highlightedNodeIds, showLabels, selectedNode, hoveredNodeId, graphData.nodes.length],
  )

  const connectedEdgesForSelectedNode = useMemo(() => {
    if (!selectedNode) return []
    return graphData.links.filter(
      (l) =>
        getEndpointId(l.source) === selectedNode.id ||
        getEndpointId(l.target) === selectedNode.id,
    )
  }, [selectedNode, graphData.links])

  const getNodeById = (id: string) => graphData.nodes.find((n) => n.id === id)

  const toggleCategory = (cat: string) => {
    setActiveCategories((prev) => {
      const next = new Set(prev)
      if (next.has(cat)) next.delete(cat)
      else next.add(cat)
      return next
    })
  }

  if (nodes.length === 0) {
    return (
      <div className="flex h-full min-h-[260px] flex-col items-center justify-center rounded-xl border border-white/[0.08] bg-[#0C0D0F] px-6 text-center">
        <p className="text-sm font-medium text-[#F4F2ED]">No graph relationships</p>
        <p className="mt-1.5 max-w-[260px] text-xs text-[#9A9DA5]">
          Enable Hybrid GraphRAG or adjust the contract filter to inspect Neo4j entities and links.
        </p>
      </div>
    )
  }

  return (
    <div
      ref={containerRef}
      className={`relative flex min-h-0 flex-col overflow-hidden bg-[#0C0D0F] ${
        isFullscreen ? 'fixed inset-0 z-50 h-screen w-screen' : 'h-full w-full'
      }`}
    >
      {/* Subtle top control strip */}
      <div className="absolute inset-x-3 top-3 z-20 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
          <div className="flex items-center gap-2 rounded-md border border-white/[0.08] bg-[#131519]/90 px-2.5 py-1 font-tech text-[10px] text-[#9A9DA5] backdrop-blur-md">
            <span className="h-1.5 w-1.5 rounded-full bg-[#38BDF8]" />
            <span>{graphData.nodes.length} nodes</span>
            <span className="text-white/[0.18]">·</span>
            <span>{graphData.links.length} edges</span>
            {dataSourceLabel && (
              <>
                <span className="text-white/[0.18]">·</span>
                <span className="text-[#F4F2ED]">{dataSourceLabel}</span>
              </>
            )}
          </div>

          {showCategoryFilters && !compact && (
            <div className="hidden flex-wrap items-center gap-1 xl:flex">
              {categoryCounts.map(([cat, count]) => {
                const meta = getCategoryMeta(cat)
                const active = activeCategories.size === 0 || activeCategories.has(cat)
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => toggleCategory(cat)}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[10px] font-medium transition backdrop-blur-md ${
                      active
                        ? 'border-white/[0.1] bg-[#131519]/90 text-[#F4F2ED]'
                        : 'border-white/[0.05] bg-[#0C0D0F]/70 text-[#6E727C]'
                    }`}
                  >
                    <span
                      className="h-1.5 w-1.5 rounded-full"
                      style={{ backgroundColor: active ? meta.color : '#4b5058' }}
                    />
                    <span>{meta.label}</span>
                    <span className="font-tech text-[#9A9DA5]">{count}</span>
                  </button>
                )
              })}
            </div>
          )}
        </div>

        <div className="pointer-events-auto flex items-center gap-1">
          {onModeChange && (
            <div className="flex rounded-md border border-white/[0.08] bg-[#131519]/90 p-0.5 backdrop-blur-md">
              {(['3d', '2d'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => onModeChange(m)}
                  className={`rounded px-2 py-0.5 font-tech text-[10px] uppercase transition ${
                    mode === m
                      ? 'bg-[#191C21] text-[#C9A66B]'
                      : 'text-[#9A9DA5] hover:text-[#F4F2ED]'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            onClick={() => setShowLabels((v) => !v)}
            title="Toggle node labels"
            className={`rounded-md border px-2 py-1 font-tech text-[10px] transition backdrop-blur-md ${
              showLabels
                ? 'border-white/[0.12] bg-[#131519]/90 text-[#F4F2ED]'
                : 'border-white/[0.08] bg-[#131519]/70 text-[#6E727C]'
            }`}
          >
            Aa
          </button>

          <button
            type="button"
            onClick={handleResetCamera}
            title="Reset camera"
            aria-label="Reset camera"
            className="rounded-md border border-white/[0.08] bg-[#131519]/90 p-1.5 text-[#9A9DA5] transition hover:border-white/[0.18] hover:text-[#F4F2ED] backdrop-blur-md"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={handleToggleFullscreen}
            title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
            aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
            className="rounded-md border border-white/[0.08] bg-[#131519]/90 p-1.5 text-[#9A9DA5] transition hover:border-white/[0.18] hover:text-[#F4F2ED] backdrop-blur-md"
          >
            {isFullscreen ? (
              <Minimize2 className="h-3.5 w-3.5" />
            ) : (
              <Maximize2 className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>

      {/* Force Graph Canvas */}
      <div className="min-h-0 flex-1">
        {mode === '3d' ? (
          <ForceGraph3D<SimNode, SimLink>
            ref={fg3dRef}
            width={size.width}
            height={size.height}
            graphData={graphData}
            backgroundColor="#0C0D0F"
            showNavInfo={false}
            nodeThreeObject={nodeThreeObject}
            nodeLabel={(n) => `${n.name} (${n.label}) — ${shortDocName(n.doc_name)} p.${n.page_number}`}
            linkColor={getLinkColor}
            linkOpacity={0.75}
            linkWidth={getLinkWidth}
            linkLabel={(l) => l.relation}
            linkDirectionalParticles={getLinkParticles}
            linkDirectionalParticleWidth={1.5}
            linkDirectionalParticleSpeed={0.0045}
            linkDirectionalParticleColor={() => '#38BDF8'}
            warmupTicks={40}
            cooldownTicks={90}
            onNodeHover={(node) => setHoveredNodeId(node ? node.id : null)}
            onLinkHover={(link) => {
              if (!link) {
                setHoveredLinkKey(null)
                return
              }
              setHoveredLinkKey(
                `${getEndpointId(link.source)}|${link.relation}|${getEndpointId(link.target)}`,
              )
            }}
            onNodeClick={(node) => {
              setSelectedLink(null)
              setSelectedNode(node)
              flyToNode(node)
            }}
            onLinkClick={(link) => {
              setSelectedNode(null)
              setSelectedLink(link)
            }}
            onBackgroundClick={() => {
              setSelectedNode(null)
              setSelectedLink(null)
            }}
          />
        ) : (
          <ForceGraph2D<SimNode, SimLink>
            ref={fg2dRef}
            width={size.width}
            height={size.height}
            graphData={graphData}
            backgroundColor="#0C0D0F"
            nodeColor={getNodeColor}
            nodeRelSize={5}
            nodeCanvasObject={(node, ctx, globalScale) => {
              const meta = getCategoryMeta(node.label)
              const dimmed = hasFocus && !highlightedNodeIds.has(node.id)
              const r = node.label === 'Contract' ? 5.6 : 3.2 + Math.min(2.2, node.degree * 0.25)
              const x = node.x ?? 0
              const y = node.y ?? 0

              ctx.save()
              ctx.globalAlpha = dimmed ? 0.2 : 0.96
              ctx.beginPath()
              ctx.arc(x, y, r, 0, Math.PI * 2, false)
              ctx.fillStyle = meta.color
              ctx.fill()

              if (node.id === selectedNode?.id) {
                ctx.beginPath()
                ctx.arc(x, y, r + 2.4, 0, Math.PI * 2, false)
                ctx.strokeStyle = '#C9A66B'
                ctx.lineWidth = 1.4 / Math.max(globalScale, 0.5)
                ctx.stroke()
              }

              const shouldLabel =
                showLabels &&
                !dimmed &&
                (globalScale > 1.2 ||
                  node.label === 'Contract' ||
                  node.id === selectedNode?.id ||
                  node.id === hoveredNodeId ||
                  graphData.nodes.length <= 24)

              if (shouldLabel) {
                const fontSize = Math.max(3.6, 11 / Math.max(globalScale, 0.85))
                ctx.font = `500 ${fontSize}px Inter, system-ui, sans-serif`
                ctx.textAlign = 'center'
                ctx.textBaseline = 'top'
                const label = node.name.length > 26 ? `${node.name.slice(0, 24)}…` : node.name
                ctx.fillStyle = node.id === selectedNode?.id ? '#C9A66B' : '#F4F2ED'
                ctx.fillText(label, x, y + r + 2.2)
              }
              ctx.restore()
            }}
            linkColor={getLinkColor}
            linkWidth={getLinkWidth}
            linkLabel={(l) => l.relation}
            linkDirectionalParticles={getLinkParticles}
            linkDirectionalParticleWidth={1.8}
            linkDirectionalParticleSpeed={0.0045}
            linkDirectionalParticleColor={() => '#38BDF8'}
            warmupTicks={50}
            cooldownTicks={90}
            onNodeHover={(node) => setHoveredNodeId(node ? node.id : null)}
            onLinkHover={(link) => {
              if (!link) {
                setHoveredLinkKey(null)
                return
              }
              setHoveredLinkKey(
                `${getEndpointId(link.source)}|${link.relation}|${getEndpointId(link.target)}`,
              )
            }}
            onNodeClick={(node) => {
              setSelectedLink(null)
              setSelectedNode(node)
              flyToNode(node)
            }}
            onLinkClick={(link) => {
              setSelectedNode(null)
              setSelectedLink(link)
            }}
            onBackgroundClick={() => {
              setSelectedNode(null)
              setSelectedLink(null)
            }}
          />
        )}
      </div>

      {/* Hint bar */}
      {!selectedNode && !selectedLink && (
        <div className="pointer-events-none absolute bottom-3 left-3 rounded border border-white/[0.06] bg-[#131519]/80 px-2 py-1 font-tech text-[10px] text-[#6E727C] backdrop-blur-sm">
          Drag to orbit · Scroll to zoom · Click node or edge for evidence
        </div>
      )}

      {/* Contextual Node Details Popup */}
      <AnimatePresence>
        {selectedNode && (
          <motion.div
            key={`node-pop-${selectedNode.id}`}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            transition={{ duration: 0.16 }}
            className="absolute right-3 bottom-3 left-3 z-30 max-h-[56%] overflow-y-auto rounded-lg border border-white/[0.12] bg-[#131519]/96 p-3.5 shadow-2xl shadow-black/75 backdrop-blur-md sm:left-auto sm:w-[320px]"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <span
                  className="inline-flex items-center gap-1.5 rounded border px-1.5 py-0.5 font-tech text-[10px]"
                  style={{
                    color: getCategoryMeta(selectedNode.label).color,
                    backgroundColor: getCategoryMeta(selectedNode.label).bg,
                    borderColor: getCategoryMeta(selectedNode.label).border,
                  }}
                >
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: getCategoryMeta(selectedNode.label).color }}
                  />
                  {getCategoryMeta(selectedNode.label).label}
                </span>
                <h4 className="mt-1.5 text-sm font-semibold text-[#F4F2ED]">
                  {selectedNode.name}
                </h4>
                <p className="mt-0.5 font-tech text-[10px] text-[#9A9DA5]">
                  {shortDocName(selectedNode.doc_name)} · Page {selectedNode.page_number}
                </p>
              </div>
              <button
                type="button"
                aria-label="Close entity details"
                onClick={() => setSelectedNode(null)}
                className="rounded p-1 text-[#9A9DA5] transition hover:bg-white/[0.06] hover:text-[#F4F2ED]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            {connectedEdgesForSelectedNode.length > 0 && (
              <div className="mt-3 border-t border-white/[0.08] pt-2.5">
                <div className="mb-1.5 font-tech text-[10px] uppercase tracking-wider text-[#6E727C]">
                  Connections ({connectedEdgesForSelectedNode.length})
                </div>
                <div className="max-h-32 space-y-1 overflow-y-auto pr-1">
                  {connectedEdgesForSelectedNode.map((rel, idx) => {
                    const srcId = getEndpointId(rel.source)
                    const tgtId = getEndpointId(rel.target)
                    const isOutgoing = srcId === selectedNode.id
                    const otherNode = getNodeById(isOutgoing ? tgtId : srcId)
                    return (
                      <button
                        key={`${srcId}-${rel.relation}-${tgtId}-${idx}`}
                        type="button"
                        onClick={() => {
                          setSelectedNode(null)
                          setSelectedLink(rel)
                        }}
                        className="flex w-full items-center justify-between gap-2 rounded border border-white/[0.06] bg-[#191C21]/70 px-2 py-1.5 text-left text-[11px] transition hover:border-[#38BDF8]/40"
                      >
                        <span className="truncate font-tech text-[10px] text-[#38BDF8]">
                          {isOutgoing ? '→' : '←'} {rel.relation}
                        </span>
                        <span className="truncate text-[#F4F2ED]">
                          {otherNode?.name ?? (isOutgoing ? tgtId : srcId)}
                        </span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={() =>
                onOpenEvidence({
                  doc_name: selectedNode.doc_name,
                  page_number: selectedNode.page_number,
                })
              }
              className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-md border border-[#C9A66B]/35 bg-[#C9A66B]/12 px-3 py-1.5 text-xs font-medium text-[#C9A66B] transition hover:bg-[#C9A66B]/20"
            >
              <span>Open PDF at Page {selectedNode.page_number}</span>
              <ExternalLink className="h-3 w-3" />
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Contextual Relationship Evidence Popup */}
      <AnimatePresence>
        {selectedLink && (
          <motion.div
            key={`link-pop-${selectedLink.relation}`}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            transition={{ duration: 0.16 }}
            className="absolute right-3 bottom-3 left-3 z-30 rounded-lg border border-[#38BDF8]/30 bg-[#131519]/96 p-3.5 shadow-2xl shadow-black/75 backdrop-blur-md sm:left-auto sm:w-[340px]"
          >
            <div className="flex items-start justify-between gap-2">
              <span className="font-tech text-[10px] uppercase tracking-wider text-[#38BDF8]">
                Relationship Evidence
              </span>
              <button
                type="button"
                aria-label="Close relationship evidence"
                onClick={() => setSelectedLink(null)}
                className="rounded p-0.5 text-[#9A9DA5] transition hover:bg-white/[0.06] hover:text-[#F4F2ED]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs">
              <span className="font-medium text-[#F4F2ED]">
                {getNodeById(getEndpointId(selectedLink.source))?.name ??
                  getEndpointId(selectedLink.source)}
              </span>
              <ArrowRight className="h-3 w-3 text-[#6E727C]" />
              <span className="rounded bg-[#38BDF8]/12 px-1.5 py-0.5 font-tech text-[10px] text-[#38BDF8]">
                {selectedLink.relation}
              </span>
              <ArrowRight className="h-3 w-3 text-[#6E727C]" />
              <span className="font-medium text-[#F4F2ED]">
                {getNodeById(getEndpointId(selectedLink.target))?.name ??
                  getEndpointId(selectedLink.target)}
              </span>
            </div>

            {selectedLink.evidence && (
              <blockquote className="mt-2.5 border-l-2 border-[#C9A66B] bg-[#C9A66B]/[0.05] px-2.5 py-2 text-[11px] leading-relaxed text-[#E6E3DC]">
                “{selectedLink.evidence}”
              </blockquote>
            )}

            <div className="mt-2.5 flex items-center justify-between gap-2">
              <span className="truncate font-tech text-[10px] text-[#9A9DA5]">
                {shortDocName(selectedLink.doc_name)} · p.{selectedLink.page_number}
              </span>
              <button
                type="button"
                onClick={() =>
                  onOpenEvidence({
                    doc_name: selectedLink.doc_name,
                    page_number: selectedLink.page_number,
                  })
                }
                className="inline-flex shrink-0 items-center gap-1 rounded border border-[#C9A66B]/35 bg-[#C9A66B]/12 px-2.5 py-1 text-[11px] font-medium text-[#C9A66B] transition hover:bg-[#C9A66B]/20"
              >
                <span>Open PDF</span>
                <ExternalLink className="h-3 w-3" />
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
