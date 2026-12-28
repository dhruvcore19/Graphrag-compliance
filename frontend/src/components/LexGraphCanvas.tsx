import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ForceGraph2D, { type ForceGraphMethods as ForceGraph2DMethods } from 'react-force-graph-2d'
import ForceGraph3D, { type ForceGraphMethods as ForceGraph3DMethods } from 'react-force-graph-3d'
import * as THREE from 'three'
import {
  ArrowRight,
  ExternalLink,
  Maximize2,
  Minimize2,
  Minus,
  Plus,
  RotateCcw,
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

interface LexGraphCanvasProps {
  nodes: GraphNodeDTO[]
  edges: GraphEdgeDTO[]
  mode: GraphRenderMode
  onModeChange: (mode: GraphRenderMode) => void
  onOpenEvidence: (citation: CitationRef) => void
  dataSource?: string
  highlightedIds?: Set<string>
}

function getEndpointId(endpoint: string | SimNode): string {
  return typeof endpoint === 'string' ? endpoint : endpoint.id
}

type Disposable = { dispose: () => void }

function disposeResources(resources: Disposable[]) {
  for (const resource of resources) {
    try {
      resource.dispose()
    } catch {
      // Ignore disposal errors.
    }
  }
}

function createLightTextSprite(text: string, bg: string, border: string, fg: string): THREE.Sprite {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')
  const fontSize = 32
  const paddingX = 18
  const paddingY = 10
  const truncated = text.length > 26 ? `${text.slice(0, 24)}…` : text

  if (ctx) {
    ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`
    const textWidth = ctx.measureText(truncated).width
    canvas.width = Math.ceil(textWidth + paddingX * 2)
    canvas.height = Math.ceil(fontSize + paddingY * 2)

    ctx.fillStyle = bg
    ctx.beginPath()
    ctx.roundRect(2, 2, canvas.width - 4, canvas.height - 4, 12)
    ctx.fill()
    ctx.strokeStyle = border
    ctx.lineWidth = 3
    ctx.stroke()

    ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = fg
    ctx.fillText(truncated, canvas.width / 2, canvas.height / 2 + 1)
  }

  const texture = new THREE.CanvasTexture(canvas)
  texture.minFilter = THREE.LinearFilter
  texture.magFilter = THREE.LinearFilter
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
  })
  const sprite = new THREE.Sprite(material)
  const scaleFactor = 0.12
  sprite.scale.set((canvas.width || 120) * scaleFactor, (canvas.height || 40) * scaleFactor, 1)
  return sprite
}

export function LexGraphCanvas({
  nodes,
  edges,
  mode,
  onModeChange,
  onOpenEvidence,
  dataSource,
  highlightedIds,
}: LexGraphCanvasProps) {
  const panelRef = useRef<HTMLDivElement | null>(null)
  const wrapRef = useRef<HTMLDivElement | null>(null)
  const fg2dRef = useRef<ForceGraph2DMethods<SimNode, SimLink> | undefined>(undefined)
  const fg3dRef = useRef<ForceGraph3DMethods<SimNode, SimLink> | undefined>(undefined)
  const nodeResourcesRef = useRef(new Map<string, Disposable[]>())

  const [size, setSize] = useState({ width: 760, height: 480 })
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [zoomPct, setZoomPct] = useState(100)
  const [activeCategories, setActiveCategories] = useState<Set<string>>(new Set())
  const [selectedNode, setSelectedNode] = useState<SimNode | null>(null)
  const [selectedLink, setSelectedLink] = useState<SimLink | null>(null)
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null)

  useEffect(() => {
    return () => {
      for (const resources of nodeResourcesRef.current.values()) {
        disposeResources(resources)
      }
      nodeResourcesRef.current.clear()
    }
  }, [])

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const update = () => {
      const rect = el.getBoundingClientRect()
      if (rect.width > 20 && rect.height > 20) {
        setSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) })
      }
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => observer.disconnect()
  }, [isFullscreen])

  useEffect(() => {
    const onFs = () => setIsFullscreen(document.fullscreenElement === panelRef.current)
    document.addEventListener('fullscreenchange', onFs)
    return () => document.removeEventListener('fullscreenchange', onFs)
  }, [])

  const categoryCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const n of nodes) {
      counts.set(n.label, (counts.get(n.label) ?? 0) + 1)
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1])
  }, [nodes])

  const graphData = useMemo(() => {
    const allowedNodes =
      activeCategories.size === 0
        ? nodes
        : nodes.filter((n) => activeCategories.has(n.label))
    const allowedIds = new Set(allowedNodes.map((n) => n.id))
    const degreeMap = new Map<string, number>()
    const links: SimLink[] = []
    for (const e of edges) {
      if (!allowedIds.has(e.source) || !allowedIds.has(e.target)) continue
      degreeMap.set(e.source, (degreeMap.get(e.source) ?? 0) + 1)
      degreeMap.set(e.target, (degreeMap.get(e.target) ?? 0) + 1)
      links.push({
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
    return { nodes: simNodes, links }
  }, [nodes, edges, activeCategories])

  useEffect(() => {
    const activeNodeIds =
      mode === '3d' ? new Set(graphData.nodes.map((node) => node.id)) : new Set<string>()
    for (const [nodeId, resources] of nodeResourcesRef.current) {
      if (!activeNodeIds.has(nodeId)) {
        disposeResources(resources)
        nodeResourcesRef.current.delete(nodeId)
      }
    }
  }, [graphData.nodes, mode])

  // Select a helpful default node once data arrives
  useEffect(() => {
    if (graphData.nodes.length === 0) {
      setSelectedNode(null)
      return
    }
    if (selectedNode && graphData.nodes.some((n) => n.id === selectedNode.id)) return
    const preferred =
      graphData.nodes.find((n) => highlightedIds?.has(n.id)) ??
      graphData.nodes.find((n) => n.label === 'Clause') ??
      graphData.nodes.find((n) => n.label === 'Contract') ??
      graphData.nodes[0]
    setSelectedNode(preferred ?? null)
  }, [graphData.nodes, highlightedIds, selectedNode])

  const focusedNodeIds = useMemo(() => {
    const set = new Set<string>()
    const focusId = hoveredNodeId ?? selectedNode?.id
    if (focusId) {
      set.add(focusId)
      for (const l of graphData.links) {
        const s = getEndpointId(l.source)
        const t = getEndpointId(l.target)
        if (s === focusId) set.add(t)
        if (t === focusId) set.add(s)
      }
    } else if (highlightedIds && highlightedIds.size > 0) {
      for (const id of highlightedIds) set.add(id)
    }
    return set
  }, [hoveredNodeId, selectedNode, graphData.links, highlightedIds])

  const hasFocus = focusedNodeIds.size > 0

  const handleReset = useCallback(() => {
    setActiveCategories(new Set())
    setSelectedLink(null)
    setZoomPct(100)
    if (mode === '2d') {
      fg2dRef.current?.zoomToFit(450, 44)
    } else {
      fg3dRef.current?.zoomToFit(450, 44)
    }
  }, [mode])

  useEffect(() => {
    if (mode === '2d' && fg2dRef.current) {
      const charge = fg2dRef.current.d3Force('charge') as { strength?: (s: number) => void } | undefined
      if (charge?.strength) charge.strength(-175)
      const link = fg2dRef.current.d3Force('link') as { distance?: (d: number) => void } | undefined
      if (link?.distance) link.distance(76)
      fg2dRef.current.d3ReheatSimulation()
    }
    const timer = window.setTimeout(() => {
      if (mode === '2d') fg2dRef.current?.zoomToFit(450, 48)
      else fg3dRef.current?.zoomToFit(450, 48)
    }, 550)
    return () => window.clearTimeout(timer)
  }, [mode, graphData.nodes.length])

  const adjustZoom = (delta: number) => {
    const nextPct = Math.max(60, Math.min(200, zoomPct + delta))
    setZoomPct(nextPct)
    if (mode === '2d' && fg2dRef.current) {
      const currentZoom = fg2dRef.current.zoom() || 1
      fg2dRef.current.zoom(Math.max(0.4, Math.min(6, currentZoom * (nextPct / zoomPct))), 240)
    } else if (mode === '3d' && fg3dRef.current) {
      const pos = fg3dRef.current.camera().position
      const factor = zoomPct / nextPct
      fg3dRef.current.cameraPosition(
        { x: pos.x * factor, y: pos.y * factor, z: pos.z * factor },
        undefined,
        240,
      )
    }
  }

  const toggleFullscreen = () => {
    const el = panelRef.current
    if (!el) return
    if (document.fullscreenElement === el) {
      document.exitFullscreen().catch(() => undefined)
    } else if (el.requestFullscreen) {
      el.requestFullscreen().catch(() => setIsFullscreen((v) => !v))
    } else {
      setIsFullscreen((v) => !v)
    }
  }

  const toggleCategory = (cat: string) => {
    setActiveCategories((prev) => {
      const next = new Set(prev)
      if (next.has(cat)) next.delete(cat)
      else next.add(cat)
      return next
    })
  }

  const connectedEdges = useMemo(() => {
    if (!selectedNode) return []
    return graphData.links.filter(
      (l) =>
        getEndpointId(l.source) === selectedNode.id ||
        getEndpointId(l.target) === selectedNode.id,
    )
  }, [selectedNode, graphData.links])

  const getNodeById = (id: string) => graphData.nodes.find((n) => n.id === id)

  const nodeThreeObject = useCallback(
    (node: SimNode) => {
      const previousResources = nodeResourcesRef.current.get(node.id)
      if (previousResources) disposeResources(previousResources)
      const resources: Disposable[] = []
      const group = new THREE.Group()
      const meta = getCategoryMeta(node.label)
      const dimmed = hasFocus && !focusedNodeIds.has(node.id)
      const isSelected = node.id === selectedNode?.id
      const radius = node.label === 'Contract' ? 5.2 : Math.min(4.6, 2.8 + node.degree * 0.25)

      if (isSelected) {
        const ringGeo = new THREE.RingGeometry(radius + 1.4, radius + 2.2, 24)
        const ringMat = new THREE.MeshBasicMaterial({
          color: '#B8893B',
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
        })
        group.add(new THREE.Mesh(ringGeo, ringMat))
        resources.push(ringGeo, ringMat)
      }

      const geo = new THREE.SphereGeometry(radius, 18, 18)
      const mat = new THREE.MeshBasicMaterial({
        color: meta.color,
        transparent: true,
        opacity: dimmed ? 0.22 : 0.96,
      })
      group.add(new THREE.Mesh(geo, mat))
      resources.push(geo, mat)

      if (!dimmed && (isSelected || node.label === 'Contract' || node.id === hoveredNodeId || graphData.nodes.length <= 28)) {
        const sprite = createLightTextSprite(
          node.name,
          isSelected ? '#FFEEDA' : 'rgba(255,255,255,0.92)',
          isSelected ? '#B8893B' : '#D8D2C5',
          isSelected ? '#432C00' : '#141A2B',
        )
        sprite.position.set(0, radius + 4.8, 0)
        group.add(sprite)
        if (sprite.material.map) resources.push(sprite.material.map)
        resources.push(sprite.material)
      }

      nodeResourcesRef.current.set(node.id, resources)
      return group
    },
    [hasFocus, focusedNodeIds, selectedNode, hoveredNodeId, graphData.nodes.length],
  )

  return (
    <div
      ref={panelRef}
      className={`overflow-hidden rounded-[20px] border border-[#E8E4DA] bg-white paper-shadow ${
        isFullscreen ? 'fixed inset-0 z-50 flex flex-col rounded-none' : ''
      }`}
    >
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E8E4DA] bg-[#F7F5F0]/75 px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-1.5">
          {categoryCounts.map(([cat, count]) => {
            const meta = getCategoryMeta(cat)
            const active = activeCategories.size === 0 || activeCategories.has(cat)
            return (
              <button
                key={cat}
                type="button"
                aria-pressed={active}
                onClick={() => toggleCategory(cat)}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 font-sans text-xs font-medium transition-all ${
                  active ? 'opacity-100' : 'opacity-40'
                }`}
                style={{
                  backgroundColor: meta.bg,
                  borderColor: meta.border,
                  color: meta.text,
                }}
              >
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: meta.color }} />
                <span>{meta.label}</span>
                <span className="font-tech text-[11px] opacity-70">{count}</span>
              </button>
            )
          })}
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-full border border-[#E8E4DA] bg-[#EFECE4] p-0.5">
            {(['2d', '3d'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => onModeChange(m)}
                className={`cursor-pointer rounded-full px-3 py-1 font-tech text-[11px] font-medium uppercase transition ${
                  mode === m
                    ? 'bg-white text-[#141A2B] shadow-sm'
                    : 'text-[#4F586B] hover:text-[#141A2B]'
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <div className="inline-flex items-center gap-0.5 rounded-full border border-[#E8E4DA] bg-white px-1.5 py-0.5">
            <button
              type="button"
              aria-label="Zoom out"
              onClick={() => adjustZoom(-15)}
              className="cursor-pointer rounded-full p-1 text-[#4F586B] hover:bg-[#EFECE4] hover:text-[#141A2B]"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-[38px] text-center font-tech text-[11px] text-[#4F586B]">
              {zoomPct}%
            </span>
            <button
              type="button"
              aria-label="Zoom in"
              onClick={() => adjustZoom(15)}
              className="cursor-pointer rounded-full p-1 text-[#4F586B] hover:bg-[#EFECE4] hover:text-[#141A2B]"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>

          <button
            type="button"
            onClick={handleReset}
            className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[#E8E4DA] bg-white px-3 py-1.5 font-sans text-xs font-medium text-[#4F586B] transition hover:border-[#B8893B] hover:text-[#141A2B]"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>

          <button
            type="button"
            aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
            onClick={toggleFullscreen}
            className="inline-flex cursor-pointer items-center justify-center rounded-full border border-[#E8E4DA] bg-white p-1.5 text-[#4F586B] transition hover:border-[#B8893B] hover:text-[#141A2B]"
          >
            {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>

      {/* Canvas + Evidence Drawer */}
      <div className={`grid grid-cols-1 lg:grid-cols-12 ${isFullscreen ? 'flex-1 min-h-0' : ''}`}>
        <div
          ref={wrapRef}
          className={`relative lg:col-span-8 bg-[#FAF8F4] ${isFullscreen ? 'h-full min-h-[420px]' : 'h-[480px]'}`}
        >
          {graphData.nodes.length === 0 ? (
            <div className="flex h-full items-center justify-center px-6 text-center text-sm text-[#4F586B]">
              No graph nodes match the selected filter. Click Reset to view all entities.
            </div>
          ) : mode === '2d' ? (
            <ForceGraph2D<SimNode, SimLink>
              ref={fg2dRef}
              width={size.width}
              height={size.height}
              graphData={graphData}
              backgroundColor="#FAF8F4"
              nodeRelSize={6}
              warmupTicks={60}
              cooldownTicks={100}
              nodeCanvasObject={(node, ctx, globalScale) => {
                const meta = getCategoryMeta(node.label)
                const dimmed = hasFocus && !focusedNodeIds.has(node.id)
                const isSelected = node.id === selectedNode?.id
                const r = node.label === 'Contract' ? 9.5 : 6.2 + Math.min(3, node.degree * 0.35)
                const x = node.x ?? 0
                const y = node.y ?? 0

                ctx.save()
                ctx.globalAlpha = dimmed ? 0.2 : 1

                if (isSelected) {
                  ctx.beginPath()
                  ctx.arc(x, y, r + 4.5, 0, Math.PI * 2, false)
                  ctx.strokeStyle = '#B8893B'
                  ctx.lineWidth = 2.2 / Math.max(globalScale, 0.7)
                  ctx.stroke()
                }

                ctx.beginPath()
                ctx.arc(x, y, r, 0, Math.PI * 2, false)
                ctx.fillStyle = meta.bg
                ctx.fill()
                ctx.strokeStyle = meta.color
                ctx.lineWidth = 1.8 / Math.max(globalScale, 0.7)
                ctx.stroke()

                ctx.beginPath()
                ctx.arc(x, y, r * 0.34, 0, Math.PI * 2, false)
                ctx.fillStyle = meta.color
                ctx.fill()

                const showLabel =
                  !dimmed &&
                  (globalScale > 0.9 ||
                    isSelected ||
                    node.id === hoveredNodeId ||
                    node.label === 'Contract' ||
                    graphData.nodes.length <= 28)

                if (showLabel) {
                  const fontSize = Math.max(4.5, 11 / Math.max(globalScale, 0.9))
                  ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`
                  ctx.textAlign = 'center'
                  ctx.textBaseline = 'top'
                  const label = node.name.length > 24 ? `${node.name.slice(0, 22)}…` : node.name
                  const tw = ctx.measureText(label).width
                  const padX = fontSize * 0.42
                  const padY = fontSize * 0.22
                  const ly = y + r + 3
                  ctx.fillStyle = isSelected ? 'rgba(255, 238, 218, 0.95)' : 'rgba(250, 248, 244, 0.92)'
                  ctx.beginPath()
                  ctx.roundRect(x - tw / 2 - padX, ly - padY, tw + padX * 2, fontSize + padY * 2, fontSize * 0.4)
                  ctx.fill()
                  ctx.fillStyle = meta.text
                  ctx.fillText(label, x, ly)
                }
                ctx.restore()
              }}
              linkColor={(link) => {
                const s = getEndpointId(link.source)
                const t = getEndpointId(link.target)
                const isActive =
                  selectedLink &&
                  getEndpointId(selectedLink.source) === s &&
                  getEndpointId(selectedLink.target) === t &&
                  selectedLink.relation === link.relation
                if (isActive) return '#B8893B'
                if (hasFocus && focusedNodeIds.has(s) && focusedNodeIds.has(t)) {
                  return 'rgba(20, 26, 43, 0.62)'
                }
                return hasFocus ? 'rgba(20, 26, 43, 0.08)' : 'rgba(20, 26, 43, 0.24)'
              }}
              linkWidth={(link) => {
                const s = getEndpointId(link.source)
                const t = getEndpointId(link.target)
                if (hasFocus && focusedNodeIds.has(s) && focusedNodeIds.has(t)) return 2
                return 1.2
              }}
              linkDirectionalArrowLength={3.5}
              linkDirectionalArrowRelPos={0.82}
              linkLabel={(l) => `${l.relation} (${shortDocName(l.doc_name)}, p.${l.page_number})`}
              nodeLabel={(n) => `${n.name} (${getCategoryMeta(n.label).label})`}
              onNodeHover={(node) => setHoveredNodeId(node ? node.id : null)}
              onNodeClick={(node) => {
                setSelectedLink(null)
                setSelectedNode(node)
              }}
              onLinkClick={(link) => {
                setSelectedLink(link)
              }}
            />
          ) : (
            <ForceGraph3D<SimNode, SimLink>
              ref={fg3dRef}
              width={size.width}
              height={size.height}
              graphData={graphData}
              backgroundColor="#FAF8F4"
              showNavInfo={false}
              nodeThreeObject={nodeThreeObject}
              nodeLabel={(n) => `${n.name} (${getCategoryMeta(n.label).label})`}
              linkColor={(link) => {
                const s = getEndpointId(link.source)
                const t = getEndpointId(link.target)
                return hasFocus && focusedNodeIds.has(s) && focusedNodeIds.has(t)
                  ? '#B8893B'
                  : 'rgba(20, 26, 43, 0.28)'
              }}
              linkOpacity={0.65}
              linkWidth={(link) => {
                const s = getEndpointId(link.source)
                const t = getEndpointId(link.target)
                return hasFocus && focusedNodeIds.has(s) && focusedNodeIds.has(t) ? 1.8 : 0.8
              }}
              linkLabel={(l) => l.relation}
              warmupTicks={50}
              cooldownTicks={90}
              onNodeHover={(node) => setHoveredNodeId(node ? node.id : null)}
              onNodeClick={(node) => {
                setSelectedLink(null)
                setSelectedNode(node)
              }}
              onLinkClick={(link) => setSelectedLink(link)}
            />
          )}

          {/* Subtle bottom-left status badge */}
          <div className="pointer-events-none absolute bottom-3 left-3 inline-flex items-center gap-2 rounded-full border border-[#E8E4DA] bg-white/90 px-3 py-1 font-tech text-[11px] text-[#4F586B] backdrop-blur-sm">
            <span className="h-1.5 w-1.5 rounded-full bg-[#0F8F6B]" />
            <span>
              {graphData.nodes.length} nodes · {graphData.links.length} relationships
            </span>
            {dataSource && (
              <>
                <span className="text-[#D8D2C5]">|</span>
                <span className="text-[#8A6420]">{dataSource}</span>
              </>
            )}
          </div>
        </div>

        {/* Right Evidence Drawer */}
        <aside className="lg:col-span-4 flex flex-col justify-between gap-4 border-t border-[#E8E4DA] bg-white p-6 lg:border-t-0 lg:border-l">
          {selectedLink ? (
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between gap-2">
                <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                  Relationship Evidence
                </span>
                <button
                  type="button"
                  onClick={() => setSelectedLink(null)}
                  className="cursor-pointer font-tech text-[11px] text-[#4F586B] hover:text-[#141A2B]"
                >
                  Back to node
                </button>
              </div>

              <div className="rounded-xl border border-[#E8E4DA] bg-[#F7F5F0] p-3.5 font-tech text-xs text-[#141A2B]">
                <div className="font-medium">
                  {getNodeById(getEndpointId(selectedLink.source))?.name ?? getEndpointId(selectedLink.source)}
                </div>
                <div className="my-1.5 inline-flex items-center gap-1 rounded-full bg-[#FFEEDA] px-2.5 py-0.5 text-[11px] text-[#432C00]">
                  <ArrowRight className="h-3 w-3" />
                  {selectedLink.relation}
                </div>
                <div className="font-medium">
                  {getNodeById(getEndpointId(selectedLink.target))?.name ?? getEndpointId(selectedLink.target)}
                </div>
              </div>

              {selectedLink.evidence && (
                <blockquote className="rounded-xl border border-[#1F6FEB]/25 bg-[#EDF0FF]/60 p-3.5 text-sm leading-relaxed text-[#141A2B]">
                  “{selectedLink.evidence}”
                </blockquote>
              )}

              <button
                type="button"
                onClick={() =>
                  onOpenEvidence({
                    doc_name: selectedLink.doc_name,
                    page_number: selectedLink.page_number,
                  })
                }
                className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-full border border-[#B8893B] bg-[#FFEEDA] px-4 py-2 text-xs font-semibold text-[#432C00] transition hover:bg-[#f6dfb8]"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open {shortDocName(selectedLink.doc_name)} · p.{selectedLink.page_number}
              </button>
            </div>
          ) : selectedNode ? (
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between gap-2">
                <span className="font-tech text-[11px] uppercase tracking-wider text-[#8A6420]">
                  Evidence Drawer
                </span>
                <span
                  className="rounded-full border px-2.5 py-0.5 font-tech text-[11px] font-medium"
                  style={{
                    backgroundColor: getCategoryMeta(selectedNode.label).bg,
                    borderColor: getCategoryMeta(selectedNode.label).border,
                    color: getCategoryMeta(selectedNode.label).text,
                  }}
                >
                  {getCategoryMeta(selectedNode.label).label}
                </span>
              </div>

              <div>
                <h3 className="font-editorial text-[28px] leading-tight text-[#141A2B]">
                  {selectedNode.name}
                </h3>
                <p className="mt-1 font-tech text-xs text-[#4F586B]">
                  {shortDocName(selectedNode.doc_name)} · Page {selectedNode.page_number}
                </p>
              </div>

              {connectedEdges.length > 0 && (
                <div className="space-y-2">
                  <div className="font-tech text-[11px] uppercase tracking-wider text-[#6F7787]">
                    Connected relationships ({connectedEdges.length})
                  </div>
                  <div className="max-h-[210px] space-y-1.5 overflow-y-auto pr-1">
                    {connectedEdges.slice(0, 12).map((rel, idx) => {
                      const sId = getEndpointId(rel.source)
                      const tId = getEndpointId(rel.target)
                      const outgoing = sId === selectedNode.id
                      const other = getNodeById(outgoing ? tId : sId)
                      return (
                        <button
                          key={`${sId}-${rel.relation}-${tId}-${idx}`}
                          type="button"
                          onClick={() => setSelectedLink(rel)}
                          className="w-full cursor-pointer rounded-xl border border-[#E8E4DA] bg-[#F7F5F0]/80 px-3 py-2 text-left transition hover:border-[#B8893B]"
                        >
                          <div className="font-tech text-[11px] text-[#8A6420]">
                            {outgoing ? '→' : '←'} {rel.relation}
                          </div>
                          <div className="truncate text-xs font-medium text-[#141A2B]">
                            {other?.name ?? (outgoing ? tId : sId)}
                          </div>
                        </button>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="my-auto text-center text-sm text-[#4F586B]">
              Click any node or relationship in the graph to inspect its source evidence.
            </div>
          )}

          {selectedNode && (
            <div className="flex items-center justify-between border-t border-[#E8E4DA] pt-3">
              <span className="font-tech text-[11px] text-[#6F7787]">
                {selectedNode.degree} link{selectedNode.degree === 1 ? '' : 's'}
              </span>
              <button
                type="button"
                onClick={() =>
                  onOpenEvidence({
                    doc_name: selectedNode.doc_name,
                    page_number: selectedNode.page_number,
                  })
                }
                className="inline-flex cursor-pointer items-center gap-1 text-xs font-semibold text-[#1F6FEB] hover:underline"
              >
                Open PDF p.{selectedNode.page_number}
                <ExternalLink className="h-3 w-3" />
              </button>
            </div>
          )}
        </aside>
      </div>
    </div>
  )
}
