import { useEffect, useRef } from 'react'

interface NodePoint {
  x: number
  y: number
  z: number
  color: string
  radius: number
  label?: string
}

const NODES: NodePoint[] = [
  { x: 0, y: -0.05, z: 0, color: '#F4F2ED', radius: 3.4 },
  { x: -0.78, y: -0.45, z: 0.25, color: '#C9A66B', radius: 2.5 },
  { x: 0.8, y: -0.32, z: -0.3, color: '#38BDF8', radius: 2.5 },
  { x: -0.35, y: 0.72, z: -0.35, color: '#34D399', radius: 2.2 },
  { x: 0.62, y: 0.56, z: 0.48, color: '#C9A66B', radius: 2.3 },
  { x: -0.82, y: 0.28, z: -0.48, color: '#38BDF8', radius: 1.9 },
  { x: 0.24, y: -0.82, z: 0.36, color: '#38BDF8', radius: 2.0 },
  { x: 0.08, y: 0.3, z: 0.82, color: '#C9A66B', radius: 1.9 },
  { x: 0.42, y: 0.06, z: -0.82, color: '#34D399', radius: 1.8 },
  { x: -0.42, y: -0.58, z: -0.62, color: '#9BA8C7', radius: 1.7 },
]

const EDGES: Array<[number, number, string]> = [
  [0, 1, 'rgba(201,166,107,0.48)'],
  [0, 2, 'rgba(56,189,248,0.45)'],
  [0, 3, 'rgba(52,211,153,0.34)'],
  [0, 4, 'rgba(201,166,107,0.42)'],
  [0, 7, 'rgba(201,166,107,0.32)'],
  [1, 5, 'rgba(56,189,248,0.28)'],
  [1, 6, 'rgba(201,166,107,0.26)'],
  [1, 9, 'rgba(255,255,255,0.16)'],
  [2, 4, 'rgba(56,189,248,0.34)'],
  [2, 6, 'rgba(56,189,248,0.24)'],
  [2, 8, 'rgba(52,211,153,0.26)'],
  [3, 5, 'rgba(52,211,153,0.20)'],
  [3, 7, 'rgba(201,166,107,0.24)'],
  [3, 8, 'rgba(255,255,255,0.14)'],
  [4, 7, 'rgba(201,166,107,0.30)'],
  [6, 9, 'rgba(56,189,248,0.20)'],
  [8, 9, 'rgba(255,255,255,0.12)'],
]

/**
 * Restrained 3D-projected geometric legal knowledge lattice.
 * Renders on a crisp HiDPI 2D canvas to avoid consuming an extra WebGL context.
 */
export function HeroLattice() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const size = 216
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = size * dpr
    canvas.height = size * dpr
    canvas.style.width = `${size}px`
    canvas.style.height = `${size}px`
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    let angleY = 0.55
    let targetTiltX = 0.28
    let targetTiltY = 0
    let currentTiltX = 0.28
    let currentTiltY = 0
    let rafId = 0

    const onPointerMove = (e: MouseEvent) => {
      if (reducedMotion) return
      const nx = e.clientX / Math.max(window.innerWidth, 1) - 0.5
      const ny = e.clientY / Math.max(window.innerHeight, 1) - 0.5
      targetTiltY = nx * 0.45
      targetTiltX = 0.28 + ny * 0.35
    }

    const draw = () => {
      ctx.clearRect(0, 0, size, size)

      if (!reducedMotion) {
        angleY += 0.0028
      }
      currentTiltX += (targetTiltX - currentTiltX) * 0.04
      currentTiltY += (targetTiltY - currentTiltY) * 0.04

      const ry = angleY + currentTiltY
      const rx = currentTiltX
      const cosY = Math.cos(ry)
      const sinY = Math.sin(ry)
      const cosX = Math.cos(rx)
      const sinX = Math.sin(rx)

      const projected = NODES.map((n) => {
        const x1 = n.x * cosY - n.z * sinY
        const z1 = n.x * sinY + n.z * cosY
        const y2 = n.y * cosX - z1 * sinX
        const z2 = n.y * sinX + z1 * cosX
        const depth = 3.1 / (3.1 - z2)
        return {
          sx: size / 2 + x1 * 76 * depth,
          sy: size / 2 + y2 * 76 * depth,
          z: z2,
          scale: depth,
          color: n.color,
          radius: n.radius,
        }
      })

      // Subtle architectural outer ring
      ctx.beginPath()
      ctx.arc(size / 2, size / 2, 92, 0, Math.PI * 2)
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)'
      ctx.lineWidth = 1
      ctx.stroke()

      // Fine connecting lines
      for (const [a, b, color] of EDGES) {
        const pa = projected[a]
        const pb = projected[b]
        ctx.beginPath()
        ctx.moveTo(pa.sx, pa.sy)
        ctx.lineTo(pb.sx, pb.sy)
        ctx.strokeStyle = color
        ctx.lineWidth = 0.9
        ctx.stroke()
      }

      // Draw nodes back-to-front
      const sorted = [...projected].sort((a, b) => a.z - b.z)
      for (const p of sorted) {
        const alpha = Math.max(0.45, Math.min(1, 0.78 + p.z * 0.25))
        ctx.save()
        ctx.globalAlpha = alpha
        ctx.beginPath()
        ctx.arc(p.sx, p.sy, p.radius * p.scale, 0, Math.PI * 2)
        ctx.fillStyle = p.color
        ctx.fill()
        ctx.restore()
      }

      if (!reducedMotion) {
        rafId = window.requestAnimationFrame(draw)
      }
    }

    window.addEventListener('mousemove', onPointerMove, { passive: true })
    draw()

    return () => {
      window.removeEventListener('mousemove', onPointerMove)
      if (rafId) window.cancelAnimationFrame(rafId)
    }
  }, [])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none select-none opacity-95"
    />
  )
}
