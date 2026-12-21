import { useEffect, useRef, useState } from 'react'
import { Maximize, Minus, Plus, RotateCcw, Minimize } from 'lucide-react'
import type { Neighbor } from '../types'
import { apiPost, errorMessage } from '../api'
import { ErrorNote } from '../components/ui'

const centers = ['金箍棒', '菩萨', '唐僧', '花果山', '八戒']
const colors = ['#3478f6', '#169e85', '#8d6bce', '#df9726', '#dc6975']
const desktop = [
  [0.49, 0.48],
  [0.221, 0.275],
  [0.246, 0.698],
  [0.763, 0.26],
  [0.775, 0.695],
]
const phone = [
  [0.5, 0.46],
  [0.245, 0.17],
  [0.24, 0.725],
  [0.74, 0.193],
  [0.75, 0.705],
]
interface Point {
  x: number
  y: number
  word: string
  color: string
  radius: number
  root: boolean
  rank: number
}

// 每组独立排布。边表示真实近邻，屏幕距离不作为相似度。
function layout(width: number, height: number, groups: Neighbor[][], zoom: number) {
  const small = width < 480
  const r = Math.min(width / (small ? 4.5 : 6), height / (small ? 5.4 : 3.95))
  const points: Point[] = []
  const lines: React.ReactNode[] = []
  function scaled(n: number, len: number) {
    return len / 2 + (n - 0.5) * len * zoom
  }
  ;(small ? phone : desktop).forEach(([cx, cy], k) => {
    const a = scaled(cx, width),
      b = scaled(cy, height),
      color = colors[k]
    const radius = (k === 0 ? 11 : 8) * Math.min(1.4, zoom)
    points.push({ x: a, y: b, word: centers[k], color, root: true, rank: -1, radius })
    groups[k]?.slice(0, small ? 10 : width < 620 ? 15 : 20).forEach(({ word }, i) => {
      const angle = [-0.19, 2.82, 0.98, -2.26][i] ?? i * 2.39996 + k * 0.81
      const size = (i < 4 ? 6.4 : 2.6 + (1.85 * (1 + Math.sin(6.95 * i + k))) / 2) * Math.min(1.3, zoom)
      const d =
        (i < 4 ? [0.82, 0.76, 0.78, 0.8][i] : 0.48 + (0.66 * ((i * 13 + k * 7) % 23)) / 23) *
        r *
        (k === 0 ? 1.14 : 0.95) *
        zoom
      let x = a,
        y = b
      for (let j = 0; j < 25; j++) {
        const theta = angle + j * 0.37,
          dist = d * (1 - 0.09 * (j % 3))
        x = a + Math.cos(theta) * dist * (small ? 0.91 : 1.18)
        y = b + Math.sin(theta) * dist * 0.81
        if (
          points.every(
            (p) =>
              Math.hypot(p.x - x, p.y - y) > size + p.radius + 6 &&
              (!p.root || Math.abs(p.x - x) > 32 || Math.abs(p.y - y - 16) > size + 9),
          )
        )
          break
      }
      lines.push(
        <line
          key={k + '-' + i}
          x1={a}
          y1={b}
          x2={x}
          y2={y}
          stroke={color}
          strokeWidth={i < 4 ? 1.3 : 0.9}
          opacity={i < 4 ? 0.45 : 0.26}
        />,
      )
      points.push({ x, y, color, word, radius: size, rank: i, root: false })
    })
  })
  return { points, lines }
}
function labels(points: Point[], w: number, h: number, selected: string) {
  const used = points.filter((p) => p.root).map((p) => [p.x, p.y - 18, 31])
  return points.map(({ x, y, word, radius, root, rank, color }, i) => {
    const on = word === selected
    if (!root && !on && rank >= (w < 480 ? 0 : w < 620 ? 2 : 4)) return null
    const half = word.length * 6.6 + 2
    const choices = root
      ? [[0, -radius - 10]]
      : [
          [0, -13],
          [0, 21],
          [half + 11, 4],
          [-half - 11, 4],
        ]
    for (const [dx, dy] of choices) {
      const a = x + dx,
        b = y + dy
      if (
        !root &&
        (a - half < 4 ||
          a + half > w - 4 ||
          b < 17 ||
          b > h - 14 ||
          (a < 145 && b > h - 40) ||
          (a > w - 108 && b > h - 45) ||
          points.some((p) => Math.abs(p.x - a) < half + p.radius && Math.abs(p.y - b + 4) < p.radius + 7) ||
          used.some(([l, t, wd]) => Math.abs(l - a) < wd + half + 4 && Math.abs(t - b) < 19))
      )
        continue
      used.push([a, b, half])
      return (
        <text
          key={i}
          x={a}
          y={b}
          textAnchor="middle"
          fill={on ? color : root ? '#333741' : '#4e535d'}
          fontSize={root ? (w < 480 ? 13 : 15) : 12.5}
          fontWeight={root || on ? 650 : 450}
          stroke="#fcfcfd"
          strokeWidth={4}
          paintOrder="stroke"
          pointerEvents="none"
        >
          {word}
        </text>
      )
    }
    return null
  })
}
export function WordGraph({ selected, select }: { selected: string; select: (word: string) => void }) {
  const ref = useRef<SVGSVGElement>(null)
  const [size, resize] = useState([0, 0])
  const [groups, setGroups] = useState<Neighbor[][]>([])
  const [zoom, scale] = useState(1)
  const [full, expand] = useState(false)
  const [error, fail] = useState('')
  const [retry, refresh] = useState(0)
  useEffect(() => {
    let alive = true
    fail('')
    Promise.all(
      centers.map((word) =>
        apiPost<{ neighbors: Neighbor[] }>('/embedding/neighbors', { model: 'cbow', word, top_k: 20 }),
      ),
    )
      .then((rows) => {
        if (alive) setGroups(rows.map((r) => r.neighbors))
      })
      .catch((e) => {
        if (alive) fail(errorMessage(e))
      })
    return () => {
      alive = false
    }
  }, [retry])
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => resize([entry.contentRect.width, entry.contentRect.height]))
    observer.observe(ref.current!)
    const exit = (e: KeyboardEvent) => {
      if (e.key === 'Escape') expand(false)
    }
    window.addEventListener('keydown', exit)
    return () => {
      observer.disconnect()
      window.removeEventListener('keydown', exit)
    }
  }, [])
  const [w, h] = size
  const { points, lines } = layout(w, h, groups, zoom)
  return (
    <>
      {error && <ErrorNote message={error} onRetry={() => refresh((n) => n + 1)} />}
      <div id="viz" className={full ? 'full' : ''}>
        <svg ref={ref} id="graph" aria-label="词向量近邻关系，点击节点可查询相似词">
          {lines}
          {points.map(({ x, y, radius: r, color, word, root, rank }, i) => (
            <g
              key={i}
              data-word={word}
              role="button"
              aria-label={word}
              tabIndex={root ? 0 : -1}
              onClick={() => select(word)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') select(word)
              }}
            >
              <title>{word}</title>
              <circle cx={x} cy={y} r={Math.max(9, r + 5)} fill="transparent" />
              {word === selected && (
                <>
                  <circle cx={x} cy={y} r={r + 8} fill={color} opacity=".12" />
                  <circle cx={x} cy={y} r={r + 4} fill="none" stroke={color} opacity=".45" />
                </>
              )}
              <circle
                cx={x}
                cy={y}
                r={r}
                fill={color}
                opacity={rank < 4 ? 1 : 0.45 + 0.47 * (1 - rank / 23)}
                stroke="white"
                strokeWidth="1.2"
              />
            </g>
          ))}
          {labels(points, w, h, selected)}
        </svg>
        <button className="icon expand" onClick={() => expand(!full)} title="切换大图">
          {full ? <Minimize size={17} /> : <Maximize size={17} />}
        </button>
        <span className="caption">{full ? '当前词 · ' + selected : '点击节点查看近邻'}</span>
        <div className="toolbox">
          <button className="icon" title="缩小" onClick={() => scale(Math.max(0.7, zoom - 0.15))}>
            <Minus size={17} />
          </button>
          <button className="icon" title="恢复视图" onClick={() => scale(1)}>
            <RotateCcw size={16} />
          </button>
          <button className="icon" title="放大" onClick={() => scale(Math.min(1.45, zoom + 0.15))}>
            <Plus size={17} />
          </button>
        </div>
      </div>
    </>
  )
}
