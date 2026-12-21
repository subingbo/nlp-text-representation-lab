import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from 'react'
import * as echarts from 'echarts'
import { AlertCircle, ChevronDown, Download, LoaderCircle, RefreshCw, X } from 'lucide-react'

// ---------------------------------------------------------------------------
// ECharts wrapper
// ---------------------------------------------------------------------------
export interface EChartHandle {
  exportPng: (filename: string) => void
}

interface EChartProps {
  option: any
  height?: number | string
  onEvents?: { click?: (params: any) => void }
  className?: string
  style?: CSSProperties
}

export const EChart = forwardRef<EChartHandle, EChartProps>(function EChart(
  { option, height = 300, onEvents, className, style },
  ref,
) {
  const elRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<echarts.ECharts | null>(null)
  const clickRef = useRef<((params: any) => void) | undefined>(undefined)
  clickRef.current = onEvents?.click

  // 后台任务可以在工具隐藏时完成，等容器可见后再初始化图表。
  const pending = useRef(option)
  useEffect(() => {
    const element = elRef.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      if (!entry.contentRect.width || !entry.contentRect.height) return
      if (chartRef.current) {
        chartRef.current.resize()
        return
      }
      const chart = echarts.init(element, undefined, { renderer: 'canvas' })
      chartRef.current = chart
      chart.on('click', (params: any) => clickRef.current?.(params))
      chart.setOption(pending.current, { notMerge: true })
    })
    observer.observe(element)
    return () => {
      observer.disconnect()
      chartRef.current?.dispose()
      chartRef.current = null
    }
  }, [])

  useEffect(() => {
    pending.current = option
    chartRef.current?.setOption(option, { notMerge: true })
  }, [option])

  useImperativeHandle(
    ref,
    () => ({
      exportPng(filename: string) {
        const chart = chartRef.current
        if (!chart) return
        const url = chart.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: '#FFFFFF' })
        const a = document.createElement('a')
        a.href = url
        a.download = filename.endsWith('.png') ? filename : `${filename}.png`
        a.click()
      },
    }),
    [],
  )

  return <div ref={elRef} className={className} style={{ width: '100%', height, ...style }} />
})

// ---------------------------------------------------------------------------
// 通用展示组件
// ---------------------------------------------------------------------------
export function Panel({
  title,
  hint,
  action,
  children,
  className = '',
  id,
  collapsible = false,
  defaultOpen = true,
}: {
  /** 保留字段以兼容调用，不再渲染小标题式的 eyebrow，避免重复层级 */
  eyebrow?: string
  title?: ReactNode
  hint?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
  id?: string
  /** 允许折叠；默认展开，可设置 defaultOpen={false} 默认收起 */
  collapsible?: boolean
  defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(collapsible ? defaultOpen : true)
  return (
    <section id={id} className={`panel ${collapsible ? 'is-collapsible' : ''} ${collapsible && !open ? 'is-collapsed' : ''} ${className}`}>
      {(title || action) && (
        <header className="panel-head">
          <div className="panel-head-text">
            {title && <h3 className="panel-title">{title}</h3>}
            {hint && <p className="panel-hint">{hint}</p>}
          </div>
          <div className="panel-head-right">
            {action && (!collapsible || open) && <div className="panel-action">{action}</div>}
            {collapsible && (
              <button
                type="button"
                className="panel-toggle"
                aria-expanded={open}
                onClick={() => setOpen((v) => !v)}
              >
                {open ? '收起' : '展开'}
                <ChevronDown size={15} className={open ? 'chev-up' : ''} />
              </button>
            )}
          </div>
        </header>
      )}
      {open && <div className="panel-body">{children}</div>}
    </section>
  )
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
  size = 'md',
}: {
  options: { value: T; label: ReactNode; title?: string }[]
  value: T
  onChange: (v: T) => void
  ariaLabel?: string
  size?: 'sm' | 'md'
}) {
  return (
    <div className={`segmented ${size === 'sm' ? 'segmented-sm' : ''}`} role="tablist" aria-label={ariaLabel}>
      {options.map((opt) => (
        <button
          key={opt.value}
          type="button"
          role="tab"
          aria-selected={value === opt.value}
          title={opt.title}
          className={value === opt.value ? 'on' : ''}
          onClick={() => onChange(opt.value)}
        >
          {opt.label}
        </button>
      ))}
    </div>
  )
}

export function Tag({
  tone = 'neutral',
  children,
}: {
  tone?: 'teal' | 'amber' | 'rose' | 'slate' | 'neutral'
  children: ReactNode
}) {
  return <span className={`tag tag-${tone}`}>{children}</span>
}

export function Loading({ label = '正在计算…' }: { label?: string }) {
  return (
    <div className="loading-line" role="status">
      <LoaderCircle size={15} className="spin" />
      <span>{label}</span>
    </div>
  )
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="error-note" role="alert">
      <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="text-btn" onClick={onRetry}>
          <RefreshCw size={13} /> 重试
        </button>
      )}
    </div>
  )
}

export function Formula({ children, label }: { children: ReactNode; label?: string }) {
  return (
    <div className="formula">
      {label && <span className="formula-label">{label}</span>}
      <span className="formula-body">{children}</span>
    </div>
  )
}

export function SideNote({
  title,
  children,
  footer,
}: {
  /** 保留字段以兼容调用；侧栏统一显示“原理说明” */
  eyebrow?: string
  title: string
  children: ReactNode
  footer?: ReactNode
}) {
  return (
    <section className="side-note">
      <h3 className="side-note-heading">
        <span className="side-note-label">原理说明</span>
        <span className="side-note-title">{title}</span>
      </h3>
      <div className="side-note-content">
        <div className="side-note-body">{children}</div>
        {footer && <div className="side-note-footer">{footer}</div>}
      </div>
    </section>
  )
}

export function MiniBar({
  label,
  value,
  max = 1,
  display,
  tone = 'teal',
}: {
  label: ReactNode
  value: number
  max?: number
  display: ReactNode
  tone?: 'teal' | 'amber' | 'rose' | 'slate'
}) {
  const pct = Math.max(0, Math.min(100, (value / max) * 100))
  return (
    <div className="mini-bar">
      <span className="mini-bar-label">{label}</span>
      <span className="mini-bar-track">
        <span className={`mini-bar-fill fill-${tone}`} style={{ width: `${pct}%` }} />
      </span>
      <span className="mini-bar-num">{display}</span>
    </div>
  )
}

export function ExportButton({ onClick, label = '存为图片' }: { onClick: () => void; label?: string }) {
  return (
    <button type="button" className="btn btn-quiet btn-sm" onClick={onClick} title="把当前图表保存为 PNG 图片">
      <Download size={14} /> {label}
    </button>
  )
}

export function ClearButton({ onClick, label = '清空' }: { onClick: () => void; label?: string }) {
  return (
    <button type="button" className="text-btn" onClick={onClick} aria-label={label}>
      <X size={13} /> {label}
    </button>
  )
}
