import { createContext, useContext, type ReactNode } from 'react'
import { RotateCcw, X } from 'lucide-react'

export const ToolContext = createContext({ path: '', visible: false, dismiss: () => {} })
export const useTool = () => useContext(ToolContext)

export function Workspace({
  children,
  settings,
  reset,
  panelTitle = '参数设置',
}: {
  children: ReactNode
  settings?: ReactNode
  reset?: () => void
  panelTitle?: string
}) {
  const { dismiss } = useTool()
  return (
    <div className={'desk' + (settings ? '' : ' plain')}>
      <section className="work">{children}</section>
      {settings && (
        <section className="settings" aria-label={panelTitle}>
          <div>
            <div className="row between">
              <h2>{panelTitle}</h2>
              <div className="row">
                {reset && (
                  <button className="icon" title="恢复默认参数" onClick={reset}>
                    <RotateCcw size={17} />
                  </button>
                )}
                <button className="icon mobile" onClick={dismiss} aria-label="关闭参数面板">
                  <X size={18} />
                </button>
              </div>
            </div>
            {settings}
            <button className="flat mobile apply" onClick={dismiss}>
              收起面板
            </button>
          </div>
        </section>
      )}
    </div>
  )
}

export function Range({
  title,
  value,
  min,
  max,
  step = 1,
  change,
}: {
  title: string
  value: number
  min: number
  max: number
  step?: number
  change: (n: number) => void
}) {
  return (
    <div>
      <div className="label">
        {title}
        <output>{value}</output>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={title}
        style={{ '--pct': ((value - min) * 100) / Math.max(1, max - min) + '%' } as React.CSSProperties}
        onChange={(event) => change(Number(event.target.value))}
      />
    </div>
  )
}

export function Choice<T extends string | number>({
  title,
  values,
  index,
  change,
}: {
  title: string
  values: readonly T[]
  index: number
  change: (index: number) => void
}) {
  return (
    <div>
      <div className="label">{title}</div>
      <div className="seg" role="group" aria-label={title}>
        {values.map((v, i) => (
          <button key={v} aria-pressed={index === i} onClick={() => change(i)}>
            {v}
          </button>
        ))}
      </div>
    </div>
  )
}
