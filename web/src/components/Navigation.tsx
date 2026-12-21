import { Link, useNavigate } from 'react-router-dom'
import {
  AlignLeft,
  Network,
  Layers3,
  PanelLeft,
  Scan,
  History,
  Search,
  Zap,
  ChartNoAxesColumn,
  ChevronRight,
  SlidersHorizontal,
  X,
  Presentation,
  Map,
  ListChecks,
} from 'lucide-react'
import { useDemo } from '../context/DemoContext'
import { useTraining, statusNames } from '../context/Training'

const sections = {
  实验工具: [
    ['/labs/preprocess', '文本预处理', AlignLeft],
    ['/labs/window', '滑动窗口', Scan],
    ['/labs/lsa', 'LSA 语义分析', ChartNoAxesColumn],
    ['/labs/cbow', 'Word2Vec', Network],
    ['/labs/accel', '训练加速', Zap],
    ['/labs/bert', 'BERT 语义分析', Layers3],
  ],
  分析与记录: [
    ['/explore', '向量探索', Search],
    ['/history', '训练记录', History],
  ],
  学习资源: [
    ['/map', '学习地图', Map],
    ['/quiz', '随堂自测', ListChecks],
  ],
} as const

export const titles: Record<string, string> = Object.fromEntries(
  Object.values(sections).flat().map(([path, name]) => [path, name]),
)

export function Navigation({ path, dismiss }: { path: string; dismiss: () => void }) {
  const { startDemo } = useDemo()
  return (
    <aside id="nav" aria-label="实验导航">
      <Link className="logo" to="/labs/cbow" onClick={dismiss}>
        <svg viewBox="0 0 36 36" width="35" height="35" aria-hidden="true">
          <g transform="rotate(-14,18,18)" fill="var(--hot)">
            <rect opacity=".65" x="2" y="11" width="8" height="17" rx="4" />
            <rect x="13" y="3" width="8" height="30" rx="4" />
            <rect opacity=".82" x="24" y="8" width="8" height="16" rx="4" />
          </g>
        </svg>
        <b>词间</b>
        <span>NLP LAB</span>
      </Link>
      {Object.entries(sections).map(([section, items]) => (
        <div key={section} className="nav-group">
          <div className="group">{section}</div>
          {items.map(([to, name, Icon]) => (
            <Link
              className="sidebtn"
              key={to}
              to={to}
              onClick={dismiss}
              aria-current={path === to ? 'page' : undefined}
            >
              <Icon size={19} />
              {name}
            </Link>
          ))}
        </div>
      ))}
      <div className="spacer" />
      <div className="guide">
        <button
          className="sidebtn"
          onClick={() => {
            dismiss()
            startDemo()
          }}
        >
          <Presentation size={19} />
          演示模式
        </button>
      </div>
    </aside>
  )
}

export function Toolbar({
  path,
  toggle,
  collapsed,
}: {
  path: string
  toggle: (key: 'nav' | 'settings') => void
  collapsed: boolean
}) {
  const { current, view, notice } = useTraining()
  const navigate = useNavigate()
  const { active, stopDemo } = useDemo()
  return (
    <header className="bar">
      {active ? (
        <button onClick={stopDemo}>
          <X size={16} />
          退出演示
        </button>
      ) : (
        <button className="icon" onClick={() => toggle('nav')} title="切换工具栏">
          <PanelLeft size={17} />
        </button>
      )}
      <span className="sep" />
      <span className="hide-sm">实验工作台</span>
      <span className="hide-sm">
        <ChevronRight size={14} />
      </span>
      <b>{titles[path]}</b>
      <div className="right">
        {current && (
          <button
            className="job"
            data-status={current.status}
            onClick={() => {
              view(current.id)
              navigate('/labs/cbow')
            }}
          >
            {current.status === 'running' ? (
              <>
                <span className="hide-sm">Word2Vec</span>训练{' '}
                {Math.floor((current.losses.length / current.config.epochs) * 100)}%
              </>
            ) : (
              statusNames[current.status]
            )}
          </button>
        )}
      </div>
      {path.startsWith('/labs/') && (
        <button className="lite" onClick={() => toggle('settings')} aria-expanded={!collapsed}>
          <SlidersHorizontal size={17} />
          参数
        </button>
      )}
      {notice && (
        <div role="status" id="toast">
          {notice}
        </div>
      )}
    </header>
  )
}
