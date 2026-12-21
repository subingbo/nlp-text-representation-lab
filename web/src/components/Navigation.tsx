import { Link, useNavigate } from 'react-router-dom'
import {
  PanelLeft,
  ChevronRight,
  SlidersHorizontal,
  X,
  Presentation,
  Gamepad2,
  ScanSearch,
  FlaskConical,
} from 'lucide-react'
import { useDemo } from '../context/DemoContext'
import { useTraining, statusNames } from '../context/Training'

const sections = {
  语义应用: [
    ['/game', '词海寻踪', Gamepad2],
    ['/mirror', '文镜查重', ScanSearch],
  ],
  拓展: [['/lab', '实验与训练', FlaskConical]],
} as const

// 旧实验和资源页仍可访问，但不在一级导航里逐项展开。
export const legacyTitles: Record<string, string> = {
  '/labs/preprocess': '文本预处理',
  '/labs/window': '滑动窗口',
  '/labs/lsa': 'LSA 语义分析',
  '/labs/cbow': 'Word2Vec',
  '/labs/accel': '训练加速',
  '/labs/bert': 'BERT 语义分析',
  '/explore': '向量探索',
  '/history': '训练记录',
  '/map': '学习地图',
  '/quiz': '随堂自测',
}

export const titles: Record<string, string> = {
  ...Object.fromEntries(Object.values(sections).flat().map(([path, name]) => [path, name])),
  ...legacyTitles,
}

function isActivePath(path: string, to: string) {
  if (path === to) return true
  return to === '/lab' && Object.prototype.hasOwnProperty.call(legacyTitles, path)
}

export function Navigation({ path, dismiss }: { path: string; dismiss: () => void }) {
  const { startDemo } = useDemo()
  return (
    <aside id="nav" aria-label="应用导航">
      <Link className="logo" to="/game" onClick={dismiss}>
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
              aria-current={isActivePath(path, to) ? 'page' : undefined}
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
      <span className="hide-sm">词间工作台</span>
      <span className="hide-sm">
        <ChevronRight size={14} />
      </span>
      <b>{titles[path] || '工作台'}</b>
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
      {(path.startsWith('/labs/') || path === '/game' || path === '/mirror') && (
        <button className="lite" onClick={() => toggle('settings')} aria-expanded={!collapsed}>
          <SlidersHorizontal size={17} />
          {path === '/game' || path === '/mirror' ? '说明' : '参数'}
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
