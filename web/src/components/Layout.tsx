import { ProgressContext, useProgressState } from '../hooks'
import { useEffect, useState } from 'react'
import { useLocation, Navigate } from 'react-router-dom'
import { ChevronLeft, ChevronRight, X } from 'lucide-react'
import { Navigation, Toolbar, titles } from './Navigation'
import { ToolContext } from './Workspace'
import { useDemo } from '../context/DemoContext'
import { TrainingProvider } from '../context/Training'
import HomePage from '../pages/HomePage'
import QuizPage from '../pages/QuizPage'
import ExplorePage from '../pages/ExplorePage'
import LabsPage from '../pages/LabsPage'
import GamePage from '../pages/GamePage'
import MirrorPage from '../pages/MirrorPage'
import LabHubPage from '../pages/LabHubPage'
import { HistoryPage, Word2Vec } from '../pages/Word2Vec'

function DemoDock() {
  const { active, index, step, total, next, prev, go, stopDemo } = useDemo()
  if (!active) return null
  return (
    <div className="demo-dock" role="region" aria-label="演示模式控制条">
      <div className="demo-dock-top">
        <div className="demo-dock-count">
          <span className="demo-dot" /> 演示模式
          <span className="demo-step-num">
            {String(index + 1).padStart(2, '0')} / {String(total).padStart(2, '0')}
          </span>
        </div>
        <div className="demo-dock-dots" aria-label="演示步骤">
          {Array.from({ length: total }).map((_, i) => (
            <button
              key={i}
              type="button"
              className={i === index ? 'on' : ''}
              aria-label={`跳到第 ${i + 1} 步`}
              onClick={() => go(i)}
            />
          ))}
        </div>
        <button type="button" className="demo-close" onClick={stopDemo} aria-label="退出演示模式">
          <X size={16} />
        </button>
      </div>
      <div className="demo-dock-main">
        <div className="demo-copy">
          <strong>{step.title}</strong>
          <p>{step.cue}</p>
        </div>
        <div className="demo-nav">
          <button type="button" className="demo-btn" onClick={prev} disabled={index === 0} aria-label="上一步">
            <ChevronLeft size={17} />
          </button>
          <button type="button" className="demo-btn demo-btn-next" onClick={next}>
            {index === total - 1 ? '结束演示' : '下一步'} <ChevronRight size={17} />
          </button>
        </div>
      </div>
      <div className="demo-hint">← / → 切换步骤 · Esc 退出 · 页面里的滑块和输入框仍可自由操作</div>
    </div>
  )
}

function Page({ path }: { path: string }) {
  if (path === '/game') return <GamePage />
  if (path === '/mirror') return <MirrorPage />
  if (path === '/lab') return <LabHubPage />
  if (path === '/labs/cbow') return <Word2Vec />
  if (path === '/history') return <HistoryPage />
  if (path.startsWith('/labs/')) return <LabsPage chapter={path.slice(6)} />
  return (
    <div className="legacy resource-page">
      {path === '/map' ? <HomePage /> : path === '/quiz' ? <QuizPage /> : <ExplorePage />}
    </div>
  )
}

// 仅在首次访问时挂载工具，保持独立的草稿、查询结果。
function ToolSlot({ path, visible, dismiss }: { path: string; visible: boolean; dismiss: () => void }) {
  const [mounted, mount] = useState(visible)
  useEffect(() => {
    if (visible) mount(true)
  }, [visible])
  if (!mounted && !visible) return null
  return (
    <ToolContext.Provider value={{ path, visible, dismiss }}>
      <div hidden={!visible}>
        <Page path={path} />
      </div>
    </ToolContext.Provider>
  )
}

export function Layout() {
  const location = useLocation()
  const progress = useProgressState()
  const path = location.pathname.replace(/\/$/, '') || '/'
  const { active } = useDemo()
  const [compact, setCompact] = useState(false)
  const [collapsed, setCollapsed] = useState(false)
  const [drawer, open] = useState('')
  const dismiss = () => open('')
  function toggle(key: 'nav' | 'settings') {
    if (matchMedia(key === 'nav' ? '(max-width:1000px)' : '(max-width:820px)').matches)
      open(drawer === key ? '' : key)
    else if (key === 'nav') setCompact(!compact)
    else setCollapsed(!collapsed)
  }
  useEffect(() => {
    const close = () => open('')
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close()
    }
    const narrow = matchMedia('(max-width:820px)')
    const small = matchMedia('(max-width:1000px)')
    narrow.addEventListener('change', close)
    small.addEventListener('change', close)
    window.addEventListener('keydown', key)
    return () => {
      narrow.removeEventListener('change', close)
      small.removeEventListener('change', close)
      window.removeEventListener('keydown', key)
    }
  }, [])
  useEffect(() => {
    open('')
    document.title = (titles[path] || '实验工作台') + ' · 词间 NLP Lab'
    window.scrollTo({ top: 0, behavior: 'instant' })
  }, [location.key, path])
  if (!Object.prototype.hasOwnProperty.call(titles, path))
    return <Navigate replace to={path === '/labs' ? '/labs/preprocess' : '/game'} />
  const classes = [
    compact ? 'compact' : '',
    collapsed ? 'collapse' : '',
    drawer ? drawer + 'open' : '',
    active ? 'demo-active' : '',
  ].join(' ')
  return (
    <ProgressContext.Provider value={progress}>
      <TrainingProvider>
        <div className={classes}>
          <div id="app">
            <Navigation path={path} dismiss={dismiss} />
            <main>
              <Toolbar
                path={path}
                toggle={toggle}
                collapsed={matchMedia('(max-width:820px)').matches ? drawer !== 'settings' : collapsed}
              />
              {Object.keys(titles).map((key) => (
                <ToolSlot key={key} path={key} visible={key === path} dismiss={dismiss} />
              ))}
            </main>
          </div>
          {drawer && <div id="scrim" onClick={dismiss} />}
          <DemoDock />
        </div>
      </TrainingProvider>
    </ProgressContext.Provider>
  )
}
