import { useEffect } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { ChevronLeft, ChevronRight, Play, X } from 'lucide-react'
import { useDemo } from '../context/DemoContext'

function Header() {
  const { active, startDemo } = useDemo()
  const location = useLocation()

  return (
    <header className="site-header">
      <div className="site-header-inner">
        <Link to="/" className="brand" aria-label="文本表示实验台 首页">
          <span className="brand-badge" aria-hidden="true">
            词
          </span>
          <span className="brand-text">
            <span className="brand-name">文本表示实验台</span>
            <span className="brand-sub">NLP 课程实验</span>
          </span>
        </Link>

        <nav className="site-nav" aria-label="主导航">
          <NavLink to="/" end className={({ isActive }) => (isActive ? 'active' : '')}>
            学习地图
          </NavLink>
          <NavLink to="/labs/preprocess" className={({ isActive }) => (isActive || location.pathname.startsWith('/labs') ? 'active' : '')}>
            互动课堂
          </NavLink>
          <NavLink to="/explore" className={({ isActive }) => (isActive ? 'active' : '')}>
            向量探索
          </NavLink>
          <NavLink to="/quiz" className={({ isActive }) => (isActive ? 'active' : '')}>
            随堂自测
          </NavLink>
        </nav>

        <button type="button" className={`btn btn-demo ${active ? 'is-active' : ''}`} onClick={startDemo}>
          <Play size={15} fill="currentColor" /> 演示模式
        </button>
      </div>
    </header>
  )
}

function Footer() {
  return (
    <footer className="site-footer">
      <div className="site-footer-inner">
        <div>
          <strong>文本表示实验台 · 自然语言处理课程实验</strong>
          <span>无需登录，学习进度只保存在本浏览器</span>
        </div>
        <div className="footer-meta">
          语料：《西游记》公版文本 · CBOW / Skip-Gram 本地真实训练 · BERT 本地推理 · 无外部 CDN
        </div>
      </div>
    </footer>
  )
}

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

export function Layout() {
  const location = useLocation()
  const { active } = useDemo()

  useEffect(() => {
    if (!active) window.scrollTo(0, 0)
  }, [location.pathname, active])

  return (
    <div className="site">
      <Header />
      <main className="page">
        <Outlet />
      </main>
      <Footer />
      <DemoDock />
    </div>
  )
}
