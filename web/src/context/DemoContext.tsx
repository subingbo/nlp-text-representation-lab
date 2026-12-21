import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

export interface DemoStep {
  path: string
  anchor?: string
  title: string
  cue: string
}

export const DEMO_STEPS: DemoStep[] = [
  {
    path: '/game',
    title: '词海寻踪：用词向量当裁判',
    cue: '系统从《西游记》词表里藏了一个词，只告诉类别和字数。试着输入“行者”“八戒”“金箍棒”等常见词，Skip-Gram 会按余弦相似度把猜测排到第几名；页内还能切到古文完形和语境辨义。',
  },
  {
    path: '/mirror',
    title: '文镜查重：两段文本的相似度体检',
    cue: '点一个示例再点“开始体检”：TF-IDF 只看字面重合，词向量能发现同义替换，BERT 读整句语义。三张结果卡并排对比，同时提示词表覆盖率和已知局限。',
  },
  {
    path: '/lab',
    title: '实验与训练：需要时再深入',
    cue: '这里集中保留原来的六个实验、向量探索、训练记录与随堂自测。被追问完整 Softmax、实时后台训练或 BERT 逐层曲线时，从这里打开对应页面现场展示。',
  },
]

interface DemoContextValue {
  active: boolean
  index: number
  step: DemoStep
  total: number
  startDemo: () => void
  stopDemo: () => void
  next: () => void
  prev: () => void
  go: (index: number) => void
}

const DemoContext = createContext<DemoContextValue | null>(null)

export function DemoProvider({ children }: { children: ReactNode }) {
  const [active, setActive] = useState(false)
  const [index, setIndex] = useState(0)
  const navigate = useNavigate()
  const location = useLocation()

  const go = useCallback(
    (nextIndex: number) => {
      const clamped = Math.max(0, Math.min(DEMO_STEPS.length - 1, nextIndex))
      setIndex(clamped)
      navigate(DEMO_STEPS[clamped].path)
    },
    [navigate],
  )

  const startDemo = useCallback(() => {
    setActive(true)
    go(0)
  }, [go])

  const stopDemo = useCallback(() => setActive(false), [])

  const next = useCallback(() => {
    if (index >= DEMO_STEPS.length - 1) {
      setActive(false)
      return
    }
    go(index + 1)
  }, [go, index])

  const prev = useCallback(() => {
    if (index > 0) go(index - 1)
  }, [go, index])

  // 演示模式：滚动到本步位置
  useEffect(() => {
    if (!active) return
    const step = DEMO_STEPS[index]
    if (step.path !== location.pathname) return
    const timer = window.setTimeout(() => {
      if (step.anchor) {
        const el = document.getElementById(step.anchor)
        if (el) {
          el.scrollIntoView({ behavior: 'smooth', block: 'start' })
          return
        }
      }
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }, 180)
    return () => window.clearTimeout(timer)
  }, [active, index, location.pathname])

  // 演示模式中如果用户点了顶部导航，自动同步到对应实验；不在演示路线里的页面则退出演示
  useEffect(() => {
    if (!active) return
    if (DEMO_STEPS[index].path === location.pathname) return
    const matched = DEMO_STEPS.findIndex((s) => s.path === location.pathname)
    if (matched >= 0) setIndex(matched)
    else setActive(false)
  }, [active, index, location.pathname])

  // 演示模式：键盘快捷键
  useEffect(() => {
    if (!active) return
    const handler = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return
      if (e.key === 'ArrowRight') {
        e.preventDefault()
        next()
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        prev()
      } else if (e.key === 'Escape') {
        setActive(false)
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [active, next, prev])

  useEffect(() => {
    document.body.classList.toggle('demo-active', active)
    return () => document.body.classList.remove('demo-active')
  }, [active])

  const value = useMemo<DemoContextValue>(
    () => ({
      active,
      index,
      step: DEMO_STEPS[index],
      total: DEMO_STEPS.length,
      startDemo,
      stopDemo,
      next,
      prev,
      go,
    }),
    [active, index, go, next, prev, startDemo, stopDemo],
  )

  return <DemoContext.Provider value={value}>{children}</DemoContext.Provider>
}

export function useDemo(): DemoContextValue {
  const ctx = useContext(DemoContext)
  if (!ctx) throw new Error('useDemo must be used inside DemoProvider')
  return ctx
}
