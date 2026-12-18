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
    path: '/',
    title: '开场 · 一条主线，六个站点',
    cue: '今天只讲一件事：词怎样从符号变成向量。主线是 分词 → 窗口 → LSA → CBOW / Skip-Gram → 训练加速 → BERT。',
  },
  {
    path: '/labs/preprocess',
    title: '第 1 站 · 先让文本变成词',
    cue: '输入一句自己的话：先分句，再分词，最后按需过滤。被去掉的停用词和标点留在灰色标签里，过程不丢。',
  },
  {
    path: '/labs/window',
    title: '第 2 站 · 滑动窗口',
    cue: '点句子里的任意词当中心词，拖动 w；琥珀色是中心，青色是上下文。再看下面：同一窗口下 Skip-Gram 样本约是 CBOW 的 2w 倍。',
  },
  {
    path: '/labs/lsa',
    title: '第 3 站 · LSA 潜在语义',
    cue: '词-文档矩阵做 SVD。把 k 从 2 拖到 12：解释方差上升、重构误差下降；查询“行者”，看最近邻随 k 变化。',
  },
  {
    path: '/labs/cbow',
    title: '第 4 站 · CBOW 与 Skip-Gram',
    cue: '点句子中间的不同词：左边 CBOW 用上下文猜中心词，右边 Skip-Gram 用中心词猜邻居。往下还能现场训练一个小模型。',
  },
  {
    path: '/labs/accel',
    title: '第 5 站 · 为什么大词表也训得动',
    cue: '拖 V 和 K 看计算量差距；点 Huffman 树里的低频词“红孩儿”，路径比“行者”长得多。最后看负采样怎样用真实权重算损失。',
  },
  {
    path: '/labs/bert',
    title: '第 6 站 · BERT 动态词向量',
    cue: '先看“苹果”：静态向量相似度永远是 1，BERT 跨义项只有 0.7668，同义对照句却有 0.9256。再切到实时输入，现场算两句。',
  },
  {
    path: '/explore',
    title: '综合探索 · 词向量地图',
    cue: '在二维地图上找词：点“行者”或搜索任意词，对比 CBOW、Skip-Gram、LSA 给出的近邻和相似度。',
  },
  {
    path: '/quiz',
    title: '收尾 · 随堂自测',
    cue: '三道概念题加两道随机计算题，答错立即有解析。进度和最好成绩只存在浏览器里，不需要登录。',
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

  // 演示模式中如果用户点了顶部导航，自动同步到对应站点；不在演示路线里的页面则退出演示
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
