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
    title: '开始：6 个实验的顺序',
    cue: '文本表示按“分词 → 窗口 → LSA → CBOW/Skip-Gram → 训练加速 → BERT”展开。可以先在首页输入一句话试一下，再按顺序进入实验。',
  },
  {
    path: '/labs/preprocess',
    title: '实验 1：语料与分词',
    cue: '输入一句话：先分句，再用 jieba 分词，然后按开关过滤停用词和标点。被过滤的词保留在下方列表里。',
  },
  {
    path: '/labs/window',
    title: '实验 2：滑动窗口',
    cue: '点句子里的词设为中心词，拖动 w；黄色是中心词，绿色是窗口内上下文。下方对比同一窗口下 CBOW 和 Skip-Gram 的样本。',
  },
  {
    path: '/labs/lsa',
    title: '实验 3：LSA 潜在语义分析',
    cue: '词-文档矩阵做 SVD。把 k 从 2 拖到 12，观察解释方差和重构误差；再查询“行者”，查看近邻随 k 的变化。',
  },
  {
    path: '/labs/cbow',
    title: '实验 4：CBOW 与 Skip-Gram',
    cue: '点例句里的词切换中心词，右上角切换 CBOW / Skip-Gram 查看不同预测；还可以查询词向量近邻，并在页面底部训练一个小模型。',
  },
  {
    path: '/labs/accel',
    title: '实验 5：负采样与层次 Softmax',
    cue: '拖动 V 和 K 看三种方法的计算量；点 Huffman 树上的低频词“红孩儿”，路径比“行者”长。下方可以用真实权重计算一次负采样损失。',
  },
  {
    path: '/labs/bert',
    title: '实验 6：BERT 动态词向量',
    cue: '先看预设的“苹果”：静态向量相似度恒为 1，BERT 跨义项是 0.7668，同义对照句是 0.9256；再切到实时输入计算自己的句子。',
  },
  {
    path: '/explore',
    title: '综合探索：词向量地图与模型对比',
    cue: '在地图上点“行者”或搜索任意词，对比 CBOW、Skip-Gram、LSA 给出的近邻；也可以输入一对词直接比较相似度。',
  },
  {
    path: '/quiz',
    title: '随堂自测：8 道题',
    cue: '6 道概念题加 2 道随机计算题，提交后立即显示解析。进度和最好成绩只保存在浏览器本地。',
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
