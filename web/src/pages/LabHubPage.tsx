import { Link } from 'react-router-dom'
import {
  AlignLeft,
  ArrowRight,
  ChartNoAxesColumn,
  History,
  Layers3,
  ListChecks,
  Map,
  Network,
  Scan,
  Search,
  Zap,
} from 'lucide-react'
import { Workspace } from '../components/Workspace'
import { CHAPTERS } from '../lib/chapters'

const chapterIcons = {
  preprocess: AlignLeft,
  window: Scan,
  lsa: ChartNoAxesColumn,
  cbow: Network,
  accel: Zap,
  bert: Layers3,
} as const

const extras = [
  {
    to: '/explore',
    title: '向量探索',
    desc: 'CBOW / Skip-Gram / LSA 的二维语义地图、近邻查询与跨模型对比。',
    icon: Search,
  },
  {
    to: '/history',
    title: '训练记录',
    desc: '回看本页会话里启动过的后台训练任务、损失曲线和结果导出。',
    icon: History,
  },
  {
    to: '/map',
    title: '学习地图',
    desc: '输入一句话看分词与滑动窗口，按顺序了解六个实验的完整路线。',
    icon: Map,
  },
  {
    to: '/quiz',
    title: '随堂自测',
    desc: '6 道概念题加 2 道随机计算题，提交后立即显示解析。',
    icon: ListChecks,
  },
]

export default function LabHubPage() {
  return (
    <Workspace>
      <div className="row between">
        <div>
          <h1>实验与训练</h1>
          <div className="meta">
            原来的六个文本表示实验与后台训练
            <i />
            作为备查入口保留
            <i />
            按需进入
          </div>
        </div>
        <span className="game-pill">备查工作台</span>
      </div>

      <p className="labhub-intro">
        平时展示从左侧的“词海寻踪”或“文镜查重”进入；被追问词向量怎么训练、完整 Softmax 概率、后台训练进度或
        BERT 逐层曲线时，再从下面打开对应页面现场展示。
      </p>

      <section className="labhub-section">
        <div className="row between">
          <h2>六个实验</h2>
          <span className="control-hint">点击卡片进入对应工作台</span>
        </div>
        <div className="labhub-grid">
          {CHAPTERS.map((chapter) => {
            const Icon = chapterIcons[chapter.id as keyof typeof chapterIcons] ?? Layers3
            return (
              <Link className="labhub-card" key={chapter.id} to={`/labs/${chapter.id}`}>
                <span className="labhub-no">{chapter.no}</span>
                <span className="labhub-icon">
                  <Icon size={19} />
                </span>
                <div className="labhub-card-text">
                  <b>{chapter.title}</b>
                  <p>{chapter.description}</p>
                </div>
                <ArrowRight size={16} className="labhub-arrow" />
              </Link>
            )
          })}
        </div>
      </section>

      <section className="labhub-section">
        <div className="row between">
          <h2>分析与学习资源</h2>
          <span className="control-hint">探索、记录与自测</span>
        </div>
        <div className="labhub-grid labhub-grid-2">
          {extras.map((item) => {
            const Icon = item.icon
            return (
              <Link className="labhub-card" key={item.to} to={item.to}>
                <span className="labhub-icon">
                  <Icon size={19} />
                </span>
                <div className="labhub-card-text">
                  <b>{item.title}</b>
                  <p>{item.desc}</p>
                </div>
                <ArrowRight size={16} className="labhub-arrow" />
              </Link>
            )
          })}
        </div>
      </section>
    </Workspace>
  )
}
