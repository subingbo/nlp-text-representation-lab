import { Link, Navigate, useParams } from 'react-router-dom'
import { ArrowLeft, ArrowRight, Check, Circle, CircleCheck } from 'lucide-react'
import { CHAPTERS, getChapter } from '../lib/chapters'
import { useChapterProgress, useDocumentTitle } from '../hooks'
import { PreprocessLab } from './labs/PreprocessLab'
import { WindowLab } from './labs/WindowLab'
import { LsaLab } from './labs/LsaLab'
import { CbowLab } from './labs/CbowLab'
import { AccelLab } from './labs/AccelLab'
import { BertLab } from './labs/BertLab'

const LABS: Record<string, () => JSX.Element> = {
  preprocess: PreprocessLab,
  window: WindowLab,
  lsa: LsaLab,
  cbow: CbowLab,
  accel: AccelLab,
  bert: BertLab,
}

export default function LabsPage() {
  const { chapter } = useParams<{ chapter: string }>()
  const meta = getChapter(chapter)
  useDocumentTitle(meta ? `第 ${meta.no} 站 · ${meta.short}` : '互动课堂')
  const { done, toggle } = useChapterProgress()

  if (!meta) return <Navigate to="/labs/preprocess" replace />
  const Comp = LABS[meta.id]
  const idx = CHAPTERS.findIndex((c) => c.id === meta.id)
  const prev = CHAPTERS[idx - 1]
  const next = CHAPTERS[idx + 1]
  const isDone = done.includes(meta.id)

  return (
    <div className="lab-page">
      <div className="lab-heading">
        <div className="lab-heading-text">
          <div className="eyebrow">
            互动课堂 · 第 {meta.no} 站 / 共 {String(CHAPTERS.length).padStart(2, '0')} 站
          </div>
          <h1>{meta.title}</h1>
          <p>{meta.question}</p>
        </div>
        <button
          type="button"
          className={`btn ${isDone ? 'btn-done' : 'btn-ghost'} btn-sm complete-btn`}
          onClick={() => toggle(meta.id)}
          aria-pressed={isDone}
        >
          {isDone ? <CircleCheck size={15} /> : <Circle size={15} />}
          {isDone ? '已探索 · 点击取消' : '标记本页已探索'}
        </button>
      </div>

      <nav className="chapter-rail" aria-label="互动课堂章节">
        {CHAPTERS.map((c) => {
          const active = c.id === meta.id
          const finished = done.includes(c.id)
          return (
            <Link key={c.id} to={`/labs/${c.id}`} className={`rail-item ${active ? 'active' : ''} ${finished ? 'finished' : ''}`}>
              <span className="rail-no">{finished && !active ? <Check size={13} /> : c.no}</span>
              <span className="rail-label">{c.short}</span>
            </Link>
          )
        })}
      </nav>

      <Comp key={meta.id} />

      <div className="lab-pager">
        {prev ? (
          <Link to={`/labs/${prev.id}`} className="pager-link pager-prev">
            <ArrowLeft size={16} />
            <span>
              <em>上一站 · {prev.no}</em>
              {prev.title}
            </span>
          </Link>
        ) : (
          <span />
        )}
        {next ? (
          <Link to={`/labs/${next.id}`} className="pager-link pager-next">
            <span>
              <em>下一站 · {next.no}</em>
              {next.title}
            </span>
            <ArrowRight size={16} />
          </Link>
        ) : (
          <Link to="/explore" className="pager-link pager-next">
            <span>
              <em>下一步</em>
              去向量探索自由对比
            </span>
            <ArrowRight size={16} />
          </Link>
        )}
      </div>
    </div>
  )
}
