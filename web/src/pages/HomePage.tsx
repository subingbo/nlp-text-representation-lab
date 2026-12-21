import { useChapterProgress } from '../hooks'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ArrowRight, ArrowUpRight, Check, ClipboardList } from 'lucide-react'
import { apiGet, apiPost, errorMessage, formatInt } from '../api'
import type { Meta, PreprocessResult, WindowResult } from '../types'
import { CHAPTERS } from '../lib/chapters'

import { ErrorNote, Loading } from '../components/ui'

const PROBE_EXAMPLES = [
  '行者抡起金箍棒，八戒在旁大声喝彩。',
  '公园里的花开了，特别香。',
  '今天的阳光非常刺眼，我睁不开眼。',
]

interface ProbeState {
  pre: PreprocessResult
  win: WindowResult
}

export default function HomePage() {
  const navigate = useNavigate()
  const { done } = useChapterProgress()
  const [meta, setMeta] = useState<Meta | null>(null)
  const [probeText, setProbeText] = useState(PROBE_EXAMPLES[0])
  const [probe, setProbe] = useState<ProbeState | null>(null)
  const [probeLoading, setProbeLoading] = useState(true)
  const [probeError, setProbeError] = useState<string | null>(null)
  const seqRef = useRef(0)

  useEffect(() => {
    apiGet<Meta>('/meta')
      .then(setMeta)
      .catch(() => setMeta(null))
  }, [])

  const runProbe = useCallback(async (text: string) => {
    const clean = text.trim()
    if (!clean) {
      setProbeError('先输入一句话，比如：行者抡起金箍棒。')
      return
    }
    const seq = ++seqRef.current
    setProbeLoading(true)
    setProbeError(null)
    try {
      const pre = await apiPost<PreprocessResult>('/preprocess', {
        text: clean,
        keep_stopwords: false,
        keep_punct: false,
      })
      if (!pre.tokens.length) {
        if (seq === seqRef.current) {
          setProbe(null)
          setProbeError('这句话过滤掉停用词和标点后没有剩下实词，换一句试试。')
        }
        return
      }
      const tokens = pre.tokens.slice(0, 40)
      const preferred = ['金箍棒', '苹果', '阳光', '花', '行者']
      const found = preferred.map((w) => tokens.indexOf(w)).find((i) => i >= 0)
      const center = found !== undefined ? found : Math.min(2, tokens.length - 1)
      const win = await apiPost<WindowResult>('/window', { tokens, window: 2, center })
      if (seq === seqRef.current) setProbe({ pre, win })
    } catch (err) {
      if (seq === seqRef.current) {
        setProbe(null)
        setProbeError(errorMessage(err))
      }
    } finally {
      if (seq === seqRef.current) setProbeLoading(false)
    }
  }, [])

  useEffect(() => {
    runProbe(PROBE_EXAMPLES[0])
  }, [runProbe])

  const nextChapter = CHAPTERS.find((c) => !done.includes(c.id))
  const progressCount = CHAPTERS.filter((c) => done.includes(c.id)).length

  const useSentenceForLab = () => {
    try {
      sessionStorage.setItem('cijian_work_sentence', probeText.trim())
    } catch {
      /* ignore */
    }
    navigate('/labs/preprocess')
  }

  return (
    <div className="home">
      {/* ------------------------------------------------ Hero */}
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">自然语言处理课程实验 · 文本表示</div>
          <h1 className="hero-title">输入一句话，看懂文本表示</h1>
          <p className="hero-lead">
            按顺序查看一句话怎样变成词、怎样切出上下文窗口，以及 LSA、CBOW / Skip-Gram 和 BERT
            分别会得到什么结果。所有计算由本地后端实时完成。
          </p>
          <div className="hero-actions">
            <Link to="/labs/preprocess" className="btn btn-primary btn-lg">
              从第 1 步开始 <ArrowRight size={16} />
            </Link>
            <a href="#labs-list" className="btn btn-ghost btn-lg">
              查看 6 个实验
            </a>
          </div>
          <div className="hero-facts" aria-label="语料与模型信息">
            {meta ? (
              <>
                <span>
                  <b>{formatInt(meta.corpus.sentences)}</b> 句
                </span>
                <span>
                  <b>{formatInt(meta.corpus.tokens)}</b> 词元
                </span>
                <span>
                  <b>{formatInt(meta.corpus.vocab_ge_10)}</b> 词表
                </span>
                <span>CBOW + Skip-Gram 真实训练</span>
                <span>BERT 本地推理</span>
              </>
            ) : (
              <span>《西游记》语料 · 真实词向量模型 · 本地 BERT</span>
            )}
          </div>
        </div>

        {/* 签名交互：一句话探针 */}
        <div className="probe-card">
          <div className="probe-head">
            <div>
              <div className="eyebrow">快速试一句</div>
              <h2>先看分词与窗口结果</h2>
            </div>
            <span className="live-pill">
              <span className="live-dot" /> 后端实时计算
            </span>
          </div>

          <form
            className="probe-form"
            onSubmit={(e) => {
              e.preventDefault()
              runProbe(probeText)
            }}
          >
            <input
              aria-label="输入一句话"
              value={probeText}
              onChange={(e) => setProbeText(e.target.value)}
              placeholder="输入一句中文，例如：行者抡起金箍棒。"
              maxLength={200}
            />
            <button type="submit" className="btn btn-primary" disabled={probeLoading}>
              分析 <ArrowRight size={15} />
            </button>
          </form>
          <div className="probe-examples">
            <span>试试：</span>
            {PROBE_EXAMPLES.map((ex) => (
              <button
                key={ex}
                type="button"
                onClick={() => {
                  setProbeText(ex)
                  runProbe(ex)
                }}
              >
                {ex.length > 12 ? ex.slice(0, 11) + '…' : ex}
              </button>
            ))}
          </div>

          <div className="probe-result" aria-live="polite">
            {probeError && <ErrorNote message={probeError} />}
            {!probeError && probe && (
              <>
                <div className="probe-sentence">
                  {probe.win.items.map((item) => (
                    <span key={item.index} className={`tok tok-${item.role}`}>
                      {item.token}
                      <em>
                        {item.role === 'center'
                          ? '中心'
                          : item.role === 'context'
                            ? `${item.distance > 0 ? '+' : ''}${item.distance}`
                            : `${item.distance > 0 ? '+' : ''}${item.distance}`}
                      </em>
                    </span>
                  ))}
                </div>
                <div className="probe-legend">
                  <span>
                    <i className="dot dot-amber" /> 中心词
                  </span>
                  <span>
                    <i className="dot dot-teal" /> 上下文（w=2）
                  </span>
                  <span>
                    <i className="dot dot-slate" /> 窗口外
                  </span>
                </div>
                <p className="probe-summary">
                  分句与分词后保留 <b>{probe.pre.stats.kept_tokens}</b> 个词
                  {probe.pre.stats.removed_tokens > 0 && (
                    <>
                      ，过滤 <b>{probe.pre.stats.removed_tokens}</b> 个停用词/标点
                    </>
                  )}
                  。以「<b>{probe.win.center_word}</b>」为中心时，窗口框入 <b>{probe.win.context_count}</b>{' '}
                  个上下文词。
                </p>
              </>
            )}
            {probeLoading && <Loading label="正在分词并切窗口…" />}
          </div>

          <div className="probe-foot">
            <span>这里先展示分词和 w=2 的窗口结果，完整过程在第 1 步。</span>
            <button type="button" className="text-link" onClick={useSentenceForLab} disabled={!probe}>
              用这句话做实验 <ArrowUpRight size={14} />
            </button>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------ Roadmap */}
      <section className="home-section" id="labs-list">
        <div className="section-heading">
          <div>
            <div className="eyebrow">实验列表</div>
            <h2>按顺序完成 6 个实验</h2>
            <p className="section-sub">
              建议从 01 做到 06。每个实验页顶部都有“怎么操作”提示；也可以用顶栏的“演示模式”自动切页查看讲解。
            </p>
          </div>
          <div className="section-heading-side">
            <span>
              已完成 <b>{progressCount}</b> / {CHAPTERS.length}
            </span>
            {nextChapter ? (
              <Link to={`/labs/${nextChapter.id}`} className="text-link">
                {progressCount > 0 ? `继续第 ${nextChapter.no} 个实验` : '从第 01 个实验开始'}{' '}
                <ArrowRight size={14} />
              </Link>
            ) : (
              <span className="all-done">
                <Check size={14} /> 6 个实验都已完成，可以做随堂自测了
              </span>
            )}
          </div>
        </div>

        <div className="roadmap-sheet">
          <div className="stations">
            {CHAPTERS.map((c) => {
              const isDone = done.includes(c.id)
              return (
                <Link key={c.id} to={`/labs/${c.id}`} className={`station ${isDone ? 'is-done' : ''}`}>
                  <div className="station-top">
                    <span className="station-no">{c.no}</span>
                    {isDone && (
                      <span className="station-state done">
                        <Check size={12} /> 已完成
                      </span>
                    )}
                  </div>
                  <h3>{c.short}</h3>
                  <p>{c.description}</p>
                  <span className="station-arrow">
                    进入实验 <ArrowRight size={14} />
                  </span>
                </Link>
              )
            })}
          </div>
        </div>

        <div className="home-notes">
          <span>
            <ClipboardList size={15} /> 词频、模型、损失、相似度等结果均由后端真实计算。
          </span>
          <Link to="/quiz" className="text-link">
            直接去随堂自测 <ArrowRight size={14} />
          </Link>
        </div>
      </section>
    </div>
  )
}
