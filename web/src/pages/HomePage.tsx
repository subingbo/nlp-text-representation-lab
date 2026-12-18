import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  CircleDot,
  ClipboardList,
  FlaskConical,
  Play,
  Sparkles,
  Workflow,
} from 'lucide-react'
import { apiGet, apiPost, errorMessage, formatInt } from '../api'
import type { Meta, PreprocessResult, WindowResult } from '../types'
import { CHAPTERS } from '../lib/chapters'
import { useChapterProgress, useDocumentTitle } from '../hooks'
import { useDemo } from '../context/DemoContext'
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
  useDocumentTitle('学习地图')
  const navigate = useNavigate()
  const { startDemo } = useDemo()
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

  const bringToWindowLab = () => {
    try {
      sessionStorage.setItem('cijian_work_sentence', probeText.trim())
    } catch {
      /* ignore */
    }
    navigate('/labs/window')
  }

  return (
    <div className="home">
      {/* ------------------------------------------------ Hero */}
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">自然语言处理 · 文本表示</div>
          <h1 className="hero-title">
            意义，藏在词与词的
            <span className="hero-mark">相邻</span>之间。
          </h1>
          <p className="hero-lead">
            从一句话出发，亲手把文本变成向量：看窗口怎样滑动、矩阵怎样分解、CBOW 与 Skip-Gram
            怎样从上下文里学出词义，最后看 BERT 如何让同一个词在不同句子里“换一副面孔”。
          </p>
          <div className="hero-actions">
            <Link to="/labs/preprocess" className="btn btn-primary btn-lg">
              进入互动课堂 <ArrowRight size={17} />
            </Link>
            <a href="#roadmap" className="btn btn-ghost btn-lg">
              查看学习路线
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
              <div className="eyebrow">一句话探针</div>
              <h2>输入一句话，先看第一步</h2>
            </div>
            <span className="live-pill">
              <span className="live-dot" /> 实时后端计算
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
                      <em>{item.role === 'center' ? '中心' : item.role === 'context' ? `${item.distance > 0 ? '+' : ''}${item.distance}` : `${item.distance > 0 ? '+' : ''}${item.distance}`}</em>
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
                  。以「<b>{probe.win.center_word}</b>」为中心时，窗口框入{' '}
                  <b>{probe.win.context_count}</b> 个上下文词。
                </p>
              </>
            )}
            {probeLoading && <Loading label="正在分词并切窗口…" />}
          </div>

          <div className="probe-foot">
            <span>窗口 w=2 只是开始，后面还可以调大、换模型、自己训练。</span>
            <button type="button" className="text-link" onClick={bringToWindowLab} disabled={!probe}>
              带进窗口实验 <ArrowUpRight size={14} />
            </button>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------ Roadmap */}
      <section className="home-section" id="roadmap">
        <div className="section-heading">
          <div>
            <div className="eyebrow">学习路线</div>
            <h2>一条主线，六个站点</h2>
          </div>
          <div className="section-heading-side">
            <span>
              已探索 <b>{progressCount}</b> / {CHAPTERS.length} 站
            </span>
            {nextChapter ? (
              <Link to={`/labs/${nextChapter.id}`} className="text-link">
                {progressCount > 0 ? `继续第 ${nextChapter.no} 站` : '从第 01 站开始'} <ArrowRight size={14} />
              </Link>
            ) : (
              <span className="all-done">
                <Check size={14} /> 六站全部完成，去做随堂自测吧
              </span>
            )}
          </div>
        </div>

        <div className="stations">
          {CHAPTERS.map((c) => {
            const isDone = done.includes(c.id)
            return (
              <Link key={c.id} to={`/labs/${c.id}`} className={`station station-${c.accent} ${isDone ? 'is-done' : ''}`}>
                <div className="station-top">
                  <span className="station-no">{c.no}</span>
                  <span className={`station-state ${isDone ? 'done' : ''}`}>
                    {isDone ? (
                      <>
                        <Check size={12} /> 已探索
                      </>
                    ) : (
                      <>
                        <CircleDot size={11} /> {c.minutes}
                      </>
                    )}
                  </span>
                </div>
                <h3>{c.short}</h3>
                <p>{c.question}</p>
                <span className="station-arrow">
                  进入 <ArrowRight size={14} />
                </span>
              </Link>
            )
          })}
        </div>
      </section>

      {/* ------------------------------------------------ 用法 & 演示 */}
      <section className="home-section home-usage">
        <div className="usage-grid">
          <div className="usage-card">
            <BookOpen size={20} />
            <h3>自己学：先动手，再看结论</h3>
            <p>每一站先给可以拖、可以点的实验，右侧讲解卡只保留理解算法必需的内容和公式。</p>
          </div>
          <div className="usage-card">
            <FlaskConical size={20} />
            <h3>做实验：输入自己的语料</h3>
            <p>分词、LSA、滑动窗口、负采样都接受自定义输入；还能在浏览器里实时训练一个小型 CBOW / Skip-Gram。</p>
          </div>
          <div className="usage-card">
            <Workflow size={20} />
            <h3>去展示：一键进入讲解路线</h3>
            <p>演示模式串联 9 个讲解点，自动切页并在底部给出讲解提示，按 ← / → 就能走完整条主线。</p>
          </div>
        </div>

        <div className="demo-banner">
          <div className="demo-banner-icon">
            <Sparkles size={22} />
          </div>
          <div className="demo-banner-text">
            <h3>课堂展示？打开演示模式</h3>
            <p>从开场到随堂自测，9 步串起完整叙事；不需要登录，也不用记下一页在哪里。</p>
          </div>
          <button type="button" className="btn btn-dark btn-lg" onClick={startDemo}>
            <Play size={15} fill="currentColor" /> 开始演示
          </button>
        </div>

        <div className="home-notes">
          <span>
            <ClipboardList size={15} /> 所有结果来自真实计算：词频、损失、相似度、Huffman 路径都不是写死的展示数字。
          </span>
          <Link to="/quiz" className="text-link">
            直接去随堂自测 <ArrowRight size={14} />
          </Link>
        </div>
      </section>
    </div>
  )
}
