import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  Play,
  RotateCcw,
  Send,
  Shuffle,
  Sparkles,
  XCircle,
} from 'lucide-react'
import { apiGet, apiPost, errorMessage } from '../api'
import type { BertAnalysis, Neighbor } from '../types'
import { Workspace } from '../components/Workspace'
import { ErrorNote, Loading } from '../components/ui'

interface RoundInfo {
  session_id: string
  category: string
  category_hint: string
  word_length: number
  vocab_size: number
  guess_count: number
  solved: boolean
}

interface GuessRecord {
  word: string
  rank: number
  rank_total: number
  similarity: number
  temperature: string
  tone: string
  correct: boolean
}

interface GuessResponse extends GuessRecord {
  session_id: string
  in_vocab: boolean
  solved: boolean
  guess_count: number
  answer?: string | null
  neighbors?: Neighbor[]
  duplicate?: boolean
  message: string
}

interface ClozeQuestion {
  id: string
  tokens: (string | null)[]
  blank_index: number
  options: string[]
  source: string
  total_questions: number
}

interface ClozeResult {
  question_id: string
  choice: string
  correct: boolean
  answer: string
  tokens: string[]
  blank_index: number
  cbow: {
    context: string[]
    predictions: { word: string; prob: number; score: number }[]
    top1: string
    hit: boolean
    answer_in_top5: boolean
    answer_rank: number
    answer_prob: number
    window: number
    note: string
  }
}

const SENSE_EXAMPLES = [
  {
    label: '苹果',
    target: '苹果',
    a: '我今天在超市买了一个很甜的苹果。',
    b: '我刚买了一部新款苹果手机。',
  },
  {
    label: '阳光',
    target: '阳光',
    a: '他是个很阳光的男孩，谁见了都喜欢。',
    b: '今天的阳光非常刺眼，我睁不开眼。',
  },
  {
    label: '花',
    target: '花',
    a: '公园里的花开了，特别香。',
    b: '他昨天花了两千块买球鞋。',
  },
]

const QUICK_GUESSES = ['行者', '八戒', '师父', '金箍棒', '花果山', '如来']

const TAB_GUIDES: Record<'guess' | 'cloze' | 'sense', string[]> = {
  guess: [
    '看类别和字数，输入一个《西游记》里的词。',
    '每次猜测会给出它在 4,183 个词中的语义排名和温度。',
    '排名第 1 即猜中，也可以换一局重新藏词。',
  ],
  cloze: [
    '读一读被挖空的《西游记》选段，从 4 个选项里选一个。',
    '提交后同时揭晓正确答案和 CBOW 的 Top5 预测。',
    '上方会记录“你 vs CBOW”本页累计答对的题数。',
  ],
  sense: [
    '选择“苹果 / 阳光 / 花”，或输入自己的两句话和目标词。',
    '两句话必须都包含目标词，否则无法比较同一个词。',
    '静态词向量永远是 1.0000；BERT 会读出语境差别。',
  ],
}

function Highlight({ text, word }: { text: string; word: string }): ReactNode {
  if (!word || !text.includes(word)) return text
  const parts = text.split(word)
  return parts.map((part, i) => (
    <span key={i}>
      {part}
      {i < parts.length - 1 && <mark>{word}</mark>}
    </span>
  ))
}

function formatProb(p: number): string {
  const pct = p * 100
  return pct >= 10 ? pct.toFixed(1) + '%' : pct.toFixed(2) + '%'
}

export default function GamePage() {
  const [tab, setTab] = useState<'guess' | 'cloze' | 'sense'>('guess')

  // ---------------------------------------------------------------- 语义猜词
  const [round, setRound] = useState<RoundInfo | null>(null)
  const [roundLoading, setRoundLoading] = useState(false)
  const [roundError, setRoundError] = useState<string | null>(null)
  const [guesses, setGuesses] = useState<GuessRecord[]>([])
  const [guessInput, setGuessInput] = useState('')
  const [guessLoading, setGuessLoading] = useState(false)
  const [guessError, setGuessError] = useState<string | null>(null)
  const [guessNotice, setGuessNotice] = useState<string | null>(null)
  const [answer, setAnswer] = useState<string | null>(null)
  const [neighbors, setNeighbors] = useState<Neighbor[]>([])

  const startRound = useCallback(async () => {
    setRoundLoading(true)
    setRoundError(null)
    try {
      const next = await apiPost<RoundInfo>('/game/round', {})
      setRound(next)
      setGuesses([])
      setGuessInput('')
      setGuessError(null)
      setGuessNotice(null)
      setAnswer(null)
      setNeighbors([])
    } catch (err) {
      setRoundError(errorMessage(err))
    } finally {
      setRoundLoading(false)
    }
  }, [])

  useEffect(() => {
    startRound()
  }, [startRound])

  const submitGuess = async (e: React.FormEvent) => {
    e.preventDefault()
    const word = guessInput.trim()
    if (!round || !word || guessLoading || answer) return
    setGuessLoading(true)
    setGuessError(null)
    setGuessNotice(null)
    try {
      const res = await apiPost<GuessResponse>('/game/guess', { session_id: round.session_id, word })
      if (!res.in_vocab) {
        setGuessNotice(res.message)
        return
      }
      setGuesses((prev) => {
        const next = prev.filter((g) => g.word !== res.word)
        next.push({
          word: res.word,
          rank: res.rank,
          rank_total: res.rank_total,
          similarity: res.similarity,
          temperature: res.temperature,
          tone: res.tone,
          correct: res.correct,
        })
        return next.sort((a, b) => a.rank - b.rank)
      })
      setGuessInput('')
      if (res.duplicate) setGuessNotice(res.message)
      if (res.correct && res.solved) {
        setAnswer(res.answer || res.word)
        setNeighbors(res.neighbors || [])
      }
    } catch (err) {
      setGuessError(errorMessage(err))
    } finally {
      setGuessLoading(false)
    }
  }

  // ---------------------------------------------------------------- 古文完形
  const [cloze, setCloze] = useState<ClozeQuestion | null>(null)
  const [clozeLoading, setClozeLoading] = useState(false)
  const [clozeError, setClozeError] = useState<string | null>(null)
  const [choice, setChoice] = useState<string | null>(null)
  const [clozeResult, setClozeResult] = useState<ClozeResult | null>(null)
  const [answerLoading, setAnswerLoading] = useState(false)
  const [score, setScore] = useState({ you: 0, cbow: 0, total: 0 })

  const loadCloze = useCallback(
    async (excludeId?: string) => {
      setClozeLoading(true)
      setClozeError(null)
      setChoice(null)
      setClozeResult(null)
      try {
        const query = excludeId ? `?exclude=${encodeURIComponent(excludeId)}` : ''
        const next = await apiGet<ClozeQuestion>('/game/cloze' + query)
        setCloze(next)
      } catch (err) {
        setClozeError(errorMessage(err))
      } finally {
        setClozeLoading(false)
      }
    },
    [],
  )

  useEffect(() => {
    if (tab === 'cloze' && !cloze && !clozeLoading && !clozeError) loadCloze()
  }, [tab, cloze, clozeLoading, clozeError, loadCloze])

  const submitCloze = async () => {
    if (!cloze || !choice || answerLoading || clozeResult) return
    setAnswerLoading(true)
    setClozeError(null)
    try {
      const res = await apiPost<ClozeResult>('/game/cloze/answer', {
        question_id: cloze.id,
        choice,
      })
      setClozeResult(res)
      setScore((s) => ({
        you: s.you + (res.correct ? 1 : 0),
        cbow: s.cbow + (res.cbow.hit ? 1 : 0),
        total: s.total + 1,
      }))
    } catch (err) {
      setClozeError(errorMessage(err))
    } finally {
      setAnswerLoading(false)
    }
  }

  // ---------------------------------------------------------------- 语境辨义
  const [senseIdx, setSenseIdx] = useState(0)
  const [senseA, setSenseA] = useState(SENSE_EXAMPLES[0].a)
  const [senseB, setSenseB] = useState(SENSE_EXAMPLES[0].b)
  const [senseTarget, setSenseTarget] = useState(SENSE_EXAMPLES[0].target)
  const [senseResult, setSenseResult] = useState<BertAnalysis | null>(null)
  const [senseLoading, setSenseLoading] = useState(false)
  const [senseError, setSenseError] = useState<string | null>(null)
  const senseSeq = useRef(0)
  const senseStarted = useRef(false)

  const analyzeSense = useCallback(async (aRaw: string, bRaw: string, targetRaw: string) => {
    const a = aRaw.trim()
    const b = bRaw.trim()
    const target = targetRaw.trim()
    if (!a || !b || !target) {
      setSenseError('请填写句子 A、句子 B 和目标词')
      return
    }
    if (!a.includes(target)) {
      setSenseError(`目标词「${target}」没有出现在句子 A 中`)
      return
    }
    if (!b.includes(target)) {
      setSenseError(`目标词「${target}」没有出现在句子 B 中`)
      return
    }
    const seq = ++senseSeq.current
    setSenseLoading(true)
    setSenseError(null)
    try {
      const res = await apiPost<BertAnalysis>('/bert/analyze', {
        sentence_a: a,
        sentence_b: b,
        target,
      })
      if (seq === senseSeq.current) setSenseResult(res)
    } catch (err) {
      if (seq === senseSeq.current) {
        setSenseResult(null)
        setSenseError(errorMessage(err))
      }
    } finally {
      if (seq === senseSeq.current) setSenseLoading(false)
    }
  }, [])

  useEffect(() => {
    if (tab === 'sense' && !senseStarted.current) {
      senseStarted.current = true
      analyzeSense(SENSE_EXAMPLES[0].a, SENSE_EXAMPLES[0].b, SENSE_EXAMPLES[0].target)
    }
  }, [tab, analyzeSense])

  const chooseSenseExample = (idx: number) => {
    const ex = SENSE_EXAMPLES[idx]
    setSenseIdx(idx)
    setSenseA(ex.a)
    setSenseB(ex.b)
    setSenseTarget(ex.target)
    analyzeSense(ex.a, ex.b, ex.target)
  }

  const sidebar = (
    <>
      <div className="label">怎么玩</div>
      <ol className="game-steps">
        {TAB_GUIDES[tab].map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
      <details className="game-reveal">
        <summary>
          技术揭秘
          <ChevronDown size={15} />
        </summary>
        <div className="game-reveal-body">
          <p>每个词在《西游记》语料上被训练成一个 128 维向量。</p>
          <p>猜词用余弦相似度在 4,183 个词里排名：方向越接近，排名越靠前。</p>
          <p>静态词向量一个词只有一个向量；BERT 读整句话，同一个词在不同语境里的向量会变。</p>
        </div>
      </details>
      <Link to="/lab" className="flat game-lab-link">
        打开实验与训练
        <ArrowRight size={15} />
      </Link>
      <p className="note game-side-note">详细模型卡片、训练曲线和逐层分析都收在“实验与训练”里，需要时再深入。</p>
    </>
  )

  return (
    <Workspace panelTitle="玩法与揭秘" settings={sidebar}>
      <div className="row between">
        <div>
          <h1>词海寻踪</h1>
          <div className="meta">
            用《西游记》词向量当裁判
            <i />
            语义猜词 · 古文完形 · 语境辨义
            <i />
            本地推理
          </div>
        </div>
        <span className="game-pill">4,183 词 · 128 维</span>
      </div>

      <div className="tabs" role="tablist" aria-label="词海寻踪小游戏">
        <button role="tab" aria-selected={tab === 'guess'} aria-pressed={tab === 'guess'} onClick={() => setTab('guess')}>
          语义猜词
        </button>
        <button role="tab" aria-selected={tab === 'cloze'} aria-pressed={tab === 'cloze'} onClick={() => setTab('cloze')}>
          古文完形
        </button>
        <button role="tab" aria-selected={tab === 'sense'} aria-pressed={tab === 'sense'} onClick={() => setTab('sense')}>
          语境辨义
        </button>
      </div>

      {/* ------------------------------------------------------------ 语义猜词 */}
      {tab === 'guess' && (
        <div className="game-panel">
          {roundError && <ErrorNote message={roundError} onRetry={startRound} />}
          {!round && !roundError && <Loading label="正在准备新一局…" />}
          {round && (
            <>
              <section className="sheet game-stage">
                <div className="game-stage-head">
                  <div>
                    <span className="eyebrow">目标词</span>
                    <h2 className="game-prompt">
                      {round.category} · {round.word_length} 个字
                    </h2>
                    <p className="note">
                      {round.category_hint}。猜错也会按语义远近告诉你排名，越接近第 1 名越“烫”。
                    </p>
                  </div>
                  <button type="button" className="flat" onClick={startRound} disabled={roundLoading}>
                    <RotateCcw size={15} />
                    {roundLoading ? '换局中…' : '换一局'}
                  </button>
                </div>

                {answer ? (
                  <div className="game-win" role="status">
                    <div className="game-win-title">
                      <CheckCircle2 size={20} /> 猜中了！答案：<b>{answer}</b>
                    </div>
                    <p className="note">共猜 {guesses.length} 次。下面是 Skip-Gram 里离它最近的 5 个词：</p>
                    <div className="game-near-list">
                      {neighbors.map((n, i) => (
                        <div className="game-near" key={n.word}>
                          <span className="game-near-rank">{i + 1}</span>
                          <b>{n.word}</b>
                          <span className="game-near-track">
                            <i style={{ width: `${Math.max(0, Math.min(1, n.score)) * 100}%` }} />
                          </span>
                          <span className="mono">{n.score.toFixed(3)}</span>
                        </div>
                      ))}
                    </div>
                    <button type="button" className="btn btn-primary game-again" onClick={startRound} disabled={roundLoading}>
                      <RotateCcw size={15} /> 再来一局
                    </button>
                  </div>
                ) : (
                  <form className="game-guess-form" onSubmit={submitGuess}>
                    <input
                      className="text-input"
                      value={guessInput}
                      onChange={(e) => {
                        setGuessInput(e.target.value)
                        setGuessNotice(null)
                      }}
                      maxLength={20}
                      placeholder="输入你猜的词，例如：行者、八戒、金箍棒"
                      aria-label="猜一个词"
                      autoComplete="off"
                    />
                    <button
                      type="submit"
                      className="btn btn-primary game-send"
                      disabled={guessLoading || !guessInput.trim()}
                    >
                      <Send size={15} />
                      {guessLoading ? '排名中…' : '猜一下'}
                    </button>
                  </form>
                )}

                {guessNotice && <p className="inline-notice">{guessNotice}</p>}
                {guessError && <ErrorNote message={guessError} />}

                {!answer && (
                  <div className="game-quick-row">
                    <span className="control-hint">不知道从哪猜起？试试：</span>
                    {QUICK_GUESSES.map((word) => (
                      <button
                        key={word}
                        type="button"
                        className="example-chip"
                        onClick={() => {
                          setGuessInput(word)
                          setGuessNotice(null)
                        }}
                      >
                        {word}
                      </button>
                    ))}
                  </div>
                )}
              </section>

              {guesses.length > 0 && (
                <section className="game-history">
                  <div className="row between">
                    <h2>已猜过的词</h2>
                    <span className="control-hint">按排名从近到远 · 共 {guesses.length} 次</span>
                  </div>
                  <div className="game-guess-list">
                    {guesses.map((g) => (
                      <div className={`game-guess-row ${g.correct ? 'is-correct' : ''}`} key={g.word}>
                        <b>{g.word}</b>
                        <span className="game-temp" data-tone={g.tone}>
                          {g.temperature}
                        </span>
                        <span className="note">
                          第 {g.rank} / {g.rank_total.toLocaleString('en-US')} 名
                        </span>
                        <span className="mono note">{g.similarity.toFixed(4)}</span>
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------ 古文完形 */}
      {tab === 'cloze' && (
        <div className="game-panel">
          <div className="game-scoreboard" aria-label="答题计分">
            <div>
              <small>你答对</small>
              <strong className="metric">{score.you}</strong>
            </div>
            <div>
              <small>CBOW 答对</small>
              <strong className="metric">{score.cbow}</strong>
            </div>
            <div>
              <small>已做</small>
              <strong className="metric">{score.total}</strong>
            </div>
            <span className="note">每题按 Top1 是否命中计分</span>
          </div>

          {clozeError && <ErrorNote message={clozeError} onRetry={() => loadCloze(cloze?.id)} />}
          {!cloze && !clozeError && clozeLoading && <Loading label="正在抽取完形题…" />}
          {cloze && (
            <section className="sheet game-stage">
              <div className="game-stage-head">
                <div>
                  <span className="eyebrow">古文完形 · {cloze.source}</span>
                  <h2 className="game-prompt">这句话被挖掉了一个词，你会填什么？</h2>
                </div>
                <button
                  type="button"
                  className="flat"
                  onClick={() => loadCloze(cloze.id)}
                  disabled={clozeLoading || answerLoading}
                >
                  <Shuffle size={15} />
                  {clozeLoading ? '换题中…' : '换一题'}
                </button>
              </div>

              <div className="game-cloze-sentence" aria-label="完形填空题面">
                {cloze.tokens.map((token, i) =>
                  i === cloze.blank_index ? (
                    <span key={i} className={`game-blank ${clozeResult ? 'is-filled' : ''}`}>
                      {clozeResult ? clozeResult.answer : '____'}
                    </span>
                  ) : (
                    <span key={i}>{token}</span>
                  ),
                )}
              </div>

              <div className="game-options" role="group" aria-label="选项">
                {cloze.options.map((opt) => {
                  const isSelected = choice === opt
                  const isAnswer = clozeResult?.answer === opt
                  const isWrongPick = Boolean(clozeResult && isSelected && !clozeResult.correct)
                  let cls = 'game-option'
                  if (!clozeResult && isSelected) cls += ' is-selected'
                  if (clozeResult && isAnswer) cls += ' is-answer'
                  if (isWrongPick) cls += ' is-wrong'
                  return (
                    <button
                      key={opt}
                      type="button"
                      className={cls}
                      disabled={Boolean(clozeResult)}
                      aria-pressed={isSelected}
                      onClick={() => setChoice(opt)}
                    >
                      {opt}
                    </button>
                  )
                })}
              </div>

              {!clozeResult && (
                <div className="game-actions">
                  <button
                    type="button"
                    className="btn btn-primary btn-lg"
                    onClick={submitCloze}
                    disabled={!choice || answerLoading}
                  >
                    <Play size={15} fill="currentColor" />
                    {answerLoading ? 'CBOW 正在预测…' : '提交答案'}
                  </button>
                </div>
              )}

              {clozeResult && (
                <div className={`game-result ${clozeResult.correct ? 'is-right' : 'is-wrong'}`}>
                  <div className="game-result-head">
                    {clozeResult.correct ? <CheckCircle2 size={18} /> : <XCircle size={18} />}
                    <b>
                      {clozeResult.correct ? '你答对了！' : `正确答案是「${clozeResult.answer}」`}
                    </b>
                    <span className="note">你选了「{clozeResult.choice}」</span>
                  </div>

                  <div className="game-cbow-block">
                    <div className="row between">
                      <div>
                        <span className="eyebrow">CBOW 的预测</span>
                        <h3>
                          {clozeResult.cbow.hit
                            ? `CBOW 也答对了：${clozeResult.cbow.top1}`
                            : `CBOW Top1：${clozeResult.cbow.top1}（答错了）`}
                        </h3>
                      </div>
                      <span className="control-hint">
                        正确词「{clozeResult.answer}」排名第 {clozeResult.cbow.answer_rank} · 概率{' '}
                        {(clozeResult.cbow.answer_prob * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="game-cbow-list">
                      {clozeResult.cbow.predictions.map((p) => (
                        <div className="game-cbow-row" key={p.word}>
                          <span className="game-cbow-word">
                            {p.word}
                            {p.word === clozeResult.answer && <em>正确词</em>}
                          </span>
                          <span className="game-cbow-track">
                            <i style={{ width: `${Math.max(1.5, Math.min(100, p.prob * 100))}%` }} />
                          </span>
                          <span className="mono game-cbow-prob">{formatProb(p.prob)}</span>
                        </div>
                      ))}
                    </div>
                    <p className="note">
                      {clozeResult.cbow.note} 本题上下文：{clozeResult.cbow.context.join(' / ')}
                    </p>
                  </div>

                  <div className="game-actions">
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => loadCloze(cloze.id)}
                      disabled={clozeLoading}
                    >
                      <Shuffle size={15} />
                      {clozeLoading ? '换题中…' : '下一题'}
                    </button>
                  </div>
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------ 语境辨义 */}
      {tab === 'sense' && (
        <div className="game-panel">
          <section className="sheet game-stage">
            <div className="game-stage-head">
              <div>
                <span className="eyebrow">语境辨义镜</span>
                <h2 className="game-prompt">同一个词，在两句话里意思一样吗？</h2>
                <p className="note">
                  静态词向量把这个词永远表示成同一个向量（相似度 1.0000）；BERT 会先读整句话，再看这个词在两处语境里的向量差多少。
                </p>
              </div>
            </div>

            <div className="chip-row chip-row-tight">
              <span className="control-label">填入示例</span>
              {SENSE_EXAMPLES.map((ex, i) => (
                <button
                  key={ex.label}
                  type="button"
                  className={`example-chip ${senseIdx === i ? 'on' : ''}`}
                  onClick={() => chooseSenseExample(i)}
                >
                  {ex.label}
                </button>
              ))}
            </div>

            <div className="game-sense-inputs">
              <div>
                <label htmlFor="sense-a">
                  句子 A <span>包含目标词</span>
                </label>
                <textarea
                  id="sense-a"
                  className="text-input"
                  rows={3}
                  maxLength={220}
                  value={senseA}
                  onChange={(e) => {
                    setSenseA(e.target.value)
                    setSenseIdx(-1)
                  }}
                  placeholder="输入第一句，例如：我今天在超市买了一个很甜的苹果。"
                />
              </div>
              <div>
                <label htmlFor="sense-b">
                  句子 B <span>包含同一个目标词</span>
                </label>
                <textarea
                  id="sense-b"
                  className="text-input"
                  rows={3}
                  maxLength={220}
                  value={senseB}
                  onChange={(e) => {
                    setSenseB(e.target.value)
                    setSenseIdx(-1)
                  }}
                  placeholder="输入第二句，例如：我刚买了一部新款苹果手机。"
                />
              </div>
            </div>

            <div className="game-sense-target-row">
              <div>
                <label htmlFor="sense-target">目标词</label>
                <input
                  id="sense-target"
                  className="text-input text-input-single"
                  maxLength={24}
                  value={senseTarget}
                  onChange={(e) => {
                    setSenseTarget(e.target.value)
                    setSenseIdx(-1)
                  }}
                  placeholder="例如：苹果"
                />
              </div>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                onClick={() => analyzeSense(senseA, senseB, senseTarget)}
                disabled={senseLoading}
              >
                <Sparkles size={15} />
                {senseLoading ? 'BERT 正在读句子…' : '现场计算 BERT 相似度'}
              </button>
            </div>
            <p className="note game-model-hint">
              模型：bert-base-chinese · 取最后 4 层（第 9–12 层）目标词位置的均值向量；首次调用会等待本地模型加载。
            </p>

            {senseError && <ErrorNote message={senseError} />}
            {senseLoading && <Loading label="BERT 正在读取两句话的上下文…" />}

            {senseResult && !senseLoading && (
              <div className="game-sense-result">
                <div className="stats">
                  <div>
                    <small>静态词向量相似度</small>
                    <strong className="metric">1.0000</strong>
                  </div>
                  <div>
                    <small>BERT 上下文相似度</small>
                    <strong className="metric game-hot-text">{senseResult.cosine.toFixed(4)}</strong>
                  </div>
                  <div>
                    <small>变化量 1 − cos</small>
                    <strong className="metric">{senseResult.gap.toFixed(4)}</strong>
                  </div>
                </div>

                <div className="game-bars">
                  <div className="game-bar-row">
                    <span>静态词向量</span>
                    <span className="game-bar-track">
                      <i className="is-static" style={{ width: '100%' }} />
                    </span>
                    <b className="mono">1.0000</b>
                  </div>
                  <div className="game-bar-row">
                    <span>BERT 读整句</span>
                    <span className="game-bar-track">
                      <i style={{ width: `${Math.max(0, Math.min(1, senseResult.cosine)) * 100}%` }} />
                    </span>
                    <b className="mono">{senseResult.cosine.toFixed(4)}</b>
                  </div>
                </div>

                <div className="game-sense-sentences">
                  <div>
                    <span className="control-label">句子 A · 目标词「{senseResult.target}」</span>
                    <p>
                      <Highlight text={senseResult.sentence_a} word={senseResult.target} />
                    </p>
                  </div>
                  <div>
                    <span className="control-label">句子 B · 目标词「{senseResult.target}」</span>
                    <p>
                      <Highlight text={senseResult.sentence_b} word={senseResult.target} />
                    </p>
                  </div>
                </div>
                <p className="note">
                  余弦值衡量两处「{senseResult.target}」的上下文向量有多接近，不是“同义/不同义”的分类概率；换一个词或换一句同义对照更容易看出来。
                </p>
              </div>
            )}
          </section>
        </div>
      )}
    </Workspace>
  )
}
