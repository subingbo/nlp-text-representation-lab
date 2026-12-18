import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, CheckCircle2, Lightbulb, RotateCcw, Trophy, XCircle } from 'lucide-react'
import { useDocumentTitle, usePersistentState } from '../hooks'

interface QuizQuestion {
  id: string
  tag: string
  kind: 'concept' | 'numeric'
  prompt: string
  context?: string
  options?: string[]
  answer?: number
  numericAnswer?: number
  tolerance?: number
  unit?: string
  explanation: string
}

interface AnswerRecord {
  id: string
  tag: string
  correct: boolean
}

const OPTION_LETTERS = ['A', 'B', 'C', 'D']
const BEST_KEY = 'cijian_quiz_best_v1'

function randInt(min: number, max: number): number {
  return Math.floor(Math.random() * (max - min + 1)) + min
}

function pick<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)]
}

function buildNumericSample(): QuizQuestion {
  const N = randInt(10, 15)
  const w = randInt(1, 3)
  const answer = 2 * w * N - w * (w + 1)
  return {
    id: 'num-sample',
    tag: '窗口计算',
    kind: 'numeric',
    context: `一句有 ${N} 个词，窗口大小 w = ${w}，按 Skip-Gram 生成训练样本（中心词 → 每个上下文词）。`,
    prompt: '这句话一共会产生多少条 Skip-Gram 训练样本？',
    numericAnswer: answer,
    tolerance: 0,
    unit: '条',
    explanation: `每个中心词最多贡献 2w = ${2 * w} 条样本，共 2wN = ${2 * w * N} 条；但句首和句尾会截断，左右两端一共少了 w(w+1) = ${w * (w + 1)} 条。所以 Skip-Gram 样本数 = 2wN − w(w+1) = ${answer} 条。作为对比，CBOW 每个中心词 1 条，共 ${N} 条。`,
  }
}

function buildNumericCost(): QuizQuestion {
  const V = pick([4000, 6000, 8000, 12000, 20000, 50000])
  const K = pick([2, 3, 4, 5, 6, 8])
  const raw = V / (K + 1)
  const answer = Math.round(raw * 10) / 10
  return {
    id: 'num-cost',
    tag: '加速计算',
    kind: 'numeric',
    context: `词表大小 V = ${V}，负采样每个正样本抽 K = ${K} 个负样本。朴素 Softmax 每条样本约做 V 次词表打分；负采样做 K + 1 次二分类。`,
    prompt: '负采样的计算次数约是朴素 Softmax 的 1 / x。x 约为多少？（保留 1 位小数）',
    numericAnswer: answer,
    tolerance: 0.15,
    unit: '倍',
    explanation: `负采样每条样本只做 K + 1 = ${K + 1} 次二分类，所以计算量之比 x = V / (K + 1) = ${V} / ${K + 1} ≈ ${answer}。也就是说，负采样把这一步的计算量降到了原来的约 1/${answer}。`,
  }
}

function buildQuiz(): QuizQuestion[] {
  const concepts: QuizQuestion[] = [
    {
      id: 'c1',
      tag: '分布假设',
      kind: 'concept',
      prompt: '“经常出现在相似上下文里的词，意思往往相近。”这讲的是哪种思想？',
      options: ['分布式假设（分布假设）', '最短编辑距离', '齐夫定律', '最大正向匹配'],
      answer: 0,
      explanation:
        '分布式假设（distributional hypothesis）认为词义体现在它的上下文分布里。滑动窗口、LSA、CBOW、Skip-Gram 都是在用不同的方式利用共现信息。',
    },
    {
      id: 'c2',
      tag: 'LSA',
      kind: 'concept',
      prompt: 'LSA 对“词 × 文档”的 TF-IDF 矩阵做截断 SVD，主要目的是什么？',
      options: [
        '把稀疏的高维矩阵压到低维潜在语义空间',
        '把繁体中文转换成简体中文',
        '精确统计每个词在每篇文档里出现几次',
        '给每个句子标注词性',
      ],
      answer: 0,
      explanation:
        'SVD 把 A 分解成 UΣVᵀ，只保留前 k 个最大的奇异值对应维度。这样把“词”和“文档”映射到同一个低维潜在语义空间，缓解稀疏性，也让语义相近的词在空间里靠近。',
    },
    {
      id: 'c3',
      tag: 'CBOW / Skip-Gram',
      kind: 'concept',
      prompt: '窗口大小 w 相同时（忽略边界截断），Skip-Gram 的训练样本数大约是 CBOW 的多少倍？',
      options: ['完全相同，都是 1 倍', '约 2w 倍', '约 w² 倍', '约词表大小 V 倍'],
      answer: 1,
      explanation:
        'CBOW 对每个中心词只产生 1 条“多个上下文 → 中心词”的样本；Skip-Gram 对每个中心词要分别预测左右各 w 个上下文词，产生约 2w 条样本。边界截断会让实际倍数略小于 2w，但 Skip-Gram 的样本仍然多得多。',
    },
    {
      id: 'c4',
      tag: '负采样',
      kind: 'concept',
      prompt: '负采样为什么按词频的 0.75 次方抽样，而不是直接按原始词频抽样？',
      options: [
        '让每个词被抽成负样本的概率完全相同',
        '让训练句子变短，节省分词时间',
        '压低超高频词、抬高低频词被抽到的机会，避免负样本几乎全被少数高频词占满',
        '这样可以不再需要正样本',
      ],
      answer: 2,
      explanation:
        '指数 0.75 小于 1，相当于把分布“压平”：高频词仍然更容易被抽到，但占比被压低；低频词相对上升，有机会成为负样本。这样既保证采样有效，又不会让负样本清一色是“行者、八戒”这类高频词。',
    },
    {
      id: 'c5',
      tag: '层次 Softmax',
      kind: 'concept',
      prompt: '关于层次 Softmax（Hierarchical Softmax），下面哪种说法最准确？',
      options: [
        '每个词都要把整个词表 V 个词算一遍',
        '把词放在 Huffman 树的叶子上，预测一个词只需沿根到叶的路径做二分类，计算量取决于路径长度',
        '它只能和 CBOW 搭配，不能和 Skip-Gram 一起用',
        '它和负采样完全等价，没有任何近似',
      ],
      answer: 1,
      explanation:
        '层次 Softmax 按词频构造 Huffman 树，每个叶子对应一个词的一次路径二分类。高频词离根近、路径短；低频词路径长。它把每样本约 O(V) 的计算降为路径长度，真实平均路径长度取决于词频分布，并不是所有词都恰好走 ⌈log₂V⌉ 步。',
    },
  ]
  const lastConcept: QuizQuestion = {
    id: 'c6',
    tag: '静态 vs 动态',
    kind: 'concept',
    prompt: '关于静态词向量与 BERT 动态词向量，下面哪一项是正确的？',
    options: [
      '静态词向量里同一个词在不同句子中查到同一行向量；BERT 的向量会随上下文变化',
      'BERT 给每个词只存一个固定向量，因此查表比 CBOW 更快',
      '静态词向量能够自然区分“苹果（水果）”和“苹果（手机）”',
      'BERT 算出的余弦相似度可以直接当作“同义 / 不同义”的概率',
    ],
    answer: 0,
    explanation:
      'CBOW / Skip-Gram 的词向量是词表里的一行参数，与句子无关，所以同一个词的跨句余弦相似度恒为 1；BERT 先把整句话编码，再输出每个位置的上下文向量。余弦相似度只是相对指标，不是校准过的概率，判断语义是否变化时最好配同义对照句。',
  }
  return [...concepts, buildNumericSample(), lastConcept, buildNumericCost()]
}

export default function QuizPage() {
  useDocumentTitle('随堂自测')
  const [best, setBest] = usePersistentState<number>(BEST_KEY, 0)
  const [round, setRound] = useState(0)
  const [quiz, setQuiz] = useState<QuizQuestion[]>(() => buildQuiz())
  const [index, setIndex] = useState(0)
  const [selectedOption, setSelectedOption] = useState<number | null>(null)
  const [numericInput, setNumericInput] = useState('')
  const [numericError, setNumericError] = useState<string | null>(null)
  const [revealed, setRevealed] = useState(false)
  const [lastCorrect, setLastCorrect] = useState(false)
  const [records, setRecords] = useState<AnswerRecord[]>([])
  const [finished, setFinished] = useState(false)
  const [justBest, setJustBest] = useState(false)

  const total = quiz.length
  const q = quiz[index]
  const correctCount = useMemo(() => records.filter((r) => r.correct).length, [records])
  const progress = finished ? 100 : ((index + (revealed ? 1 : 0)) / total) * 100

  const restart = () => {
    setQuiz(buildQuiz())
    setIndex(0)
    setSelectedOption(null)
    setNumericInput('')
    setNumericError(null)
    setRevealed(false)
    setLastCorrect(false)
    setRecords([])
    setFinished(false)
    setJustBest(false)
    setRound((r) => r + 1)
  }

  const record = (correct: boolean) => {
    setLastCorrect(correct)
    setRevealed(true)
    setRecords((prev) => [...prev, { id: q.id, tag: q.tag, correct }])
  }

  const chooseOption = (i: number) => {
    if (revealed) return
    setSelectedOption(i)
    record(i === q.answer)
  }

  const submitNumeric = () => {
    if (revealed) return
    const raw = numericInput.trim().replace(',', '.')
    const value = Number(raw)
    if (!raw || !Number.isFinite(value)) {
      setNumericError('请输入一个数字，例如：42 或 322.4')
      return
    }
    setNumericError(null)
    const correct = Math.abs(value - (q.numericAnswer ?? 0)) <= (q.tolerance ?? 0) + 1e-9
    setLastCorrect(correct)
    setRevealed(true)
    setRecords((prev) => [...prev, { id: q.id, tag: q.tag, correct }])
  }

  const next = () => {
    if (index < total - 1) {
      setIndex((i) => i + 1)
      setSelectedOption(null)
      setNumericInput('')
      setNumericError(null)
      setRevealed(false)
      setLastCorrect(false)
    } else {
      const finalCount = records.filter((r) => r.correct).length
      setFinished(true)
      if (finalCount > best) {
        setBest(finalCount)
        setJustBest(true)
      }
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  const bestToShow = Math.max(best, correctCount)
  const wrongTags = records.filter((r) => !r.correct).map((r) => r.tag)

  // ------------------------------------------------------------ 结果页
  if (finished) {
    const pct = Math.round((correctCount / total) * 100)
    const verdict =
      pct === 100
        ? '满分！从窗口到 BERT，这条主线你已经完整串起来了。'
        : pct >= 75
          ? '掌握得不错，只差一两个细节，回看对应章节的实验就能补上。'
          : pct >= 50
            ? '主线有印象了，建议回到“互动课堂”把 LSA、CBOW / Skip-Gram 的样本与公式再动手过一遍。'
            : '别急，这本来就是用来查漏补缺的。带着错题回到实验里点一点，理解会比背结论更快。'
    return (
      <div className="quiz-page">
        <div className="quiz-shell">
          <div className="quiz-result-card">
            <div className="eyebrow">随堂自测 · 完成</div>
            <h1>这一轮，你答对了 {correctCount} / {total} 题</h1>
            <div className="quiz-result-main">
              <div className="score-ring" style={{ background: `conic-gradient(${pct === 100 ? '#0E6F64' : pct >= 75 ? '#0E6F64' : pct >= 50 ? '#BF7A1F' : '#B84A5E'} ${pct * 3.6}deg, #E9EDE6 0deg)` }}>
                <div className="score-ring-inner">
                  <b>{pct}%</b>
                  <span>正确率</span>
                </div>
              </div>
              <div className="quiz-result-copy">
                <p>{verdict}</p>
                <div className="quiz-result-facts">
                  <span>
                    <Trophy size={15} /> 历史最好成绩：<b>{bestToShow} / {total}</b>
                  </span>
                  {justBest && <span className="best-badge">新纪录</span>}
                </div>
                <div className="quiz-result-actions">
                  <button type="button" className="btn btn-primary btn-lg" onClick={restart}>
                    <RotateCcw size={15} /> 再做一次（计算题会换数字）
                  </button>
                  <Link to="/labs/preprocess" className="btn btn-ghost btn-lg">
                    回互动课堂复习
                  </Link>
                </div>
              </div>
            </div>

            <div className="quiz-breakdown">
              {records.map((r, i) => (
                <div key={`${r.id}-${i}`} className={`quiz-breakdown-row ${r.correct ? 'ok' : 'bad'}`}>
                  <span className="quiz-breakdown-index">{i + 1}</span>
                  <span className="quiz-breakdown-tag">{r.tag}</span>
                  <span className="quiz-breakdown-status">
                    {r.correct ? (
                      <>
                        <CheckCircle2 size={15} /> 答对
                      </>
                    ) : (
                      <>
                        <XCircle size={15} /> 答错
                      </>
                    )}
                  </span>
                </div>
              ))}
            </div>
            {wrongTags.length > 0 && (
              <p className="quiz-tip">
                <Lightbulb size={15} /> 需要回看的站点：{Array.from(new Set(wrongTags)).join('、')}。上一次错题不会保留，再来一轮会生成新的计算数字。
              </p>
            )}
          </div>
        </div>
      </div>
    )
  }

  // ------------------------------------------------------------ 答题页
  const numericCorrect = revealed && lastCorrect

  return (
    <div className="quiz-page">
      <div className="quiz-shell">
        <div className="quiz-intro">
          <div>
            <div className="eyebrow">随堂自测 · 8 题</div>
            <h1>做完这 8 题，检查自己是不是真的懂了</h1>
            <p>6 道概念题 + 2 道随机计算题。选完立刻出解析；计算题的数字每一轮都会变，不能靠背答案。</p>
          </div>
          <div className="quiz-best">
            <Trophy size={16} />
            <span>
              历史最好成绩 <b>{Math.max(best, correctCount)} / {total}</b>
            </span>
            <em>仅保存在本浏览器</em>
          </div>
        </div>

        <div className="quiz-progress-wrap">
          <div className="quiz-progress-head">
            <span>
              第 <b>{index + 1}</b> / {total} 题
            </span>
            <span>
              当前答对 <b>{correctCount}</b> 题
            </span>
          </div>
          <div className="progress-track quiz-progress">
            <i style={{ width: `${progress}%` }} />
          </div>
        </div>

        <div className="quiz-card" key={`${round}-${index}`}>
          <div className="quiz-card-top">
            <span className="tag tag-teal">{q.tag}</span>
            <span className="quiz-kind">{q.kind === 'concept' ? '概念题' : '计算题'}</span>
          </div>
          {q.context && <p className="quiz-context">{q.context}</p>}
          <h2 className="quiz-question">{q.prompt}</h2>

          {q.kind === 'concept' && q.options && (
            <div className="quiz-options" role="group" aria-label="选项">
              {q.options.map((opt, i) => {
                const isCorrect = revealed && i === q.answer
                const isWrong = revealed && selectedOption === i && i !== q.answer
                const dim = revealed && !isCorrect && !isWrong
                return (
                  <button
                    key={i}
                    type="button"
                    className={`quiz-option ${isCorrect ? 'correct' : ''} ${isWrong ? 'wrong' : ''} ${dim ? 'dim' : ''}`}
                    disabled={revealed}
                    onClick={() => chooseOption(i)}
                  >
                    <span className="quiz-option-letter">{OPTION_LETTERS[i]}</span>
                    <span className="quiz-option-text">{opt}</span>
                    {isCorrect && <CheckCircle2 size={18} className="quiz-option-icon" />}
                    {isWrong && <XCircle size={18} className="quiz-option-icon" />}
                  </button>
                )
              })}
            </div>
          )}

          {q.kind === 'numeric' && (
            <div className="quiz-numeric">
              <div className="quiz-numeric-row">
                <input
                  className="text-input"
                  inputMode="decimal"
                  value={numericInput}
                  disabled={revealed}
                  onChange={(e) => {
                    setNumericInput(e.target.value)
                    setNumericError(null)
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      if (!revealed) submitNumeric()
                      else next()
                    }
                  }}
                  placeholder="输入数字，保留题目要求的小数位"
                  aria-label="你的答案"
                  autoFocus
                />
                {q.unit && <span className="quiz-unit">{q.unit}</span>}
                {!revealed && (
                  <button type="button" className="btn btn-primary" onClick={submitNumeric}>
                    提交答案
                  </button>
                )}
              </div>
              {numericError && <p className="quiz-numeric-error">{numericError}</p>}
              {revealed && (
                <div className={`quiz-numeric-verdict ${numericCorrect ? 'ok' : 'bad'}`}>
                  {numericCorrect ? <CheckCircle2 size={17} /> : <XCircle size={17} />}
                  <span>
                    你的答案：<b>{numericInput || '—'}</b>
                    {q.unit ? ` ${q.unit}` : ''}　·　正确答案：
                    <b>
                      {(q.tolerance ?? 0) > 0 ? q.numericAnswer?.toFixed(1) : q.numericAnswer} {q.unit}
                    </b>
                    {(q.tolerance ?? 0) > 0 && <em>（允许 ±{q.tolerance} 的舍入误差）</em>}
                  </span>
                </div>
              )}
            </div>
          )}

          {revealed && (
            <div className={`quiz-feedback ${lastCorrect ? 'ok' : 'bad'}`}>
              <div className="quiz-feedback-head">
                {lastCorrect ? <CheckCircle2 size={18} /> : <XCircle size={18} />}
                <b>{lastCorrect ? '回答正确' : '还差一点，看解析'}</b>
              </div>
              <p>{q.explanation}</p>
            </div>
          )}

          {revealed && (
            <div className="quiz-actions">
              <span className="control-hint">Enter 也可以继续</span>
              <button type="button" className="btn btn-primary btn-lg" onClick={next}>
                {index === total - 1 ? '查看成绩' : '下一题'} <ArrowRight size={16} />
              </button>
            </div>
          )}
        </div>

        <p className="quiz-footnote">
          {round > 0 && <span>第 {round + 1} 轮 · </span>}不需要登录，不收集任何输入；刷新页面会重新开始，但历史最好成绩会保留在本浏览器。
        </p>
      </div>
    </div>
  )
}
