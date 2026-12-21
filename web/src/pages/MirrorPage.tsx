import { useRef, useState } from 'react'
import { ChevronDown, FileText, Layers3, Network, Play, ShieldAlert } from 'lucide-react'
import { apiPost, errorMessage } from '../api'
import { Workspace } from '../components/Workspace'
import { ErrorNote, Loading } from '../components/ui'

interface WordVecOne {
  score: number | null
  covered_a: number
  covered_b: number
  total_a: number
  total_b: number
  coverage: number
  error?: string
}

interface CheckResult {
  tfidf: {
    score: number
    tokens_a: number
    tokens_b: number
    shared_terms: string[]
    note: string
  }
  word2vec: {
    score: number | null
    coverage: number
    low_coverage: boolean
    sg: WordVecOne
    cbow: WordVecOne
    note: string
  }
  bert: {
    score: number | null
    model?: string
    layers_used?: string
    dim?: number
    device?: string
    token_counts?: number[]
    truncated?: boolean
    error?: string
    note?: string
  }
  keywords: {
    known: string[]
    unknown: string[]
  }
  shared_terms: string[]
  verdict: string
  disclaimer: string
  model: {
    embedding: string
    vocab_size: number
    bert: string
    max_chars: number
  }
}

const EXAMPLES = [
  {
    label: '西游同义改写',
    a: '行者抡起金箍棒，把妖怪打跑了。',
    b: '孙悟空举起如意金箍棒，将妖精赶走了。',
  },
  {
    label: '完全不同内容',
    a: '行者抡起金箍棒，把妖怪打跑了。',
    b: '今天天气很好，我准备去公园散步。',
  },
  {
    label: '词序颠倒',
    a: '行者抡起金箍棒，把妖怪打跑了。',
    b: '妖怪抡起金箍棒，把行者打跑了。',
  },
  {
    label: '苹果 · 同义',
    a: '我今天在超市买了一个很甜的苹果。',
    b: '这个苹果是红富士，吃起来特别脆。',
  },
  {
    label: '苹果 · 异义',
    a: '我今天在超市买了一个很甜的苹果。',
    b: '我刚买了一部新款苹果手机。',
  },
]

function pct(score: number | null | undefined): number {
  if (score === null || score === undefined || Number.isNaN(score)) return 0
  return Math.max(0, Math.min(1, score)) * 100
}

function scoreText(score: number | null | undefined): string {
  if (score === null || score === undefined || Number.isNaN(score)) return '—'
  return score.toFixed(4)
}

function coverageText(cov: number): string {
  return Math.round(cov * 100) + '%'
}

export default function MirrorPage() {
  const [textA, setTextA] = useState(EXAMPLES[0].a)
  const [textB, setTextB] = useState(EXAMPLES[0].b)
  const [exampleIdx, setExampleIdx] = useState(0)
  const [result, setResult] = useState<CheckResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const seqRef = useRef(0)

  const chooseExample = (idx: number) => {
    const ex = EXAMPLES[idx]
    seqRef.current += 1
    setExampleIdx(idx)
    setTextA(ex.a)
    setTextB(ex.b)
    setResult(null)
    setError(null)
    setLoading(false)
  }

  const runCheck = async () => {
    const a = textA.trim()
    const b = textB.trim()
    if (!a || !b) {
      setError('请把原文 A 和改写 / 对照文本 B 都填上')
      return
    }
    const seq = ++seqRef.current
    setLoading(true)
    setError(null)
    try {
      const res = await apiPost<CheckResult>('/check/compare', { text_a: a, text_b: b })
      if (seq === seqRef.current) setResult(res)
    } catch (err) {
      if (seq === seqRef.current) {
        setResult(null)
        setError(errorMessage(err))
      }
    } finally {
      if (seq === seqRef.current) setLoading(false)
    }
  }

  const sidebar = (
    <>
      <div className="label">怎么用</div>
      <ol className="game-steps">
        <li>左边放原文 A，右边放改写或对照文本 B，每段最多 1,200 字。</li>
        <li>选一个示例或自己粘贴，点击“开始体检”。</li>
        <li>先看三张分数卡，再核对“参考解读”和词表覆盖提示。</li>
      </ol>

      <details className="game-reveal">
        <summary>
          三套引擎怎么看
          <ChevronDown size={15} />
        </summary>
        <div className="game-reveal-body">
          <p>
            <b>字面引擎 · TF-IDF</b>：只数词项。换掉原词就低分；原词照搬或打乱词序仍可能高分。
          </p>
          <p>
            <b>词向量引擎 · Word2Vec</b>：把词向量取平均再算余弦。能发现“行者 → 孙悟空、妖怪 → 妖精”这类替换，但只认 4,183 词的静态词表，也不看词序。
          </p>
          <p>
            <b>上下文引擎 · BERT</b>：读整句再编码。句意相近的改写通常更高，但对词序颠倒不敏感；基础模型的分数整体偏高，更适合做相对比较。
          </p>
        </div>
      </details>

      <details className="game-reveal">
        <summary>
          已知局限与边界
          <ChevronDown size={15} />
        </summary>
        <div className="game-reveal-body">
          <p>三套分数都不是校准过的抄袭概率，不宣称正式查重结论。</p>
          <p>词向量只看《西游记》语料词表；遇到大量未登录词时，页面会提示覆盖率偏低。</p>
          <p>BERT 适合判断整体句意是否接近，不能单独用来判断角色互换或词序对调。</p>
        </div>
      </details>

      <div className="game-reveal-body mirror-side-boundary">
        <ShieldAlert size={15} />
        <span>{result?.disclaimer || '结果仅用于观察文本表示差异，不是查重率或抄袭概率。'}</span>
      </div>
    </>
  )

  return (
    <Workspace panelTitle="引擎说明" settings={sidebar}>
      <div className="row between">
        <div>
          <h1>文镜查重</h1>
          <div className="meta">
            两段文本的改写相似度体检
            <i />
            TF-IDF · Word2Vec · BERT
            <i />
            本地计算
          </div>
        </div>
        <span className="game-pill">不是查重率 · 只作参考</span>
      </div>

      <section className="sheet mirror-input-card">
        <div className="chip-row chip-row-tight">
          <span className="control-label">一键示例</span>
          {EXAMPLES.map((ex, i) => (
            <button
              key={ex.label}
              type="button"
              className={`example-chip ${exampleIdx === i ? 'on' : ''}`}
              onClick={() => chooseExample(i)}
            >
              {ex.label}
            </button>
          ))}
        </div>

        <div className="mirror-inputs">
          <div>
            <label htmlFor="mirror-a">
              原文 A <span>{textA.length} / 1200</span>
            </label>
            <textarea
              id="mirror-a"
              className="text-input mirror-textarea"
              rows={5}
              maxLength={1200}
              value={textA}
              onChange={(e) => {
                setTextA(e.target.value)
                setExampleIdx(-1)
                setResult(null)
              }}
              placeholder="粘贴原文或第一段文字…"
            />
          </div>
          <div>
            <label htmlFor="mirror-b">
              改写 / 对照文本 B <span>{textB.length} / 1200</span>
            </label>
            <textarea
              id="mirror-b"
              className="text-input mirror-textarea"
              rows={5}
              maxLength={1200}
              value={textB}
              onChange={(e) => {
                setTextB(e.target.value)
                setExampleIdx(-1)
                setResult(null)
              }}
              placeholder="粘贴改写或用来对照的第二段文字…"
            />
          </div>
        </div>

        <div className="mirror-run-row">
          <button type="button" className="btn btn-primary btn-lg" onClick={runCheck} disabled={loading}>
            <Play size={15} fill="currentColor" />
            {loading ? '正在体检…' : '开始体检'}
          </button>
          <span className="control-hint">每段最多 1,200 字 · 文字只用于本次本地计算，不会保存</span>
        </div>
        {loading && <Loading label="正在计算 TF-IDF、词向量和 BERT 相似度…" />}
        {error && <ErrorNote message={error} />}
      </section>

      {result && !loading && (
        <div className="mirror-results">
          <section className="mirror-verdict">
            <div>
              <span className="eyebrow">参考解读</span>
              <h2>{result.verdict}</h2>
            </div>
            <p className="note">{result.disclaimer}</p>
          </section>

          <div className="mirror-engine-grid">
            <article className="mirror-card">
              <div className="mirror-card-head">
                <span className="mirror-engine-icon">
                  <FileText size={17} />
                </span>
                <div className="mirror-card-title">
                  <h3>字面引擎</h3>
                  <small>TF-IDF 词袋余弦</small>
                </div>
                <strong className="mirror-score">{scoreText(result.tfidf.score)}</strong>
              </div>
              <div className="mirror-track" aria-hidden="true">
                <i style={{ width: `${pct(result.tfidf.score)}%` }} />
              </div>
              <p className="note">换同义词就掉分；打乱词序仍可能拿高分。</p>
              <div className="mirror-facts">
                <span>
                  共同词：
                  {result.tfidf.shared_terms.length ? result.tfidf.shared_terms.join('、') : '无'}
                </span>
                <span>
                  有效词：A {result.tfidf.tokens_a} 个 · B {result.tfidf.tokens_b} 个
                </span>
              </div>
            </article>

            <article className="mirror-card">
              <div className="mirror-card-head">
                <span className="mirror-engine-icon">
                  <Network size={17} />
                </span>
                <div className="mirror-card-title">
                  <h3>词向量引擎</h3>
                  <small>Skip-Gram + CBOW 平均</small>
                </div>
                <strong className="mirror-score">{scoreText(result.word2vec.score)}</strong>
              </div>
              <div className="mirror-track" aria-hidden="true">
                <i
                  className="is-teal"
                  style={{ width: `${pct(result.word2vec.score)}%` }}
                />
              </div>
              <p className="note">能发现近义替换，但只看静态词表、不看词序。</p>
              <div className="mirror-sub-scores">
                <span>
                  Skip-Gram <b>{scoreText(result.word2vec.sg.score)}</b>
                  <small>
                    {result.word2vec.sg.covered_a + result.word2vec.sg.covered_b} /{' '}
                    {result.word2vec.sg.total_a + result.word2vec.sg.total_b} 词在词表
                  </small>
                </span>
                <span>
                  CBOW <b>{scoreText(result.word2vec.cbow.score)}</b>
                  <small>
                    {result.word2vec.cbow.covered_a + result.word2vec.cbow.covered_b} /{' '}
                    {result.word2vec.cbow.total_a + result.word2vec.cbow.total_b} 词在词表
                  </small>
                </span>
              </div>
              <div className={`inline-notice ${result.word2vec.low_coverage ? '' : 'notice-soft'}`}>
                词表覆盖率 {coverageText(result.word2vec.coverage)}
                {result.word2vec.low_coverage
                  ? ' · 覆盖率偏低，很多词不在《西游记》4,183 词表中，词向量分数仅供参考。'
                  : ' · 大部分词都能在 4,183 词的词表里查到。'}
              </div>
            </article>

            <article className="mirror-card">
              <div className="mirror-card-head">
                <span className="mirror-engine-icon">
                  <Layers3 size={17} />
                </span>
                <div className="mirror-card-title">
                  <h3>上下文引擎</h3>
                  <small>BERT 句向量余弦</small>
                </div>
                <strong className="mirror-score">{scoreText(result.bert.score)}</strong>
              </div>
              <div className="mirror-track" aria-hidden="true">
                <i
                  className="is-purple"
                  style={{ width: `${pct(result.bert.score)}%` }}
                />
              </div>
              <p className="note">
                {result.bert.score === null
                  ? '本次 BERT 未能计算，可先参考另外两套引擎。'
                  : '读整句再编码，对语义改写更敏感，但基础模型分数通常偏高。'}
              </p>
              <div className="mirror-facts">
                <span>
                  模型：{result.bert.model || result.model.bert}
                  {result.bert.dim ? ` · ${result.bert.dim} 维` : ''}
                </span>
                <span>{result.bert.layers_used || '最后 4 层（第 9–12 层）均值池化'}</span>
                {result.bert.token_counts && (
                  <span>
                    输入 token：A {result.bert.token_counts[0]} · B {result.bert.token_counts[1]}（最多 256）
                  </span>
                )}
              </div>
              {result.bert.truncated && (
                <div className="inline-notice">超长文本只截取前 256 个 token 参与计算。</div>
              )}
              {result.bert.error && <div className="inline-notice">BERT 计算失败：{result.bert.error}</div>}
            </article>
          </div>

          <section className="sheet mirror-keywords">
            <div className="row between">
              <h3>词表覆盖小条</h3>
              <span className="control-hint">
                词向量只在《西游记》{result.model.vocab_size.toLocaleString('en-US')} 个词里查表
              </span>
            </div>
            <div className="mirror-keyword-row">
              <span className="control-label">在词表</span>
              <div className="mirror-chip-wrap">
                {result.keywords.known.length ? (
                  result.keywords.known.map((word) => (
                    <span className="mirror-chip is-known" key={word}>
                      {word}
                    </span>
                  ))
                ) : (
                  <span className="note">暂无</span>
                )}
              </div>
            </div>
            <div className="mirror-keyword-row">
              <span className="control-label">未登录词</span>
              <div className="mirror-chip-wrap">
                {result.keywords.unknown.length ? (
                  result.keywords.unknown.map((word) => (
                    <span className="mirror-chip is-unknown" key={word}>
                      {word}
                    </span>
                  ))
                ) : (
                  <span className="note">没有未登录词</span>
                )}
              </div>
            </div>
            <p className="note">
              TF-IDF 不受这个 4,183 词表限制，会直接统计字面词项；词向量只统计表内词，BERT
              使用自己的字词切分，不受该词表限制。
            </p>
          </section>
        </div>
      )}
    </Workspace>
  )
}
