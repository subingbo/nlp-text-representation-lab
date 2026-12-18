import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeftRight, ArrowRight, Info, Map as MapIcon, Search } from 'lucide-react'
import { apiGet, apiPost, errorMessage, format3, formatInt } from '../api'
import type { Meta, Neighbor, SpaceData } from '../types'
import { useDocumentTitle } from '../hooks'
import { EChart, ErrorNote, ExportButton, Loading, Panel, Segmented, Tag, type EChartHandle } from '../components/ui'
import { COLORS, FONT_BODY, tooltipBase } from '../lib/theme'

type ModelKey = 'cbow' | 'sg' | 'lsa'
type MethodKey = 'pca' | 'tsne'

interface CompareModelResult {
  available: boolean
  similarity: number | null
  neighbors_a: Neighbor[]
  neighbors_b: Neighbor[]
  reason?: string
  missing?: string[]
  k?: number
}

interface CompareResult {
  word_a: string
  word_b: string
  models: Record<ModelKey, CompareModelResult>
}

const EXAMPLES: Record<ModelKey, string[]> = {
  cbow: ['行者', '八戒', '师父', '金箍棒', '菩萨', '沙僧'],
  sg: ['行者', '八戒', '师父', '金箍棒', '菩萨', '沙僧'],
  lsa: ['行者', '八戒', '师父', '三藏', '菩萨', '沙僧'],
}

const MODEL_LABEL: Record<ModelKey, string> = { cbow: 'CBOW', sg: 'Skip-Gram', lsa: 'LSA' }
const COMPARE_EXAMPLES: [string, string][] = [
  ['行者', '师父'],
  ['大圣', '八戒'],
  ['三藏', '沙僧'],
]

export default function ExplorePage() {
  useDocumentTitle('向量探索')
  const [meta, setMeta] = useState<Meta | null>(null)
  const [model, setModel] = useState<ModelKey>('cbow')
  const [method, setMethod] = useState<MethodKey>('pca')
  const [space, setSpace] = useState<SpaceData | null>(null)
  const [spaceLoading, setSpaceLoading] = useState(true)
  const [spaceError, setSpaceError] = useState<string | null>(null)
  const [selectedWord, setSelectedWord] = useState('行者')
  const [queryNonce, setQueryNonce] = useState(0)
  const [searchWord, setSearchWord] = useState('行者')
  const [neighbors, setNeighbors] = useState<Neighbor[]>([])
  const [neighborWord, setNeighborWord] = useState('行者')
  const [neighborsLoading, setNeighborsLoading] = useState(false)
  const [neighborsError, setNeighborsError] = useState<string | null>(null)
  const [showAllLabels, setShowAllLabels] = useState(false)
  const [spaceReload, setSpaceReload] = useState(0)
  const cacheRef = useRef<Map<string, SpaceData>>(new Map())
  const spaceSeq = useRef(0)
  const nbSeq = useRef(0)
  const mapChartRef = useRef<EChartHandle>(null)

  // 跨模型对比
  const [compA, setCompA] = useState('行者')
  const [compB, setCompB] = useState('师父')
  const [compApplied, setCompApplied] = useState({ a: '行者', b: '师父', nonce: 0 })
  const [compResult, setCompResult] = useState<CompareResult | null>(null)
  const [compLoading, setCompLoading] = useState(false)
  const [compError, setCompError] = useState<string | null>(null)
  const compSeq = useRef(0)

  useEffect(() => {
    apiGet<Meta>('/meta')
      .then(setMeta)
      .catch(() => undefined)
  }, [])

  // 二维地图数据
  const spaceKey = model === 'lsa' ? 'lsa' : `${model}-${method}`
  useEffect(() => {
    const seq = ++spaceSeq.current
    setSpaceError(null)
    const cached = cacheRef.current.get(spaceKey)
    if (cached) {
      setSpace(cached)
      setSpaceLoading(false)
      return
    }
    setSpaceLoading(true)
    const url = model === 'lsa' ? '/explore/space?model=lsa&method=pca' : `/explore/space?model=${model}&method=${method}`
    apiGet<SpaceData>(url)
      .then((res) => {
        if (seq !== spaceSeq.current) return
        cacheRef.current.set(spaceKey, res)
        setSpace(res)
        setSpaceLoading(false)
      })
      .catch((err) => {
        if (seq !== spaceSeq.current) return
        setSpaceError(errorMessage(err))
        setSpaceLoading(false)
      })
  }, [spaceKey, model, method, spaceReload])

  // 切换空间时，如果当前选中的词不在新空间里，回到“行者”
  useEffect(() => {
    if (!space) return
    if (space.words.includes(selectedWord)) return
    const fallback = space.words.includes('行者') ? '行者' : space.words[0]
    if (fallback) {
      setSelectedWord(fallback)
      setSearchWord(fallback)
      setQueryNonce((n) => n + 1)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [space])

  // 查询近邻
  useEffect(() => {
    const word = selectedWord.trim()
    if (!word) return
    const seq = ++nbSeq.current
    setNeighborsLoading(true)
    setNeighborsError(null)
    setNeighborWord(word)
    let request: Promise<Neighbor[]>
    if (model === 'lsa') {
      request = apiPost<{ results: Neighbor[] }>('/lsa/query', { query_type: 'term', query: word, k: 12 }).then((res) =>
        res.results.map((r) => ({ word: r.word, score: r.score })),
      )
    } else {
      request = apiPost<{ neighbors: Neighbor[] }>('/embedding/neighbors', { model, word, top_k: 8 }).then((res) => res.neighbors)
    }
    request
      .then((rows) => {
        if (seq !== nbSeq.current) return
        setNeighbors(rows)
        setNeighborsLoading(false)
      })
      .catch((err) => {
        if (seq !== nbSeq.current) return
        setNeighbors([])
        setNeighborsError(errorMessage(err))
        setNeighborsLoading(false)
      })
  }, [selectedWord, model, queryNonce])

  // 跨模型对比请求
  useEffect(() => {
    const seq = ++compSeq.current
    setCompLoading(true)
    setCompError(null)
    apiPost<CompareResult>('/explore/compare', {
      word_a: compApplied.a,
      word_b: compApplied.b,
      lsa_k: 12,
    })
      .then((res) => {
        if (seq === compSeq.current) {
          setCompResult(res)
          setCompLoading(false)
        }
      })
      .catch((err) => {
        if (seq === compSeq.current) {
          setCompResult(null)
          setCompError(errorMessage(err))
          setCompLoading(false)
        }
      })
  }, [compApplied])

  const selectWord = useCallback((word: string) => {
    const w = word.trim()
    if (!w) return
    setSelectedWord(w)
    setSearchWord(w)
    setQueryNonce((n) => n + 1)
  }, [])

  const onSubmitSearch = (e: React.FormEvent) => {
    e.preventDefault()
    const w = searchWord.trim()
    if (!w) {
      setNeighborsError('请输入要查询的词语')
      return
    }
    selectWord(w)
  }

  const neighborSet = useMemo(() => new Set(neighbors.map((n) => n.word)), [neighbors])
  const selectedOnMap = Boolean(space?.words.includes(selectedWord))

  // 地图 option
  const mapOption = useMemo(() => {
    if (!space) return {}
    const labelCandidates = new Set<string>()
    if (showAllLabels) {
      space.words.slice(0, 36).forEach((w) => labelCandidates.add(w))
    } else {
      let count = 0
      for (const w of space.words) {
        if (w.length < 2) continue
        labelCandidates.add(w)
        count += 1
        if (count >= 12) break
      }
    }
    const data = space.words.map((word, i) => {
      const isSelected = word === selectedWord
      const isNeighbor = neighborSet.has(word)
      const showLabel = isSelected || isNeighbor || labelCandidates.has(word)
      return {
        name: word,
        word,
        freq: space.freq?.[i] ?? 0,
        value: [space.x[i], space.y[i]],
        isSelected,
        isNeighbor,
        itemStyle: {
          color: isSelected ? COLORS.amber : isNeighbor ? COLORS.teal : '#93A69F',
          opacity: isSelected || isNeighbor ? 1 : 0.52,
          borderColor: '#FFFFFF',
          borderWidth: isSelected ? 2 : 0.8,
          shadowBlur: isSelected ? 12 : 0,
          shadowColor: 'rgba(191,122,31,0.4)',
        },
        label: {
          show: showLabel,
          position: 'right',
          distance: 5,
          formatter: word,
          color: isSelected ? '#8A5510' : isNeighbor ? COLORS.tealDeep : COLORS.inkSoft,
          fontWeight: isSelected || isNeighbor ? 700 : 500,
          fontSize: isSelected ? 13.5 : isNeighbor ? 12 : 11.5,
          fontFamily: FONT_BODY,
        },
      }
    })
    const names: Record<string, [string, string]> = {
      pca: ['主成分 1', '主成分 2'],
      tsne: ['t-SNE 1', 't-SNE 2'],
      latent: ['潜在维度 1', '潜在维度 2'],
    }
    const [xn, yn] = names[space.method] ?? ['维度 1', '维度 2']
    return {
      animationDuration: 500,
      animationDurationUpdate: 320,
      grid: { left: 24, right: 36, top: 32, bottom: 36, containLabel: true },
      tooltip: {
        ...tooltipBase,
        formatter: (p: any) =>
          `<b>${p.data.word}</b>${p.data.freq ? ` · 语料词频 ${formatInt(p.data.freq)}` : ''}<br/><span style="opacity:.75">点击查看它在 ${MODEL_LABEL[model]} 里的近邻</span>`,
      },
      xAxis: {
        type: 'value',
        name: xn,
        nameLocation: 'middle',
        nameGap: 24,
        nameTextStyle: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_BODY },
        axisLine: { show: true, lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { lineStyle: { color: '#ECEFE9', type: 'dashed' } },
        scale: true,
      },
      yAxis: {
        type: 'value',
        name: yn,
        nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY, align: 'left' },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { lineStyle: { color: '#ECEFE9', type: 'dashed' } },
        scale: true,
      },
      series: [
        {
          type: 'scatter',
          data,
          symbolSize: (_value: any, p: any) => (p.data.isSelected ? 16 : p.data.isNeighbor ? 11 : 7),
          labelLayout: { hideOverlap: true },
          emphasis: { scale: 1.28 },
          cursor: 'pointer',
        },
      ],
    }
  }, [space, selectedWord, neighborSet, showAllLabels, model])

  const onMapClick = useCallback(
    (params: any) => {
      if (params?.data?.word) selectWord(params.data.word)
    },
    [selectWord],
  )

  const applyCompare = (a: string, b: string) => {
    const wa = a.trim()
    const wb = b.trim()
    if (!wa || !wb) {
      setCompError('请输入两个词语')
      return
    }
    setCompA(wa)
    setCompB(wb)
    setCompApplied({ a: wa, b: wb, nonce: 0 })
  }

  const cbowMeta = meta?.models?.cbow?.meta
  const sgMeta = meta?.models?.sg?.meta
  const lsaInfo = meta?.lsa

  return (
    <div className="explore-page">
      <div className="lab-heading explore-heading">
        <div className="lab-heading-text">
          <div className="eyebrow">综合探索 · 把词放进一张地图</div>
          <h1>近邻、相似度与模型差异，一眼看懂</h1>
          <p>在二维地图上点击任意词，看看三种静态表示各自认为谁和它最像；再输入一对词，并排比较 CBOW、Skip-Gram 和 LSA 给出的答案。</p>
        </div>
        <div className="explore-heading-note">
          <Info size={15} />
          <span>地图只负责展示二维投影；近邻与相似度都由模型真实计算。无需登录。</span>
        </div>
      </div>

      <Panel
        eyebrow="词向量地图"
        title={
          <span className="inline-title">
            <MapIcon size={18} /> {MODEL_LABEL[model]} 的二维语义地图
          </span>
        }
        hint="琥珀色 = 当前选中的词，青色 = 它在这一模型下的近邻。点击地图上的点、搜索词，或点下方的推荐词都可以切换。"
        action={
          <div className="map-actions">
            <Segmented
              size="sm"
              ariaLabel="选择模型"
              value={model}
              onChange={(v) => setModel(v)}
              options={[
                { value: 'cbow', label: 'CBOW' },
                { value: 'sg', label: 'Skip-Gram' },
                { value: 'lsa', label: 'LSA' },
              ]}
            />
            {model !== 'lsa' ? (
              <Segmented
                size="sm"
                ariaLabel="投影方法"
                value={method}
                onChange={(v) => setMethod(v)}
                options={[
                  { value: 'pca', label: 'PCA' },
                  { value: 'tsne', label: 't-SNE' },
                ]}
              />
            ) : (
              <span className="control-hint map-method-note">前两个潜在语义维度</span>
            )}
            <ExportButton onClick={() => mapChartRef.current?.exportPng(`${MODEL_LABEL[model]}词向量地图`)} />
          </div>
        }
      >
        <div className="explore-layout">
          <div className="explore-map">
            {spaceError && (
              <ErrorNote
                message={spaceError}
                onRetry={() => {
                  cacheRef.current.delete(spaceKey)
                  setSpaceReload((k) => k + 1)
                }}
              />
            )}
            {spaceLoading && !space && <div className="map-loading"><Loading label="正在准备二维地图…" /></div>}
            {space && (
              <div className={spaceLoading ? 'is-refreshing' : ''}>
                <EChart ref={mapChartRef} option={mapOption} height={480} onEvents={{ click: onMapClick }} />
                <div className="map-foot">
                  <div className="map-legend">
                    <span>
                      <i className="dot dot-amber" /> 当前词
                    </span>
                    <span>
                      <i className="dot dot-teal" /> 近邻
                    </span>
                    <span>
                      <i className="dot dot-slate" /> 其他词（共 {formatInt(space.words.length)} 个）
                    </span>
                  </div>
                  <label className="check-label">
                    <input type="checkbox" checked={showAllLabels} onChange={(e) => setShowAllLabels(e.target.checked)} />
                    多显示一些词标签
                  </label>
                </div>
                <p className="panel-footnote map-note">
                  {model === 'lsa'
                    ? 'LSA 的坐标来自 SVD 分解后的前两个潜在语义维度（U·Σ）；词表是《西游记》语料中最高频的 100 个实词。'
                    : method === 'pca'
                      ? 'PCA 是线性降维：保留向量方差最大的两个方向，点的远近只能粗略反映相似度，近邻仍以右侧余弦结果为准。'
                      : 't-SNE 擅长保留局部近邻：靠得近的点通常更相似，但全局距离和坐标轴没有绝对意义；每次只做展示，不参与计算。'}
                </p>
              </div>
            )}
          </div>

          <div className="explore-side">
            <form className="explore-search" onSubmit={onSubmitSearch}>
              <label htmlFor="explore-search-input">查一个词</label>
              <div className="explore-search-row">
                <div className="neighbor-input-wrap">
                  <Search size={15} />
                  <input
                    id="explore-search-input"
                    className="text-input text-input-single"
                    value={searchWord}
                    onChange={(e) => setSearchWord(e.target.value)}
                    placeholder="输入词，例如：行者"
                    maxLength={12}
                  />
                </div>
                <button type="submit" className="btn btn-primary">
                  查近邻
                </button>
              </div>
            </form>
            <div className="chip-row chip-row-tight">
              <span className="control-label">试试</span>
              {EXAMPLES[model].map((w) => (
                <button key={w} type="button" className={`example-chip ${selectedWord === w ? 'on' : ''}`} onClick={() => selectWord(w)}>
                  {w}
                </button>
              ))}
            </div>

            <div className="side-result">
              <div className="side-result-head">
                <div>
                  <span className="eyebrow">{MODEL_LABEL[model]} 近邻 · 余弦相似度</span>
                  <h3>「{neighborWord}」</h3>
                </div>
                {model === 'lsa' && <Tag tone="teal">k = 12</Tag>}
              </div>
              {!selectedOnMap && space && !neighborsError && (
                <p className="inline-notice notice-soft">「{neighborWord}」不在当前二维地图展示的词里，但近邻仍然可以查询。</p>
              )}
              {neighborsError && <ErrorNote message={neighborsError} />}
              {neighborsLoading && !neighbors.length && !neighborsError && <Loading label="正在计算近邻…" />}
              {!neighborsLoading && !neighborsError && neighbors.length === 0 && (
                <p className="muted-text">暂时没有近邻结果。</p>
              )}
              {neighbors.length > 0 && (
                <div className={`side-neighbors ${neighborsLoading ? 'is-refreshing' : ''}`}>
                  {neighbors.map((n, i) => (
                    <button key={n.word} type="button" className="side-neighbor" onClick={() => selectWord(n.word)} title="点击切换到这个词">
                      <span className="side-neighbor-rank">{i + 1}</span>
                      <span className="side-neighbor-word">{n.word}</span>
                      <span className="side-neighbor-track">
                        <i style={{ width: `${Math.max(4, Math.min(100, Math.max(0, n.score) * 100))}%` }} />
                      </span>
                      <span className="side-neighbor-score">{n.score.toFixed(3)}</span>
                    </button>
                  ))}
                  <p className="panel-footnote">
                    {model === 'lsa'
                      ? 'LSA 用前 12 个潜在维度计算词向量的余弦相似度。'
                      : `CBOW / Skip-Gram 的向量是 128 维；近邻在全部 ${formatInt(meta?.models?.[model]?.vocab_size ?? 4183)} 个词里搜索，不只限于地图上的点。`}
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      </Panel>

      <Panel
        eyebrow="跨模型对比"
        title="同一对词，三种静态表示各打多少分？"
        hint="输入任意两个词，并排看 LSA、CBOW、Skip-Gram 的余弦相似度与各自近邻；不在词表里的词会明确标出。"
      >
        <form
          className="compare-form"
          onSubmit={(e) => {
            e.preventDefault()
            applyCompare(compA, compB)
          }}
        >
          <div className="compare-inputs">
            <input
              className="text-input text-input-single"
              value={compA}
              onChange={(e) => setCompA(e.target.value)}
              placeholder="词语 A"
              maxLength={12}
              aria-label="词语 A"
            />
            <span className="compare-vs">
              <ArrowLeftRight size={15} />
            </span>
            <input
              className="text-input text-input-single"
              value={compB}
              onChange={(e) => setCompB(e.target.value)}
              placeholder="词语 B"
              maxLength={12}
              aria-label="词语 B"
            />
            <button type="submit" className="btn btn-primary">
              对比 <ArrowRight size={14} />
            </button>
          </div>
          <div className="chip-row chip-row-tight">
            <span className="control-label">试试</span>
            {COMPARE_EXAMPLES.map(([a, b]) => (
              <button
                key={`${a}-${b}`}
                type="button"
                className={`example-chip ${compApplied.a === a && compApplied.b === b ? 'on' : ''}`}
                onClick={() => applyCompare(a, b)}
              >
                {a} ↔ {b}
              </button>
            ))}
          </div>
        </form>

        {compError && <ErrorNote message={compError} />}
        {compLoading && !compResult && <Loading label="正在比较三个模型…" />}
        {compResult && (
          <div className={`compare-grid ${compLoading ? 'is-refreshing' : ''}`}>
            {(['lsa', 'cbow', 'sg'] as ModelKey[]).map((m) => {
              const row = compResult.models[m]
              const sim = row?.similarity
              return (
                <div className={`compare-card compare-${m}`} key={m}>
                  <div className="compare-card-head">
                    <div>
                      <span className="eyebrow">{MODEL_LABEL[m]}</span>
                      <h4>
                        「{compResult.word_a}」与「{compResult.word_b}」
                      </h4>
                    </div>
                    {row?.available ? (
                      <div className="compare-score">
                        <b>{sim === null || sim === undefined ? '—' : sim.toFixed(4)}</b>
                        <span>余弦相似度</span>
                      </div>
                    ) : (
                      <Tag tone="slate">无法计算</Tag>
                    )}
                  </div>
                  {row?.available ? (
                    <>
                      <div className="compare-bar">
                        <i style={{ width: `${Math.max(2, Math.min(100, Math.max(0, sim ?? 0) * 100))}%` }} />
                      </div>
                      <div className="compare-neighbors">
                        <span className="compare-neighbors-title">和「{compResult.word_a}」最接近：</span>
                        <div className="chip-wrap">
                          {row.neighbors_a.slice(0, 5).map((n) => (
                            <span key={n.word} className="neighbor-chip">
                              {n.word} <em>{n.score.toFixed(2)}</em>
                            </span>
                          ))}
                        </div>
                      </div>
                      {m === 'lsa' && <p className="compare-hint">k = {row.k ?? 12} 个潜在维度；词表只含语料最高频的 100 个实词。</p>}
                      {m !== 'lsa' && <p className="compare-hint">128 维词向量；近邻来自全部 4,183 个词。</p>}
                    </>
                  ) : (
                    <p className="compare-unavailable">{row?.reason || '这个词不在该模型的词表里。'}</p>
                  )}
                </div>
              )
            })}
          </div>
        )}
        <p className="panel-footnote">
          相似度是在各自模型的空间里独立计算的，数值不能跨模型直接比较“谁更对”；但它们对同一对词的相对判断可以互相印证。想要动态词向量，请回到第 06 站看 BERT。
        </p>
      </Panel>

      <div className="model-profiles">
        <div className="model-profile">
          <span className="eyebrow">模型档案 · 01</span>
          <h3>CBOW</h3>
          <p>上下文平均 → 预测中心词；训练快，对高频词更稳定。</p>
          <div className="profile-facts">
            <span>
              <b>{formatInt(meta?.models?.cbow?.vocab_size ?? 4183)}</b> 词表
            </span>
            <span>
              <b>{cbowMeta?.dim ?? 128}</b> 维
            </span>
            <span>
              窗口 <b>{cbowMeta?.window ?? 3}</b> · 负采样 <b>{cbowMeta?.negatives ?? 5}</b>
            </span>
            <span>
              <b>{cbowMeta?.epochs ?? 25}</b> 轮 · 末轮损失 <b>{format3(cbowMeta?.final_loss ?? 0.1372, 4)}</b>
            </span>
          </div>
        </div>
        <div className="model-profile">
          <span className="eyebrow">模型档案 · 02</span>
          <h3>Skip-Gram</h3>
          <p>中心词 → 逐个预测上下文词；样本更多，低频词训练更充分。</p>
          <div className="profile-facts">
            <span>
              <b>{formatInt(meta?.models?.sg?.vocab_size ?? 4183)}</b> 词表
            </span>
            <span>
              <b>{sgMeta?.dim ?? 128}</b> 维
            </span>
            <span>
              窗口 <b>{sgMeta?.window ?? 3}</b> · 负采样 <b>{sgMeta?.negatives ?? 5}</b>
            </span>
            <span>
              <b>{sgMeta?.epochs ?? 12}</b> 轮 · 末轮损失 <b>{format3(sgMeta?.final_loss ?? 0.2938, 4)}</b>
            </span>
          </div>
        </div>
        <div className="model-profile">
          <span className="eyebrow">模型档案 · 03</span>
          <h3>LSA</h3>
          <p>词-文档 TF-IDF 矩阵做 SVD 分解，取潜在语义坐标；一个词仍只有一个固定向量。</p>
          <div className="profile-facts">
            <span>
              <b>{lsaInfo?.n_terms ?? 100}</b> 词 × <b>{lsaInfo?.n_docs ?? 80}</b> 文档
            </span>
            <span>TF-IDF + SVD</span>
            <span>地图取前 2 个潜在维度</span>
          </div>
        </div>
        <div className="model-profile model-profile-note">
          <span className="eyebrow">动态对照 · BERT</span>
          <h3>不在这张地图上，但值得记住</h3>
          <p>BERT 的向量取决于整句话的上下文，同一个词在不同句子里不一样，所以它没有“一个词一个固定近邻”的查表方式。去第 06 站直接比较句子。</p>
        </div>
      </div>
    </div>
  )
}
