import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, Grid3X3, RotateCcw, Search, Sparkles } from 'lucide-react'
import { apiPost, errorMessage, format3 } from '../../api'
import type { LsaPayload } from '../../types'
import { LabColumns } from '../../components/LabColumns'
import { EChart, ErrorNote, ExportButton, Formula, Loading, Panel, Segmented, SideNote, type EChartHandle } from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'

const CUSTOM_DEFAULT = `钱塘江大潮每年吸引很多游客观看。
潮水从远处奔来，声音像雷鸣一样响亮。
游客站在岸边看潮水，纷纷拍照留念。
春天的西湖桃红柳绿，游客划船游湖。
湖边的柳树发芽了，桃花开得正好。
春天的西湖吸引了许多游客拍照。`

type QueryType = 'term' | 'text'

interface QueryRow {
  word?: string
  score: number
  rank?: number
  title?: string
  preview?: string
  index?: number
  tokens?: number
}

interface QueryResult {
  query: string
  query_type: QueryType
  k: number
  results: QueryRow[]
  matched_tokens?: string[]
  unknown_tokens?: string[]
}

export function LsaLab() {
  const [source, setSource] = useState<'builtin' | 'custom'>('builtin')
  const [k, setK] = useState(12)
  const [docsText, setDocsText] = useState(CUSTOM_DEFAULT)
  const [appliedDocs, setAppliedDocs] = useState<string[] | null>(null)
  const [payload, setPayload] = useState<LsaPayload | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [reloadKey, setReloadKey] = useState(0)
  const [matrixView, setMatrixView] = useState<'tfidf' | 'raw'>('tfidf')
  const [selectedWord, setSelectedWord] = useState<string | null>(null)
  const [queryType, setQueryType] = useState<QueryType>('term')
  const [queryInput, setQueryInput] = useState('')
  const [submitted, setSubmitted] = useState<{ type: QueryType; query: string } | null>(null)
  const [queryResult, setQueryResult] = useState<QueryResult | null>(null)
  const [queryLoading, setQueryLoading] = useState(false)
  const [queryError, setQueryError] = useState<string | null>(null)
  const seqRef = useRef(0)
  const qSeqRef = useRef(0)
  const heatRef = useRef<EChartHandle>(null)
  const svdRef = useRef<EChartHandle>(null)
  const scatterRef = useRef<EChartHandle>(null)

  const docsForRequest = source === 'custom' ? appliedDocs : null

  // 总览请求（k / 语料变更时）
  useEffect(() => {
    const seq = ++seqRef.current
    setLoading(true)
    setError(null)
    apiPost<LsaPayload>('/lsa/overview', { k, docs: docsForRequest })
      .then((res) => {
        if (seq !== seqRef.current) return
        setPayload(res)
        setK(res.k)
        setLoading(false)
      })
      .catch((err) => {
        if (seq !== seqRef.current) return
        setError(errorMessage(err))
        setLoading(false)
      })
  }, [k, docsForRequest, reloadKey])

  const termsSig = payload ? payload.terms.join('|') : ''
  const coordsSig = payload ? `${payload.source}:${payload.n_docs}:${payload.total_tokens}` : ''

  // 词表变化时：自动选第一个词并发起一次词查询
  useEffect(() => {
    if (!payload) return
    const first = payload.terms[0]
    setSelectedWord(first)
    setQueryType('term')
    setQueryInput(first)
    setSubmitted({ type: 'term', query: first })
    // 只在当前矩阵的词表发生变化时重置
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [termsSig, coordsSig])

  // 查询请求（k 或查询变化时；调节 k 时自动刷新当前查询）
  useEffect(() => {
    if (!submitted) return
    const seq = ++qSeqRef.current
    setQueryLoading(true)
    setQueryError(null)
    apiPost<QueryResult>('/lsa/query', {
      k: payload?.k ?? 12,
      query_type: submitted.type,
      query: submitted.query,
      docs: source === 'custom' ? appliedDocs : null,
    })
      .then((res) => {
        if (seq !== qSeqRef.current) return
        setQueryResult(res)
        setQueryLoading(false)
      })
      .catch((err) => {
        if (seq !== qSeqRef.current) return
        setQueryResult(null)
        setQueryError(errorMessage(err))
        setQueryLoading(false)
      })
  }, [submitted, payload?.k, source, appliedDocs])

  const runTermQuery = useCallback((word: string) => {
    setSelectedWord(word)
    setQueryType('term')
    setQueryInput(word)
    setSubmitted({ type: 'term', query: word })
  }, [])

  const submitQuery = (type: QueryType, text: string) => {
    const clean = text.trim()
    if (!clean) {
      setQueryError('请输入要查询的词语或句子')
      return
    }
    if (type === 'term') setSelectedWord(clean)
    setQueryType(type)
    setSubmitted({ type, query: clean })
  }

  const switchSource = (next: 'builtin' | 'custom') => {
    if (next === source) return
    setSource(next)
    setQueryResult(null)
    setSubmitted(null)
    setSelectedWord(null)
    setQueryError(null)
    if (next === 'builtin') {
      setAppliedDocs(null)
      setK(12)
    } else {
      const lines = docsText.split('\n').map((x) => x.trim()).filter(Boolean)
      setAppliedDocs(lines.length ? lines : [''])
      setK(4)
    }
  }

  const rebuildCustom = () => {
    const lines = docsText.split('\n')
    setAppliedDocs([...lines])
    setQueryResult(null)
    setSubmitted(null)
    setSelectedWord(null)
    setQueryError(null)
  }

  const neighborWords = useMemo(() => {
    if (!queryResult || queryResult.query_type !== 'term') return new Set<string>()
    return new Set(queryResult.results.map((r) => r.word).filter(Boolean) as string[])
  }, [queryResult])

  // ------------------------------------------------------------ 图表 options
  const heatOption = useMemo(() => {
    if (!payload) return {}
    const mat = payload.matrix
    const terms = mat.terms
    const docs = mat.doc_titles
    const values = matrixView === 'tfidf' ? mat.tfidf : mat.raw
    const flat: number[] = []
    const data: any[] = []
    for (let r = 0; r < terms.length; r++) {
      for (let c = 0; c < docs.length; c++) {
        const v = values[r][c]
        flat.push(v)
        data.push({ value: [c, r, v], term: terms[r], doc: docs[c] })
      }
    }
    const maxVal = Math.max(...flat, matrixView === 'tfidf' ? 0.1 : 1)
    return {
      animationDuration: 360,
      grid: { left: 10, right: 18, top: 10, bottom: matrixView === 'tfidf' ? 44 : 30, containLabel: true },
      tooltip: {
        ...tooltipBase,
        formatter: (p: any) =>
          `<b>${p.data.term}</b> × ${p.data.doc}<br/>${matrixView === 'tfidf' ? 'TF-IDF 权重' : '原始出现次数'}：<b>${matrixView === 'tfidf' ? p.value[2].toFixed(4) : p.value[2]}</b>`,
      },
      xAxis: {
        type: 'category',
        data: docs,
        splitArea: { show: false },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY, interval: 0 },
      },
      yAxis: {
        type: 'category',
        inverse: true,
        data: terms,
        splitArea: { show: false },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12, fontFamily: FONT_BODY, margin: 10 },
      },
      visualMap: {
        min: 0,
        max: maxVal,
        calculable: false,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        itemWidth: 10,
        itemHeight: 110,
        text: [matrixView === 'tfidf' ? '高权重' : '出现多', matrixView === 'tfidf' ? '低' : '0'],
        textStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY },
        inRange: {
          color:
            matrixView === 'tfidf'
              ? ['#F4F7F2', '#D8ECE6', '#80B9AE', '#0E6F64']
              : ['#FAF8F2', '#F1DFC0', '#D9A85B', '#BF7A1F'],
        },
      },
      series: [
        {
          type: 'heatmap',
          data,
          label: {
            show: true,
            fontSize: 10.5,
            fontFamily: FONT_NUM,
            color: COLORS.ink,
            formatter: (p: any) => {
              const v = p.value[2]
              if (matrixView === 'tfidf') return v >= 0.1 ? v.toFixed(2) : ''
              return v > 0 ? String(v) : ''
            },
          },
          itemStyle: { borderColor: '#FFFFFF', borderWidth: 2, borderRadius: 4 },
          emphasis: { itemStyle: { borderColor: COLORS.ink, borderWidth: 1.5 } },
        },
      ],
    }
  }, [payload, matrixView])

  const svdOption = useMemo(() => {
    if (!payload) return {}
    const ks = payload.singular_values.map((_, i) => i + 1)
    const sv = payload.singular_values
    const cum = payload.cumulative_explained.map((v) => Number((v * 100).toFixed(2)))
    return {
      animationDuration: 400,
      grid: { left: 12, right: 36, top: 36, bottom: 44, containLabel: true },
      legend: {
        top: 0,
        right: 0,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: { color: COLORS.inkSoft, fontSize: 11.5, fontFamily: FONT_BODY },
        data: ['奇异值', '累计解释方差'],
      },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(23,35,31,0.04)' } },
        formatter: (params: any[]) => {
          const i = params[0].dataIndex
          return `第 <b>${i + 1}</b> 个潜在维度<br/>奇异值 σ：<b>${sv[i].toFixed(3)}</b><br/>单个解释方差：<b>${(payload.explained[i] * 100).toFixed(1)}%</b><br/>累计解释方差：<b>${(payload.cumulative_explained[i] * 100).toFixed(1)}%</b>`
        },
      },
      xAxis: {
        type: 'category',
        data: ks,
        name: '潜在维度',
        nameLocation: 'middle',
        nameGap: 24,
        nameTextStyle: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_BODY },
        axisLine: { lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM },
      },
      yAxis: [
        {
          type: 'value',
          name: '奇异值',
          nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY, padding: [0, 0, 0, 8] },
          axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM },
          splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
        },
        {
          type: 'value',
          min: 0,
          max: 100,
          axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM, formatter: '{value}%' },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: '奇异值',
          type: 'bar',
          barWidth: '48%',
          data: sv.map((v, i) => ({
            value: v,
            itemStyle: {
              color: i < payload.k ? COLORS.teal : '#C9D5CF',
              borderRadius: [5, 5, 0, 0],
            },
          })),
        },
        {
          name: '累计解释方差',
          type: 'line',
          yAxisIndex: 1,
          data: cum.map((v, i) => (i < payload.k ? v : null)),
          smooth: false,
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: { color: COLORS.amber, width: 2 },
          itemStyle: { color: COLORS.amber },
          connectNulls: false,
          z: 4,
        },
      ],
    }
  }, [payload])

  const scatterOption = useMemo(() => {
    if (!payload) return {}
    const labelCandidates = new Set(
      payload.coords
        .filter((c) => c.word.length >= 2)
        .slice(0, 18)
        .map((c) => c.word),
    )
    const data = payload.coords.map((c) => {
      const isSelected = c.word === selectedWord
      const isNeighbor = neighborWords.has(c.word)
      const showLabel = isSelected || isNeighbor || labelCandidates.has(c.word)
      return {
        name: c.word,
        word: c.word,
        value: [c.x, c.y],
        showLabel,
        isSelected,
        isNeighbor,
        itemStyle: {
          color: isSelected ? COLORS.amber : isNeighbor ? COLORS.teal : '#8FA39B',
          borderColor: isSelected ? '#FFFFFF' : 'transparent',
          borderWidth: isSelected ? 2 : 0,
          opacity: isSelected || isNeighbor ? 1 : 0.62,
          shadowBlur: isSelected ? 10 : 0,
          shadowColor: 'rgba(191,122,31,0.35)',
        },
        label: {
          show: showLabel,
          position: 'right',
          distance: 5,
          formatter: c.word,
          color: isSelected ? '#8A5510' : isNeighbor ? COLORS.tealDeep : COLORS.inkSoft,
          fontWeight: isSelected || isNeighbor ? 700 : 500,
          fontSize: isSelected ? 13 : 11.5,
          fontFamily: FONT_BODY,
        },
      }
    })
    return {
      animationDuration: 450,
      grid: { left: 18, right: 30, top: 22, bottom: 20, containLabel: true },
      tooltip: {
        ...tooltipBase,
        formatter: (p: any) =>
          `<b>${p.data.word}</b><br/>潜在坐标：(${p.value[0].toFixed(2)}, ${p.value[1].toFixed(2)})<br/><span style="opacity:.75">点击查询它的近邻</span>`,
      },
      xAxis: {
        type: 'value',
        name: '潜在维度 1',
        nameLocation: 'middle',
        nameGap: 22,
        nameTextStyle: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_BODY },
        axisLine: { show: true, lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 10.5, fontFamily: FONT_NUM },
        splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
        scale: true,
      },
      yAxis: {
        type: 'value',
        name: payload.k < 2 ? '潜在维度 2（k=1 时未启用）' : '潜在维度 2',
        nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY, align: 'left' },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 10.5, fontFamily: FONT_NUM },
        splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
        scale: true,
      },
      series: [
        {
          type: 'scatter',
          data,
          symbolSize: (_val: any, p: any) => (p.data.isSelected ? 15 : p.data.isNeighbor ? 11 : 7),
          labelLayout: { hideOverlap: true },
          emphasis: { scale: 1.25 },
          cursor: 'pointer',
        },
      ],
    }
  }, [payload, selectedWord, neighborWords])

  const onScatterClick = useCallback(
    (params: any) => {
      if (params?.data?.word) runTermQuery(params.data.word)
    },
    [runTermQuery],
  )

  const isLoading = loading
  const p = payload
  const busy = isLoading && Boolean(p)
  const customTerms = p?.terms ?? []

  return (
    <LabColumns
      notes={
        <SideNote
          eyebrow="讲解卡 · 03"
          title="LSA：让“同义”在矩阵里靠近"
          footer={<span>可以对比：LSA 用全局共现和 SVD 得到静态向量；后面的 CBOW / Skip-Gram 则用局部窗口直接学习向量。</span>}
        >
          <p>
            LSA（潜在语义分析）先把语料变成<b>词-文档矩阵</b>，再用 SVD 把它压到低维“潜在语义空间”。意思相近的词，即使没在同一篇文档里出现，也会共享相似的主题坐标。
          </p>
          <Formula label="矩阵分解">A ≈ Uₖ Σₖ Vₖᵀ</Formula>
          <ul className="note-list">
            <li>
              <b>A</b>：词 × 文档的 TF-IDF 权重矩阵；每篇文档先按列做 L2 归一化。
            </li>
            <li>
              <b>k</b>：保留前 k 个潜在维度。k 越大，重构误差越小、解释方差越高，但也会把噪声和偶然共现带回来。
            </li>
            <li>
              <b>词向量</b>：取 U 的第 i 行（前 k 列），词与词的相似度用余弦计算。
            </li>
            <li>
              <b>句子查询</b>：把查询句按同一词表和 IDF 变成 TF-IDF 向量，再折入潜在空间，与文档向量比较。
            </li>
          </ul>
          <p className="note-quiet">
            LSA 的局限：一个词仍然只有一个固定向量，无法区分一词多义；矩阵分解的计算量也随词表、文档数增长。这正是后面词向量与 BERT 要解决的问题。
          </p>
        </SideNote>
      }
    >
      <Panel
        eyebrow="第一步 · 构造词-文档矩阵"
        title="词在文档里出现多少次？"
        hint="默认使用《西游记》语料按顺序切出的 80 个片段；也可以切到“自定义文档”，每行写一篇文档。"
        action={
          <Segmented
            size="sm"
            ariaLabel="选择语料来源"
            value={source}
            onChange={switchSource}
            options={[
              { value: 'builtin', label: '西游记语料' },
              { value: 'custom', label: '自定义文档' },
            ]}
          />
        }
      >
        {source === 'custom' && (
          <div className="custom-box">
            <div className="custom-box-head">
              <div>
                <strong>每行 = 一篇文档</strong>
                <span>至少 3 行，建议 5–10 行；每行多写几个实词，系统会现场分词、算 TF-IDF 并做 SVD。</span>
              </div>
              <div className="custom-box-actions">
                <button type="button" className="btn btn-quiet btn-sm" onClick={() => setDocsText(CUSTOM_DEFAULT)}>
                  <RotateCcw size={14} /> 示例文档
                </button>
                <button type="button" className="btn btn-primary btn-sm" onClick={rebuildCustom} disabled={loading}>
                  <Sparkles size={14} /> 用这些文档重建
                </button>
              </div>
            </div>
            <textarea
              className="text-input"
              rows={6}
              value={docsText}
              onChange={(e) => setDocsText(e.target.value)}
              placeholder="每行写一篇文档……"
              maxLength={2400}
            />
          </div>
        )}

        {error && <ErrorNote message={error} onRetry={() => setReloadKey((x) => x + 1)} />}
        {!p && loading && <Loading label="正在构建矩阵并做 SVD 分解…" />}
        {p && (
          <div className={busy ? 'is-refreshing' : ''}>
            <div className="matrix-meta">
              <div className="inline-stats">
                <span>
                  <b>{p.n_terms}</b> 个词
                </span>
                <span>
                  <b>{p.n_docs}</b> 篇文档
                </span>
                <span>
                  共 <b>{p.total_tokens.toLocaleString('en-US')}</b> 个有效词元
                </span>
                <span>
                  矩阵秩 <b>{p.rank}</b>
                </span>
              </div>
              <Segmented
                size="sm"
                ariaLabel="矩阵取值"
                value={matrixView}
                onChange={setMatrixView}
                options={[
                  { value: 'tfidf', label: 'TF-IDF 权重' },
                  { value: 'raw', label: '原始计数' },
                ]}
              />
            </div>
            <div className="chart-card">
              <div className="chart-card-head">
                <span>矩阵局部：词表前 {p.matrix.terms.length} 个词 × {p.matrix.doc_titles.length} 篇文档</span>
                <ExportButton onClick={() => heatRef.current?.exportPng('LSA词文档矩阵')} />
              </div>
              <EChart ref={heatRef} option={heatOption} height={Math.max(260, p.matrix.terms.length * 30 + 70)} />
            </div>
            <p className="panel-footnote">{p.note}</p>
          </div>
        )}
      </Panel>

      {p && (
        <Panel
          eyebrow="第二步 · SVD 降维"
          title="保留多少潜在语义？拖动 k 试试"
          hint="柱子是奇异值 σ（越大越重要），折线是累计解释方差。k 表示只保留前 k 个维度。"
        >
          <div className={busy ? 'is-refreshing' : ''}>
            <div className="slider-row">
              <label htmlFor="lsa-k" className="control-label">
                保留维度 k
              </label>
              <div className="range-wrap range-wrap-k">
                <input
                  id="lsa-k"
                  type="range"
                  min={1}
                  max={p.k_max}
                  step={1}
                  value={Math.min(k, p.k_max)}
                  onChange={(e) => setK(Number(e.target.value))}
                  style={{ ['--fill' as any]: `${((Math.min(k, p.k_max) - 1) / Math.max(1, p.k_max - 1)) * 100}%` }}
                />
                <div className="range-ticks range-ticks-spread">
                  <span>1</span>
                  <span>{Math.ceil(p.k_max / 2)}</span>
                  <span>{p.k_max}</span>
                </div>
              </div>
              <span className="range-value">k = {p.k}</span>
            </div>

            <div className="grid-2 lsa-grid">
              <div className="chart-card">
                <div className="chart-card-head">
                  <span>奇异值与累计解释方差</span>
                  <ExportButton onClick={() => svdRef.current?.exportPng('LSA奇异值与解释方差')} />
                </div>
                <EChart ref={svdRef} option={svdOption} height={288} />
              </div>
              <div className="insight-card">
                <div className="eyebrow">当前 k = {p.k} 的效果</div>
                <div className="big-metric">
                  <b>{(p.explained_total * 100).toFixed(1)}%</b>
                  <span>累计解释方差</span>
                </div>
                <div className="insight-rows">
                  <div>
                    <span>重构相对误差</span>
                    <b>{p.reconstruction_error.toFixed(3)}</b>
                  </div>
                  <div>
                    <span>保留维度 / 最大维度</span>
                    <b>
                      {p.k} / {p.k_max}
                    </b>
                  </div>
                  <div>
                    <span>剩余未解释能量</span>
                    <b>{((1 - p.explained_total) * 100).toFixed(1)}%</b>
                  </div>
                </div>
                <div className="meter">
                  <i style={{ width: `${Math.max(2, p.explained_total * 100)}%` }} />
                </div>
                <p className="insight-text">
                  k 较小时，空间更紧凑，但只能保留最主要的主题；k 增大后，重构误差从{' '}
                  {format3(p.reconstruction_error)} 继续下降的空间越来越小，反而更容易把噪声带进来。
                </p>
              </div>
            </div>
          </div>
        </Panel>
      )}

      {p && (
        <Panel
          eyebrow="第三步 · 查询潜在语义"
          title="在地图上找近邻，或者输入一句话"
          hint="点击散点可以直接查询该词的近邻。颜色：琥珀色 = 当前词，青色 = 它的近邻。"
        >
          <div className={busy ? 'is-refreshing' : ''}>
            <div className="lsa-query-grid">
              <div className="chart-card">
                <div className="chart-card-head">
                  <span>
                    <Grid3X3 size={14} /> 词向量二维投影（前两个潜在维度）
                  </span>
                  <ExportButton onClick={() => scatterRef.current?.exportPng('LSA词向量二维投影')} />
                </div>
                <EChart ref={scatterRef} option={scatterOption} height={336} onEvents={{ click: onScatterClick }} />
                <p className="panel-footnote" style={{ marginTop: 2 }}>
                  二维图只展示前两个潜在维度；相似度与重构误差使用的是全部 k 个维度。
                </p>
              </div>

              <div className="query-panel">
                <div className="query-panel-head">
                  <Segmented
                    size="sm"
                    ariaLabel="查询类型"
                    value={queryType}
                    onChange={(t) => {
                      setQueryType(t)
                      if (t === 'term') setQueryInput(selectedWord ?? customTerms[0] ?? '')
                      else setQueryInput(source === 'builtin' ? '行者保护师父' : '')
                    }}
                    options={[
                      { value: 'term', label: <><Search size={13} /> 查词语</> as any },
                      { value: 'text', label: <><Search size={13} /> 查句子</> as any },
                    ]}
                  />
                  <span className="query-k-tag">使用前 k={p.k} 维</span>
                </div>
                <form
                  className="inline-form"
                  onSubmit={(e) => {
                    e.preventDefault()
                    submitQuery(queryType, queryInput)
                  }}
                >
                  <input
                    className="text-input text-input-single"
                    value={queryInput}
                    onChange={(e) => setQueryInput(e.target.value)}
                    placeholder={queryType === 'term' ? '输入 LSA 词表里的词' : '输入一句话，例如：行者保护师父'}
                    aria-label={queryType === 'term' ? '要查询的词语' : '要查询的句子'}
                  />
                  <button type="submit" className="btn btn-primary" disabled={queryLoading}>
                    查询 <ArrowRight size={14} />
                  </button>
                </form>
                <div className="chip-row chip-row-tight">
                  <span className="control-label">试这些</span>
                  {(queryType === 'term'
                    ? customTerms.filter((w) => w.length >= 2).slice(0, 4)
                    : source === 'builtin'
                      ? ['行者保护师父', '八戒与沙僧']
                      : []
                  ).map((ex) => (
                    <button
                      key={ex}
                      type="button"
                      className="example-chip"
                      onClick={() => {
                        setQueryInput(ex)
                        submitQuery(queryType, ex)
                      }}
                    >
                      {ex}
                    </button>
                  ))}
                  {queryType === 'text' && source === 'custom' && <span className="control-hint">输入包含上方词表中词语的句子即可</span>}
                </div>

                {queryError && <ErrorNote message={queryError} />}
                {queryLoading && !queryResult && <Loading label="正在查询潜在语义空间…" />}
                {queryResult && (
                  <div className={`query-results ${queryLoading ? 'is-refreshing' : ''}`}>
                    <div className="query-results-head">
                      <span>
                        查询：<b>{queryResult.query}</b>
                      </span>
                      <span className="control-hint">
                        当前使用 k = {queryResult.k}
                      </span>
                    </div>
                    {queryResult.query_type === 'text' && (
                      <div className="query-token-info">
                        {queryResult.matched_tokens?.length ? (
                          <span>
                            命中词表：
                            {queryResult.matched_tokens.map((t, i) => (
                              <em key={i} className="match-chip">
                                {t}
                              </em>
                            ))}
                          </span>
                        ) : null}
                        {queryResult.unknown_tokens?.length ? (
                          <span className="unknown-text">未在词表（被忽略）：{queryResult.unknown_tokens.join('、')}</span>
                        ) : null}
                      </div>
                    )}
                    {queryResult.results.length === 0 ? (
                      <p className="muted-text">没有找到结果。</p>
                    ) : (
                      <div className="result-list">
                        {queryResult.results.slice(0, 6).map((row, i) => {
                          const label = row.word ?? row.title ?? `#${(row.index ?? 0) + 1}`
                          const pct = Math.max(4, Math.min(100, Math.abs(row.score) * 100))
                          return (
                            <div className="result-item" key={`${label}-${i}`}>
                              {row.word ? (
                                <button type="button" className="result-label result-word-btn" onClick={() => runTermQuery(row.word as string)} title="点击查询这个词">
                                  <span className="result-rank">{i + 1}</span>
                                  {label}
                                </button>
                              ) : (
                                <div className="result-label">
                                  <span className="result-rank">{i + 1}</span>
                                  <span>
                                    <b>{label}</b>
                                    {row.preview && <em className="result-preview">{row.preview}</em>}
                                  </span>
                                </div>
                              )}
                              <div className="result-bar-row">
                                <span className="result-bar">
                                  <i style={{ width: `${pct}%` }} />
                                </span>
                                <span className="result-score">{row.score.toFixed(3)}</span>
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )}
                {queryType === 'text' && !queryResult && !queryLoading && !queryError && (
                  <p className="muted-text">输入一句包含词表词语的话，查看它最像语料里的哪篇文档。</p>
                )}
              </div>
            </div>
          </div>
        </Panel>
      )}
    </LabColumns>
  )
}
