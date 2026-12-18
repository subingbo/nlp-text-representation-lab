import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Info, Play, Sparkles } from 'lucide-react'
import { apiGet, apiPost, errorMessage } from '../../api'
import type { BertAnalysis, BertPresetCase, BertPresets, BertStatus } from '../../types'
import { LabColumns } from '../../components/LabColumns'
import { EChart, ErrorNote, ExportButton, Formula, Loading, Panel, Segmented, SideNote, Tag, type EChartHandle } from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'

const LIVE_EXAMPLES = [
  {
    label: '苹果 · 歧义',
    target: '苹果',
    a: '我今天在超市买了一个很甜的苹果。',
    b: '我刚买了一部新款苹果手机。',
  },
  {
    label: '阳光 · 歧义',
    target: '阳光',
    a: '他是个很阳光的男孩，谁见了都喜欢。',
    b: '今天的阳光非常刺眼，我睁不开眼。',
  },
  {
    label: '花 · 歧义',
    target: '花',
    a: '公园里的花开了，特别香。',
    b: '他昨天花了两千块买球鞋。',
  },
  {
    label: '苹果 · 同义对照',
    target: '苹果',
    a: '我今天在超市买了一个很甜的苹果。',
    b: '这个苹果是红富士，吃起来特别脆。',
  },
  {
    label: '阳光 · 同义对照',
    target: '阳光',
    a: '今天的阳光非常刺眼，我睁不开眼。',
    b: '正午的阳光晒得地面发烫。',
  },
]

function Highlighted({ text, word }: { text: string; word: string }) {
  const idx = text.indexOf(word)
  if (idx < 0) return <>{text}</>
  return (
    <>
      {text.slice(0, idx)}
      <mark className="hl-word">{word}</mark>
      {text.slice(idx + word.length)}
    </>
  )
}

function layerOption(layersA: { layer: number; cosine: number }[], layersB: { layer: number; cosine: number }[], nameA = '歧义句对', nameB = '同义对照') {
  const xs = layersA.map((l) => l.layer)
  const mk = (arr: { cosine: number }[], name: string, color: string) => ({
    name,
    type: 'line',
    data: arr.map((l) => l.cosine),
    smooth: false,
    symbol: 'circle',
    symbolSize: 6,
    lineStyle: { color, width: 2.2 },
    itemStyle: { color, borderColor: '#FFFFFF', borderWidth: 1.2 },
    endLabel: {
      show: true,
      formatter: (p: any) => Number(p.value).toFixed(3),
      color,
      fontSize: 11,
      fontFamily: FONT_NUM,
      fontWeight: 700,
      distance: 6,
    },
  })
  return {
    animationDuration: 500,
    grid: { left: 10, right: 52, top: 34, bottom: 28, containLabel: true },
    legend: {
      top: 0,
      left: 0,
      itemWidth: 14,
      itemHeight: 8,
      textStyle: { color: COLORS.inkSoft, fontSize: 11.5, fontFamily: FONT_BODY },
      data: [nameA, nameB],
    },
    tooltip: {
      ...tooltipBase,
      trigger: 'axis',
      formatter: (params: any[]) => {
        const i = params[0].dataIndex
        return `第 <b>${xs[i]}</b> 层<br/>${params
          .map((p: any) => `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${p.color};margin-right:6px"></span>${p.seriesName}：<b>${Number(p.value).toFixed(4)}</b>`)
          .join('<br/>')}`
      },
    },
    xAxis: {
      type: 'category',
      data: xs.map((n) => `第${n}层`),
      boundaryGap: false,
      axisLine: { lineStyle: { color: COLORS.lineStrong } },
      axisTick: { show: false },
      axisLabel: { color: COLORS.muted, fontSize: 10.5, fontFamily: FONT_BODY, interval: 1 },
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: 1,
      interval: 0.2,
      name: '余弦相似度',
      nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY, padding: [0, 0, 0, 6] },
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM, formatter: (v: number) => v.toFixed(1) },
      splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
    },
    series: [mk(layersA, nameA, COLORS.rose), mk(layersB, nameB, COLORS.teal)],
  }
}

function similarityRow(label: string, sub: string, value: number, tone: 'slate' | 'rose' | 'teal') {
  return (
    <div className="sim-row">
      <div className="sim-row-label">
        <b>{label}</b>
        <span>{sub}</span>
      </div>
      <div className="sim-row-track">
        <i className={`sim-fill sim-${tone}`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </div>
      <div className={`sim-row-value text-${tone}`}>{value.toFixed(4)}</div>
    </div>
  )
}

function VectorPreview({ analysis }: { analysis: BertAnalysis }) {
  const a = analysis.vector_preview_a
  const b = analysis.vector_preview_b
  const maxAbs = Math.max(1e-6, ...a.map(Math.abs), ...b.map(Math.abs))
  const cells = (arr: number[], label: string, norm: number) => (
    <div className="vec-row">
      <div className="vec-row-label">
        <b>{label}</b>
        <span>L2 范数 {norm.toFixed(2)}</span>
      </div>
      <div className="vec-cells">
        {arr.map((v, i) => {
          const intensity = Math.min(1, Math.abs(v) / maxAbs)
          const bg =
            v >= 0
              ? `rgba(14, 111, 100, ${0.08 + intensity * 0.82})`
              : `rgba(184, 74, 94, ${0.08 + intensity * 0.82})`
          return (
            <span key={i} style={{ background: bg, color: intensity > 0.52 ? '#FFFFFF' : COLORS.ink }} title={`第 ${i + 1} 维：${v.toFixed(4)}`}>
              {v.toFixed(1)}
            </span>
          )
        })}
      </div>
    </div>
  )
  return (
    <div className="vec-preview">
      <div className="subhead">
        <span>两个上下文向量的前 24 维（共 {analysis.dim} 维）</span>
        <span className="subhead-count">青绿 = 正值 · 玫红 = 负值 · 颜色越深绝对值越大</span>
      </div>
      {cells(a, '向量 A', analysis.norm_a)}
      {cells(b, '向量 B', analysis.norm_b)}
    </div>
  )
}

export function BertLab() {
  const [mode, setMode] = useState<'preset' | 'live'>('preset')
  const [presets, setPresets] = useState<BertPresets | null>(null)
  const [presetsError, setPresetsError] = useState<string | null>(null)
  const [presetsLoading, setPresetsLoading] = useState(true)
  const [presetIdx, setPresetIdx] = useState(0)
  const [status, setStatus] = useState<BertStatus | null>(null)
  const [sentA, setSentA] = useState(LIVE_EXAMPLES[0].a)
  const [sentB, setSentB] = useState(LIVE_EXAMPLES[0].b)
  const [target, setTarget] = useState(LIVE_EXAMPLES[0].target)
  const [liveResult, setLiveResult] = useState<BertAnalysis | null>(null)
  const [liveLoading, setLiveLoading] = useState(false)
  const [liveError, setLiveError] = useState<string | null>(null)
  const [liveExampleIdx, setLiveExampleIdx] = useState(0)
  const presetChartRef = useRef<EChartHandle>(null)
  const liveChartRef = useRef<EChartHandle>(null)
  const liveSeq = useRef(0)

  const loadPresets = useCallback(() => {
    setPresetsLoading(true)
    setPresetsError(null)
    apiGet<BertPresets>('/bert/presets')
      .then((res) => {
        setPresets(res)
        setPresetIdx(0)
        setPresetsLoading(false)
      })
      .catch((err) => {
        setPresetsError(errorMessage(err))
        setPresetsLoading(false)
      })
  }, [])

  useEffect(() => {
    loadPresets()
  }, [loadPresets])

  useEffect(() => {
    let cancelled = false
    const tick = () => {
      apiGet<BertStatus>('/bert/status')
        .then((s) => {
          if (!cancelled) setStatus(s)
        })
        .catch(() => undefined)
    }
    tick()
    const timer = window.setInterval(tick, 3000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [])

  const preset = presets?.cases?.[presetIdx] as (BertPresetCase & { live_amb?: BertAnalysis; live_same?: BertAnalysis }) | undefined

  const analyzeLive = async () => {
    const seq = ++liveSeq.current
    const a = sentA.trim()
    const b = sentB.trim()
    const w = target.trim()
    if (!a || !b || !w) {
      setLiveError('请填写句子 A、句子 B 和目标词')
      return
    }
    if (!a.includes(w)) {
      setLiveError(`目标词「${w}」没有出现在句子 A 中`)
      return
    }
    if (!b.includes(w)) {
      setLiveError(`目标词「${w}」没有出现在句子 B 中`)
      return
    }
    setLiveLoading(true)
    setLiveError(null)
    try {
      const res = await apiPost<BertAnalysis>('/bert/analyze', {
        sentence_a: a,
        sentence_b: b,
        target: w,
      })
      if (seq === liveSeq.current) {
        setLiveResult(res)
        setLiveLoading(false)
        // 刷新状态（首次加载后变为 ready）
        apiGet<BertStatus>('/bert/status').then(setStatus).catch(() => undefined)
      }
    } catch (err) {
      if (seq === liveSeq.current) {
        setLiveResult(null)
        setLiveError(errorMessage(err))
        setLiveLoading(false)
      }
    }
  }

  const chooseLiveExample = (idx: number) => {
    const ex = LIVE_EXAMPLES[idx]
    setLiveExampleIdx(idx)
    setSentA(ex.a)
    setSentB(ex.b)
    setTarget(ex.target)
    setLiveError(null)
  }

  const presetLayerOpt = useMemo(() => {
    if (!preset?.live_amb || !preset?.live_same) return null
    return layerOption(preset.live_amb.layer_cosine, preset.live_same.layer_cosine, `${preset.senseA} / ${preset.senseB}（歧义句对）`, '同义对照句')
  }, [preset])

  // 实时模式只画一条线，显式用单序列 option（避免出现重复图例）
  const liveLayerSingleOpt = useMemo(() => {
    if (!liveResult) return null
    const xs = liveResult.layer_cosine.map((l) => l.layer)
    return {
      animationDuration: 480,
      grid: { left: 10, right: 52, top: 26, bottom: 28, containLabel: true },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        formatter: (params: any[]) => `第 <b>${params[0].dataIndex + 1}</b> 层<br/>余弦相似度：<b>${Number(params[0].value).toFixed(4)}</b>`,
      },
      xAxis: {
        type: 'category',
        data: xs.map((n) => `第${n}层`),
        boundaryGap: false,
        axisLine: { lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 10.5, fontFamily: FONT_BODY, interval: 1 },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 1,
        interval: 0.2,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM, formatter: (v: number) => v.toFixed(1) },
        splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
      },
      series: [
        {
          name: '相似度',
          type: 'line',
          data: liveResult.layer_cosine.map((l) => l.cosine),
          smooth: false,
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: { color: COLORS.teal, width: 2.2 },
          itemStyle: { color: COLORS.teal, borderColor: '#fff', borderWidth: 1.2 },
          areaStyle: { color: 'rgba(14,111,100,0.07)' },
          endLabel: {
            show: true,
            formatter: (p: any) => Number(p.value).toFixed(3),
            color: COLORS.teal,
            fontSize: 11,
            fontFamily: FONT_NUM,
            fontWeight: 700,
          },
        },
      ],
    }
  }, [liveResult])

  const statusTone = status?.ready ? 'teal' : status?.state === 'error' ? 'rose' : status?.state === 'loading' ? 'amber' : 'slate'
  const statusText = status?.ready
    ? `模型已就绪 · ${status.device === 'cuda' ? 'GPU' : 'CPU'}`
    : status?.state === 'loading'
      ? '模型加载中…'
      : status?.state === 'error'
        ? '模型加载失败（预置实验仍可用）'
        : '首次调用时自动加载模型'

  const baselineFirst = preset ? (preset.baseline_with === 'sentB' ? preset.sentB : preset.sentA) : ''
  const baselineSecond = preset ? preset.sentA2 : ''

  return (
    <LabColumns
      notes={
        <SideNote
          eyebrow="讲解卡 · 06"
          title="从“一个词一行”到“一个词一处向量”"
          footer={<span>注意：相似度不是“同义/不同义”的分类概率。要看语义是否真的变化，最好配一句同义对照句，或换目标词做对照。</span>}
        >
          <p>
            CBOW / Skip-Gram 的词向量是查表：同一个词无论出现在哪句话里，都取到<b>同一行参数</b>，所以静态向量的相似度恒为 1。BERT 先把整句话编码，再在每个位置输出<b>随上下文变化的向量</b>。
          </p>
          <Formula label="余弦相似度">cos(a, b) = (a · b) / (‖a‖ ‖b‖)</Formula>
          <ul className="note-list">
            <li>
              <b>模型</b>：bert-base-chinese，12 层 Transformer，隐藏维度 768。
            </li>
            <li>
              <b>取向量</b>：取最后 4 层（第 9–12 层）隐藏状态在目标词对应 token 上的均值，再做 L2 无关的余弦比较。
            </li>
            <li>
              <b>同义对照</b>：同一义项的两句话，相似度仍在 0.92 以上；跨义项则明显下降。这说明下降来自语义变化，而不是“句子不同”。
            </li>
            <li>
              <b>逐层曲线</b>：前几层更偏字面与句法，越往后上下文信息融合得越多，跨义项的相似度往往在深层下降得更明显。
            </li>
          </ul>
          <p className="note-quiet">
            局限：BERT 的上下文向量还会受句子结构、搭配和模型自身偏置影响，余弦值没有绝对的“同义阈值”。三组预置实验的数值来自本地真实运行，与原始资料一致。
          </p>
        </SideNote>
      }
    >
      <Panel
        eyebrow="一词多义实验室"
        title="同一个词，换了句子，向量还是同一个吗？"
        hint="预置实验来自本地 BERT 的真实运行结果；切到“实时输入”，可以现场计算任意两句里同一个词的上下文相似度。"
        action={
          <Segmented
            size="sm"
            ariaLabel="BERT 实验模式"
            value={mode}
            onChange={setMode}
            options={[
              { value: 'preset', label: '预置多义实验' },
              { value: 'live', label: '实时输入两句话' },
            ]}
          />
        }
      >
        {mode === 'preset' && (
          <>
            {presetsLoading && <Loading label="正在读取预置实验结果…" />}
            {presetsError && <ErrorNote message={presetsError} onRetry={loadPresets} />}
            {preset && presets && (
              <>
                <div className="preset-chips">
                  {presets.cases.map((c, i) => (
                    <button
                      key={c.word}
                      type="button"
                      className={`bert-case-chip ${presetIdx === i ? 'on' : ''}`}
                      onClick={() => setPresetIdx(i)}
                    >
                      <b>{c.word}</b>
                      <span>
                        {c.senseA} ↔ {c.senseB}
                      </span>
                    </button>
                  ))}
                </div>

                <div className="sentence-cards">
                  <div className="sentence-card">
                    <div className="sentence-card-head">
                      <span className="sentence-tag">句子 A</span>
                      <Tag tone="amber">{preset.senseA}</Tag>
                    </div>
                    <p>
                      <Highlighted text={preset.sentA} word={preset.word} />
                    </p>
                  </div>
                  <div className="sentence-card">
                    <div className="sentence-card-head">
                      <span className="sentence-tag">句子 B</span>
                      <Tag tone="amber">{preset.senseB}</Tag>
                    </div>
                    <p>
                      <Highlighted text={preset.sentB} word={preset.word} />
                    </p>
                  </div>
                </div>

                <div className="baseline-card">
                  <div className="baseline-head">
                    <span className="sentence-tag">
                      <Sparkles size={13} /> 同义对照句（同一义项）
                    </span>
                    <span className="control-hint">用来证明：BERT 并不是“随便两句都低”</span>
                  </div>
                  <div className="baseline-sentences">
                    <p>
                      <em>对照 1</em>
                      <Highlighted text={baselineFirst} word={preset.word} />
                    </p>
                    <p>
                      <em>对照 2</em>
                      <Highlighted text={baselineSecond} word={preset.word} />
                    </p>
                  </div>
                </div>

                <div className="sim-panel">
                  <div className="sim-bars">
                    <div className="subhead">
                      <span>「{preset.word}」在三种情况下的余弦相似度</span>
                      <span className="subhead-count">0（完全不同）— 1（完全相同方向）</span>
                    </div>
                    {similarityRow('静态词向量', 'CBOW / Skip-Gram：同一个词永远同一行参数', 1.0, 'slate')}
                    {similarityRow('BERT · 跨义项（句子 A ↔ B）', `预置结果 ${preset.cos_amb.toFixed(4)}`, preset.cos_amb, 'rose')}
                    {similarityRow('BERT · 同义对照', `预置结果 ${preset.cos_same.toFixed(4)}`, preset.cos_same, 'teal')}
                    <p className="sim-verdict">
                      静态向量看不出词义已经改变，永远是 <b>1.0000</b>；BERT 在跨义项时降到{' '}
                      <b className="text-rose">{preset.cos_amb.toFixed(4)}</b>，而同义对照句仍有{' '}
                      <b className="text-teal">{preset.cos_same.toFixed(4)}</b>，高出{' '}
                      <b>{preset.gap.toFixed(4)}</b>。差距来自词义变化，而不是句子不同。
                    </p>
                  </div>
                  {presetLayerOpt && preset.live_amb && preset.live_same && (
                    <div className="chart-card">
                      <div className="chart-card-head">
                        <span>逐层余弦相似度（第 1–12 层）</span>
                        <ExportButton onClick={() => presetChartRef.current?.exportPng(`${preset.word}的BERT逐层相似度`)} />
                      </div>
                      <EChart ref={presetChartRef} option={presetLayerOpt} height={280} />
                      <p className="panel-footnote">
                        {preset.live_amb.layers_used} 得到上面的 {preset.cos_amb.toFixed(4)} / {preset.cos_same.toFixed(4)}。逐层曲线由本地 BERT 实时计算得到。
                      </p>
                    </div>
                  )}
                </div>
              </>
            )}
          </>
        )}

        {mode === 'live' && (
          <>
            <div className="live-form">
              <div className="live-form-head">
                <div className="chip-row chip-row-tight">
                  <span className="control-label">填入示例</span>
                  {LIVE_EXAMPLES.map((ex, i) => (
                    <button
                      key={ex.label}
                      type="button"
                      className={`example-chip ${liveExampleIdx === i && sentA === ex.a && sentB === ex.b ? 'on' : ''}`}
                      onClick={() => chooseLiveExample(i)}
                    >
                      {ex.label}
                    </button>
                  ))}
                </div>
                <Tag tone={statusTone === 'amber' ? 'amber' : statusTone === 'rose' ? 'rose' : statusTone === 'teal' ? 'teal' : 'slate'}>
                  <span className={`status-dot ${status?.ready ? 'ready' : ''}`} /> {statusText}
                </Tag>
              </div>
              <div className="live-inputs">
                <div className="live-input-col">
                  <label htmlFor="bert-a">
                    句子 A <span>包含目标词</span>
                  </label>
                  <textarea
                    id="bert-a"
                    className="text-input"
                    rows={3}
                    value={sentA}
                    maxLength={220}
                    onChange={(e) => {
                      setSentA(e.target.value)
                      setLiveExampleIdx(-1)
                    }}
                    placeholder="输入第一句，例如：我今天在超市买了一个很甜的苹果。"
                  />
                </div>
                <div className="live-input-col">
                  <label htmlFor="bert-b">
                    句子 B <span>包含同一个目标词</span>
                  </label>
                  <textarea
                    id="bert-b"
                    className="text-input"
                    rows={3}
                    value={sentB}
                    maxLength={220}
                    onChange={(e) => {
                      setSentB(e.target.value)
                      setLiveExampleIdx(-1)
                    }}
                    placeholder="输入第二句，例如：我刚买了一部新款苹果手机。"
                  />
                </div>
              </div>
              <div className="live-target-row">
                <div className="live-target-input">
                  <label htmlFor="bert-target">目标词</label>
                  <input
                    id="bert-target"
                    className="text-input text-input-single"
                    value={target}
                    maxLength={24}
                    onChange={(e) => setTarget(e.target.value)}
                    placeholder="例如：苹果"
                  />
                </div>
                <button type="button" className="btn btn-primary btn-lg" onClick={analyzeLive} disabled={liveLoading}>
                  <Play size={15} fill="currentColor" /> {liveLoading ? '正在计算…' : '计算 BERT 相似度'}
                </button>
                <span className="control-hint">
                  模型：{status?.model ?? 'bert-base-chinese'} · 本地推理不联网（首次加载需要十几秒）
                </span>
              </div>
            </div>

            {liveError && <ErrorNote message={liveError} />}
            {liveLoading && <Loading label="BERT 正在读取两个句子的上下文（首次加载模型可能要十几秒）…" />}

            {liveResult && (
              <div className={`live-result ${liveLoading ? 'is-refreshing' : ''}`}>
                <div className="live-verdict">
                  <div className="live-verdict-left">
                    <span className="eyebrow">实时结果 · 「{liveResult.target}」</span>
                    <div className="live-cos-line">
                      <b>{liveResult.cosine.toFixed(4)}</b>
                      <span>BERT 余弦相似度</span>
                    </div>
                    <p>
                      同一对句子里的「{liveResult.target}」：静态向量对照为 <b>1.0000</b>；BERT 上下文向量相似度为{' '}
                      <b className="text-teal">{liveResult.cosine.toFixed(4)}</b>，变化量 1 − cos ={' '}
                      <b>{liveResult.gap.toFixed(4)}</b>。
                    </p>
                  </div>
                  <div className="live-bars">
                    {similarityRow('静态向量', '同一个词 = 同一向量', 1.0, 'slate')}
                    {similarityRow('BERT 上下文', liveResult.layers_used, liveResult.cosine, 'teal')}
                  </div>
                </div>

                <div className="sentence-cards token-cards">
                  <div className="sentence-card">
                    <div className="sentence-card-head">
                      <span className="sentence-tag">句子 A · BERT 分词</span>
                      <span className="control-hint">目标词 → {liveResult.target_tokens_a.join(' + ')}</span>
                    </div>
                    <div className="token-row bert-tokens">
                      {liveResult.tokens_a.map((t, i) => (
                        <span key={i} className={`bert-token ${t.is_target ? 'is-target' : ''} ${/^\[/.test(t.token) ? 'is-special' : ''}`}>
                          {t.token}
                        </span>
                      ))}
                    </div>
                    <p className="bert-original">
                      <Highlighted text={liveResult.sentence_a} word={liveResult.target} />
                    </p>
                  </div>
                  <div className="sentence-card">
                    <div className="sentence-card-head">
                      <span className="sentence-tag">句子 B · BERT 分词</span>
                      <span className="control-hint">目标词 → {liveResult.target_tokens_b.join(' + ')}</span>
                    </div>
                    <div className="token-row bert-tokens">
                      {liveResult.tokens_b.map((t, i) => (
                        <span key={i} className={`bert-token ${t.is_target ? 'is-target' : ''} ${/^\[/.test(t.token) ? 'is-special' : ''}`}>
                          {t.token}
                        </span>
                      ))}
                    </div>
                    <p className="bert-original">
                      <Highlighted text={liveResult.sentence_b} word={liveResult.target} />
                    </p>
                  </div>
                </div>

                <div className="live-charts">
                  <div className="chart-card">
                    <div className="chart-card-head">
                      <span>逐层余弦相似度：上下文在哪一层开始“分叉”？</span>
                      <ExportButton onClick={() => liveChartRef.current?.exportPng('BERT逐层相似度')} />
                    </div>
                    <EChart ref={liveChartRef} option={liveLayerSingleOpt} height={272} />
                    <p className="panel-footnote">最终数值取最后 4 层（第 9–12 层）的均值；前面的层只用于观察变化趋势。</p>
                  </div>
                  <div className="chart-card">
                    <div className="chart-card-head">
                      <span>上下文向量长什么样？</span>
                      <span className="control-hint mono">dim = {liveResult.dim}</span>
                    </div>
                    <VectorPreview analysis={liveResult} />
                    <p className="panel-footnote">
                      <Info size={14} /> 余弦相似度不是“同义概率”。请把它当作相对指标：换一句同义句作对照，或者换一个目标词再比较。
                    </p>
                  </div>
                </div>
                <p className="panel-footnote live-meta">
                  本次推理：{liveResult.model} · {liveResult.layers_used} · device: {liveResult.device}
                </p>
              </div>
            )}

            {!liveResult && !liveLoading && !liveError && (
              <div className="train-empty">
                <Sparkles size={18} />
                <div>
                  <strong>还没有计算</strong>
                  <p>先试默认的“苹果”歧义句对，再换成“苹果 · 同义对照”，对比两个相似度，就能看出 BERT 区分的到底是句子还是词义。</p>
                </div>
              </div>
            )}
          </>
        )}
      </Panel>
    </LabColumns>
  )
}
