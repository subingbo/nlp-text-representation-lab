import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, Pause, Play, RotateCcw, ScanLine } from 'lucide-react'
import { apiGet, apiPost, errorMessage } from '../../api'
import type { Meta, PreprocessResult, WindowResult } from '../../types'
import { LabColumns } from '../../components/LabColumns'
import { EChart, ErrorNote, ExportButton, Formula, Loading, Panel, SideNote, Tag, type EChartHandle } from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'

const FALLBACK_SAMPLES: string[][] = [
  ['那唐僧', '睡不著', '正', '沙僧', '讲', '行者', '哄', '八戒', '久', '回之事'],
  ['口中', '骂', '那泼物', '快', '送', '唐僧', '师父', '八戒', '师兄', '出来'],
  ['行者', '闻言', '吩咐', '沙僧', '八戒', '保护', '师父', '教', '土地', '陪伴', '勿', '回'],
]

export function WindowLab() {
  const [samples, setSamples] = useState<string[][]>(FALLBACK_SAMPLES)
  const [tokens, setTokens] = useState<string[]>(FALLBACK_SAMPLES[0])
  const [center, setCenter] = useState(5)
  const [w, setW] = useState(2)
  const [activeSample, setActiveSample] = useState<number | null>(0)
  const [customText, setCustomText] = useState('')
  const [customLoading, setCustomLoading] = useState(false)
  const [inputError, setInputError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [result, setResult] = useState<WindowResult | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [playing, setPlaying] = useState(false)
  const [reloadKey, setReloadKey] = useState(0)
  const seqRef = useRef(0)
  const chartRef = useRef<EChartHandle>(null)

  useEffect(() => {
    apiGet<Meta>('/meta')
      .then((m) => {
        if (m.samples?.length) setSamples(m.samples.map((s) => s.tokens))
      })
      .catch(() => undefined)
  }, [])

  // 监听窗口请求
  useEffect(() => {
    if (!tokens.length) return
    const seq = ++seqRef.current
    setLoading(true)
    setError(null)
    apiPost<WindowResult>('/window', { tokens, window: w, center })
      .then((res) => {
        if (seq === seqRef.current) {
          setResult(res)
          setLoading(false)
        }
      })
      .catch((err) => {
        if (seq === seqRef.current) {
          setError(errorMessage(err))
          setLoading(false)
        }
      })
  }, [tokens, center, w, reloadKey])

  // 自动播放
  useEffect(() => {
    if (!playing || tokens.length === 0) return
    const timer = window.setInterval(() => {
      setCenter((c) => (c + 1) % tokens.length)
    }, 1050)
    return () => window.clearInterval(timer)
  }, [playing, tokens.length])

  const loadSample = (index: number) => {
    const toks = samples[index] ?? FALLBACK_SAMPLES[index]
    if (!toks) return
    setPlaying(false)
    setActiveSample(index)
    setNotice(null)
    setInputError(null)
    setResult(null)
    setTokens(toks)
    setCenter(Math.floor(toks.length / 2))
  }

  const useCustomText = useCallback(async (text: string) => {
    const clean = text.trim()
    if (!clean) {
      setInputError('先输入一句话，比如：行者抡起金箍棒，八戒在旁大声喝彩。')
      return
    }
    setCustomLoading(true)
    setInputError(null)
    setNotice(null)
    try {
      const pre = await apiPost<PreprocessResult>('/preprocess', {
        text: clean,
        keep_stopwords: false,
        keep_punct: false,
      })
      if (!pre.tokens.length) {
        setInputError('这句话过滤掉停用词和标点后没有剩下实词，换一句试试。')
        return
      }
      let toks = pre.tokens
      if (toks.length > 24) {
        toks = toks.slice(0, 24)
        setNotice(`句子共有 ${pre.tokens.length} 个词，这里先取前 24 个词观察窗口。`)
      } else if (toks.length === 1) {
        setInputError('只有一个词，没有上下文可以框选。请多写几个词。')
        return
      }
      setPlaying(false)
      setActiveSample(null)
      setResult(null)
      setTokens(toks)
      setCenter(Math.min(2, toks.length - 1))
    } catch (err) {
      setInputError(errorMessage(err))
    } finally {
      setCustomLoading(false)
    }
  }, [])

  // 从首页带过来的句子
  useEffect(() => {
    try {
      const incoming = sessionStorage.getItem('cijian_work_sentence')
      if (incoming) {
        sessionStorage.removeItem('cijian_work_sentence')
        setCustomText(incoming)
        useCustomText(incoming)
      }
    } catch {
      /* ignore */
    }
  }, [useCustomText])

  const countsOption = useMemo(() => {
    const c = result?.counts ?? { cbow: 0, sg: 0 }
    const max = Math.max(c.cbow, c.sg, 1)
    return {
      animationDuration: 380,
      grid: { left: 78, right: 56, top: 8, bottom: 8 },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(23,35,31,0.04)' } },
        formatter: (params: any) => {
          const p = params[0]
          return `${p.name}<br/><b>${p.value}</b> 条样本`
        },
      },
      xAxis: { type: 'value', max, show: false },
      yAxis: {
        type: 'category',
        inverse: true,
        data: ['CBOW', 'Skip-Gram'],
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12.5, fontFamily: FONT_BODY, margin: 12 },
      },
      series: [
        {
          type: 'bar',
          barWidth: 20,
          data: [
            { value: c.cbow, itemStyle: { color: COLORS.teal, borderRadius: [0, 7, 7, 0] } },
            { value: c.sg, itemStyle: { color: COLORS.amber, borderRadius: [0, 7, 7, 0] } },
          ],
          showBackground: true,
          backgroundStyle: { color: '#E7EDE8', borderRadius: 7 },
          label: {
            show: true,
            position: 'right',
            formatter: '{c} 条',
            color: COLORS.inkSoft,
            fontFamily: FONT_NUM,
            fontSize: 12,
          },
        },
      ],
    }
  }, [result])

  const refreshing = loading && Boolean(result)
  const r = result

  return (
    <LabColumns
      notes={
        <SideNote
          eyebrow="讲解卡 · 02"
          title="窗口：把“邻居”变成训练数据"
          footer={<span>课堂小技巧：把 w 拖到 5 再拖回 1，边界词的变化最能说明“窗口会截断”。</span>}
        >
          <p>
            “分布假设”说：<b>经常出现在相似上下文里的词，意思往往相近</b>。滑动窗口负责把这句话变成可以训练的样本。
          </p>
          <Formula label="位置 i 的上下文数">min(w, i) + min(w, N − 1 − i)</Formula>
          <ul className="note-list">
            <li>
              <b>中心词</b>：当前被预测或用来预测别人的词。窗口大小 w 表示左右各看几个词。
            </li>
            <li>
              <b>边界截断</b>：句首和句尾没有足够的邻居，实际上下文数会少于 2w。
            </li>
            <li>
              <b>CBOW</b>：一组上下文 → 平均 → 预测中心词；每个中心词 1 条样本（多对一）。
            </li>
            <li>
              <b>Skip-Gram</b>：中心词 → 逐个预测上下文词；每个中心词产生“实际上下文数”条样本（一对多），全句约是 CBOW 的 2w 倍。
            </li>
          </ul>
          <p className="note-quiet">
            右上角“整句样本数”对比：CBOW 数的是中心词个数，Skip-Gram 数的是所有（中心词，上下文词）对。
          </p>
        </SideNote>
      }
    >
      <Panel
        eyebrow="第一步 · 选一句"
        title="选一句语料例句，或者换成你自己的话"
        hint="语料例句来自《西游记》分词结果；自定义句子会先经过分词和停用词过滤。"
      >
        <div className="chip-row">
          <span className="control-label">语料例句</span>
          {samples.map((s, i) => (
            <button
              key={i}
              type="button"
              className={`example-chip ${activeSample === i ? 'on' : ''}`}
              onClick={() => loadSample(i)}
            >
              例句 {i + 1} · {s.slice(0, 3).join(' ')}…
            </button>
          ))}
        </div>
        <form
          className="inline-form"
          onSubmit={(e) => {
            e.preventDefault()
            useCustomText(customText)
          }}
        >
          <input
            className="text-input text-input-single"
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            maxLength={200}
            placeholder="输入一句自己的话，例如：行者抡起金箍棒，八戒在旁大声喝彩。"
            aria-label="自定义句子"
          />
          <button type="submit" className="btn btn-primary" disabled={customLoading}>
            {customLoading ? '分词中…' : '使用这句'} <ArrowRight size={15} />
          </button>
        </form>
        {inputError && <ErrorNote message={inputError} />}
        {notice && <p className="inline-notice">{notice}</p>}
      </Panel>

      <Panel
        eyebrow="第二步 · 框出上下文"
        title="点一个词当中心词，再拖动窗口大小 w"
        hint="琥珀色是中心词，青色是被窗口框进来的上下文词，灰色是窗口外的词。"
        action={
          <button
            type="button"
            className="btn btn-quiet btn-sm"
            onClick={() => {
              setW(2)
              setPlaying(false)
              if (activeSample !== null) loadSample(activeSample)
              else setCenter(Math.min(2, tokens.length - 1))
            }}
          >
            <RotateCcw size={14} /> 重置 w=2
          </button>
        }
      >
        {error && <ErrorNote message={error} onRetry={() => setReloadKey((k) => k + 1)} />}
        {!r && loading && <Loading label="正在切窗口…" />}
        {r && (
          <div className={refreshing ? 'is-refreshing' : ''}>
            <div className="sentence-stage">
              {r.items.map((item) => (
                <button
                  key={item.index}
                  type="button"
                  className={`tok tok-btn tok-${item.role}`}
                  onClick={() => {
                    setPlaying(false)
                    setCenter(item.index)
                  }}
                  title={`点击把「${item.token}」设为中心词`}
                >
                  <span>{item.token}</span>
                  <em>{item.role === 'center' ? '中心' : `${item.distance > 0 ? '+' : ''}${item.distance}`}</em>
                </button>
              ))}
            </div>

            <div className="window-controls">
              <label htmlFor="win-w" className="control-label">
                窗口大小
              </label>
              <div className="range-wrap">
                <input
                  id="win-w"
                  type="range"
                  min={1}
                  max={6}
                  step={1}
                  value={w}
                  onChange={(e) => {
                    setW(Number(e.target.value))
                    setPlaying(false)
                  }}
                  style={{ ['--fill' as any]: `${((w - 1) / 5) * 100}%` }}
                />
                <div className="range-ticks">
                  {[1, 2, 3, 4, 5, 6].map((n) => (
                    <span key={n} className={w === n ? 'on' : ''}>
                      {n}
                    </span>
                  ))}
                </div>
              </div>
              <span className="range-value">w = {r.window}</span>
              <button
                type="button"
                className={`btn btn-ghost ${playing ? 'is-playing' : ''}`}
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
                {playing ? '暂停扫描' : '自动扫描'}
              </button>
            </div>

            <div className="conclusion-strip">
              <p>{r.conclusion}</p>
            </div>

            <div className="window-metrics">
              <div>
                <em>中心词</em>
                <b className="text-amber">{r.center_word}</b>
              </div>
              <div>
                <em>窗口区间</em>
                <b>
                  [{r.lo}, {r.hi}]
                </b>
              </div>
              <div>
                <em>实际上下文</em>
                <b>{r.context_count} 个</b>
              </div>
              <div>
                <em>上下文词</em>
                <b className="metric-words">{r.context.length ? r.context.map((c) => c.token).join(' · ') : '（无）'}</b>
              </div>
            </div>
          </div>
        )}
      </Panel>

      {r && (
        <Panel
          eyebrow="第三步 · 同一窗口，两种样本"
          title="CBOW 多对一，Skip-Gram 一对多"
          hint="窗口完全一样，区别只在“谁预测谁”。点击上方句子里的其他词，这里会同步变化。"
        >
          <div className={refreshing ? 'is-refreshing' : ''}>
            <div className="pair-grid">
              <div className="pair-panel pair-cbow">
                <div className="pair-head">
                  <Tag tone="teal">CBOW</Tag>
                  <span>用上下文预测中心词</span>
                </div>
                {r.current_cbow ? (
                  <>
                    <div className="pair-line">
                      <span className="pair-label">上下文</span>
                      <div className="chip-wrap">
                        {r.current_cbow.context.map((c) => (
                          <span key={c.index} className="word-chip chip-ctx">
                            {c.token}
                            <em>{c.side === 'left' ? `左${c.distance}` : `右${c.distance}`}</em>
                          </span>
                        ))}
                      </div>
                    </div>
                    <div className="pair-arrow">
                      <ArrowRight size={15} /> {r.current_cbow.context.length} 个向量求平均 → 预测
                    </div>
                    <div className="pair-line pair-target-line">
                      <span className="pair-label">目标</span>
                      <span className="word-chip chip-target">{r.current_cbow.target.token}</span>
                    </div>
                    <p className="pair-note">当前中心词只产生 1 条训练样本（上下文向量取平均）。</p>
                  </>
                ) : (
                  <p className="muted-text">当前中心词没有上下文，无法构造 CBOW 样本。</p>
                )}
              </div>

              <div className="pair-panel pair-sg">
                <div className="pair-head">
                  <Tag tone="amber">Skip-Gram</Tag>
                  <span>用中心词预测每个上下文词</span>
                </div>
                {r.current_sg.length ? (
                  <>
                    <div className="sg-pairs">
                      {r.current_sg.map((p) => (
                        <div className="sg-pair" key={p.target.index}>
                          <span className="word-chip chip-target">{p.center.token}</span>
                          <ArrowRight size={14} className="sg-arrow" />
                          <span className="word-chip chip-ctx">{p.target.token}</span>
                          <em className="sg-side">
                            {p.side === 'left' ? '左' : '右'}
                            {p.distance}
                          </em>
                        </div>
                      ))}
                    </div>
                    <p className="pair-note">当前中心词产生 {r.current_sg.length} 条训练样本，每条只预测一个上下文词。</p>
                  </>
                ) : (
                  <p className="muted-text">当前中心词没有上下文，无法构造 Skip-Gram 样本。</p>
                )}
              </div>
            </div>

            <div className="counts-block">
              <div className="counts-chart">
                <div className="subhead">
                  <span>整句样本数对比</span>
                  <span className="subhead-count">w = {r.window}，共 {r.counts.tokens} 个词</span>
                </div>
                <EChart ref={chartRef} option={countsOption} height={112} />
              </div>
              <div className="counts-text">
                <p>
                  CBOW 产生 <b className="text-teal">{r.counts.cbow}</b> 条样本，Skip-Gram 产生{' '}
                  <b className="text-amber">{r.counts.sg}</b> 条样本。
                </p>
                <p>
                  同一窗口下 Skip-Gram 的样本数约是 CBOW 的 <b>{r.counts.ratio.toFixed(1)} 倍</b>
                  （边界处会截断，所以通常略小于 2w 倍）。样本更多，低频词也能被更充分地训练，代价是更慢。
                </p>
              </div>
              <div className="counts-export">
                <ExportButton onClick={() => chartRef.current?.exportPng('CBOW与SkipGram样本数')} />
              </div>
            </div>
          </div>
        </Panel>
      )}

      {r && (
        <Panel
          eyebrow="第四步 · 扫一遍整句"
          title="每个位置都当一次中心词"
          hint="每一行是以该位置的词为中心时的窗口覆盖范围；高亮行就是当前选中的中心词，点击任意行也能切换。"
        >
          <div className={refreshing ? 'is-refreshing' : ''}>
            <div className="scan-list">
              {r.windows.map((row) => (
                <button
                  key={row.index}
                  type="button"
                  className={`scan-row ${row.index === r.center ? 'on' : ''}`}
                  onClick={() => {
                    setPlaying(false)
                    setCenter(row.index)
                  }}
                >
                  <span className="scan-idx">{String(row.index).padStart(2, '0')}</span>
                  <span className="scan-token">{row.token}</span>
                  <span className="scan-track">
                    <i
                      className={row.index === r.center ? 'on' : row.context_indices.includes(r.center) ? 'near' : ''}
                      style={{ left: `${row.left_pct}%`, width: `${row.width_pct}%` }}
                    />
                  </span>
                  <span className="scan-count">{row.context_count} 个上下文</span>
                </button>
              ))}
            </div>
            <p className="panel-footnote">
              <ScanLine size={14} /> 提示：拖动上方的 w，所有行会同时伸缩——这就是窗口沿句子“滑动”的样子。
            </p>
          </div>
        </Panel>
      )}
    </LabColumns>
  )
}
