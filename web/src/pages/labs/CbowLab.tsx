import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, Pause, Play, Search, Telescope } from 'lucide-react'
import { apiGet, apiPost, errorMessage, format3, formatInt } from '../../api'
import type { Meta, Neighbor, PredictResult, WindowResult } from '../../types'
import { LabColumns } from '../../components/LabColumns'
import { EChart, ErrorNote, ExportButton, Formula, Loading, Panel, Segmented, SideNote, Tag, type EChartHandle } from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'
import {useTool} from '../../components/Workspace'
import {useTraining} from '../../context/Training'

const FALLBACK_SAMPLES: string[][] = [
  ['那唐僧', '睡不著', '正', '沙僧', '讲', '行者', '哄', '八戒', '久', '回之事'],
  ['口中', '骂', '那泼物', '快', '送', '唐僧', '师父', '八戒', '师兄', '出来'],
  ['行者', '闻言', '吩咐', '沙僧', '八戒', '保护', '师父', '教', '土地', '陪伴', '勿', '回'],
]

const NEIGHBOR_EXAMPLES = ['行者', '八戒', '师父', '金箍棒', '菩萨', '沙僧']

export function CbowLab() {
  const {visible}=useTool()
  const {tab}=useTraining()
  useEffect(()=>{if(!visible || tab!=='predict')setPlaying(false)},[visible,tab])
  const [samples, setSamples] = useState<string[][]>(FALLBACK_SAMPLES)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [sampleIdx, setSampleIdx] = useState(2)
  const [tokens, setTokens] = useState<string[]>(FALLBACK_SAMPLES[2])
  const [center, setCenter] = useState(3)
  const [w, setW] = useState(2)
  const [algorithm, setAlgorithm] = useState<'cbow' | 'sg'>('cbow')
  const [win, setWin] = useState<WindowResult | null>(null)
  const [winLoading, setWinLoading] = useState(true)
  const [winError, setWinError] = useState<string | null>(null)
  const [pred, setPred] = useState<PredictResult | null>(null)
  const [predLoading, setPredLoading] = useState(false)
  const [predError, setPredError] = useState<string | null>(null)
  const [reloadKey, setReloadKey] = useState(0)
  const [playing, setPlaying] = useState(false)
  const winSeq = useRef(0)
  const predSeq = useRef(0)
  const predChartRef = useRef<EChartHandle>(null)

  // 词向量望远镜
  const [nbModel, setNbModel] = useState<'cbow' | 'sg'>('cbow')
  const [nbInput, setNbInput] = useState('行者')
  const [nbQuery, setNbQuery] = useState({ word: '行者', nonce: 0 })
  const [nbResult, setNbResult] = useState<{ word: string; model: string; neighbors: Neighbor[] } | null>(null)
  const [nbLoading, setNbLoading] = useState(false)
  const [nbError, setNbError] = useState<string | null>(null)
  const nbSeq = useRef(0)
  const nbChartRef = useRef<EChartHandle>(null)

  useEffect(() => {
    apiGet<Meta>('/meta')
      .then((m) => {
        setMeta(m)
        if (m.samples?.length) setSamples(m.samples.map((s) => s.tokens))
      })
      .catch(() => undefined)
  }, [])

  // 滑动窗口
  useEffect(() => {
    const seq = ++winSeq.current
    setWinLoading(true)
    setWinError(null)
    apiPost<WindowResult>('/window', { tokens, window: w, center })
      .then((res) => {
        if (seq === winSeq.current) {
          setWin(res)
          setWinLoading(false)
        }
      })
      .catch((err) => {
        if (seq === winSeq.current) {
          setWinError(errorMessage(err))
          setWinLoading(false)
        }
      })
  }, [tokens, center, w, reloadKey])

  // 自动播放中心词
  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => setCenter((c) => (c + 1) % tokens.length), 1150)
    return () => window.clearInterval(timer)
  }, [playing, tokens.length])

  // 模型预测
  useEffect(() => {
    if (!win) return
    const seq = ++predSeq.current
    setPredLoading(true)
    setPredError(null)
    const payload =
      algorithm === 'cbow'
        ? { model: 'cbow', context: win.context.map((c) => c.token), top_k: 5 }
        : { model: 'sg', center: win.center_word, top_k: 5 }
    apiPost<PredictResult>('/embedding/predict', payload)
      .then((res) => {
        if (seq === predSeq.current) {
          setPred(res)
          setPredLoading(false)
        }
      })
      .catch((err) => {
        if (seq === predSeq.current) {
          setPred(null)
          setPredError(errorMessage(err))
          setPredLoading(false)
        }
      })
  }, [win, algorithm])

  // 近邻查询
  useEffect(() => {
    const seq = ++nbSeq.current
    setNbLoading(true)
    setNbError(null)
    apiPost<{ model: string; word: string; neighbors: Neighbor[] }>('/embedding/neighbors', {
      model: nbModel,
      word: nbQuery.word,
      top_k: 8,
    })
      .then((res) => {
        if (seq === nbSeq.current) {
          setNbResult(res)
          setNbLoading(false)
        }
      })
      .catch((err) => {
        if (seq === nbSeq.current) {
          setNbResult(null)
          setNbError(errorMessage(err))
          setNbLoading(false)
        }
      })
  }, [nbModel, nbQuery])

  const loadSample = (i: number) => {
    setPlaying(false)
    setSampleIdx(i)
    const toks = samples[i] ?? FALLBACK_SAMPLES[i]
    setWin(null)
    setPred(null)
    setTokens(toks)
    // 三个例句分别以 行者 / 师父 / 沙僧 为初始中心词，便于直接观察预测结果
    setCenter([5, 6, 3][i] ?? Math.floor(toks.length / 2))
  }

  const submitNeighbor = (e: React.FormEvent) => {
    e.preventDefault()
    const word = nbInput.trim()
    if (!word) {
      setNbError('请输入一个词，例如：行者')
      return
    }
    setNbQuery((prev) => ({ word, nonce: prev.nonce + 1 }))
  }

  const predOption = useMemo(() => {
    const rows = pred?.predictions ?? []
    const maxP = Math.max(...rows.map((r) => r.prob), 0.0001)
    const color = algorithm === 'cbow' ? COLORS.teal : COLORS.amber
    return {
      animationDuration: 380,
      grid: { left: 74, right: 58, top: 6, bottom: 4 },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(23,35,31,0.04)' } },
        formatter: (params: any[]) => {
          const p = params[0]
          return `<b>${p.name}</b><br/>模型给出概率：<b>${(Number(p.value) * 100).toFixed(2)}%</b>`
        },
      },
      xAxis: { type: 'value', max: maxP, show: false },
      yAxis: {
        type: 'category',
        inverse: true,
        data: rows.map((r) => r.word),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12.5, fontFamily: FONT_BODY, margin: 12 },
      },
      series: [
        {
          type: 'bar',
          barWidth: 16,
          data: rows.map((r) => r.prob),
          showBackground: true,
          backgroundStyle: { color: '#ebeff6', borderRadius: 8 },
          itemStyle: { color, borderRadius: [0, 8, 8, 0] },
          label: {
            show: true,
            position: 'right',
            formatter: (p: any) => `${(Number(p.value) * 100).toFixed(1)}%`,
            color: COLORS.inkSoft,
            fontFamily: FONT_NUM,
            fontSize: 11.5,
          },
        },
      ],
    }
  }, [pred, algorithm])

  const nbOption = useMemo(() => {
    const rows = nbResult?.neighbors ?? []
    const maxS = Math.max(...rows.map((r) => r.score), 0.01)
    return {
      animationDuration: 380,
      grid: { left: 74, right: 52, top: 4, bottom: 4 },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(23,35,31,0.04)' } },
        formatter: (params: any[]) => {
          const p = params[0]
          return `<b>${p.name}</b><br/>余弦相似度：<b>${Number(p.value).toFixed(4)}</b>`
        },
      },
      xAxis: { type: 'value', max: maxS, show: false },
      yAxis: {
        type: 'category',
        inverse: true,
        data: rows.map((r) => r.word),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12.5, fontFamily: FONT_BODY, margin: 12 },
      },
      series: [
        {
          type: 'bar',
          barWidth: 14,
          data: rows.map((r) => r.score),
          showBackground: true,
          backgroundStyle: { color: '#ebeff6', borderRadius: 7 },
          itemStyle: { color: nbModel === 'cbow' ? COLORS.teal : COLORS.amber, borderRadius: [0, 7, 7, 0] },
          label: {
            show: true,
            position: 'right',
            formatter: (p: any) => Number(p.value).toFixed(3),
            color: COLORS.inkSoft,
            fontFamily: FONT_NUM,
            fontSize: 11.5,
          },
        },
      ],
    }
  }, [nbResult, nbModel])

  const cbowMeta = meta?.models?.cbow?.meta
  const sgMeta = meta?.models?.sg?.meta
  const refreshingWin = winLoading && Boolean(win)
  const refreshingPred = predLoading && Boolean(pred)

  return (
    <LabColumns
      notes={
        <SideNote
          eyebrow="原理说明"
          title="CBOW 与 Skip-Gram"
          footer={<span>可以试：点在词表里的词（如“八戒”“沙僧”）对比两种预测；点到未登录词时，页面会提示原因。</span>}
        >
          <p>
            两者都在做同一件事：用共现关系学习词向量。词向量就是输入矩阵里对应的一行，所以训练完成后，<b>一个词只有一个固定向量</b>——这就是“静态词向量”。
          </p>
          <Formula label="CBOW">v̄ = 平均(v 上下文)，预测 P(中心词 | 上下文)</Formula>
          <Formula label="Skip-Gram">P(w 上下文 | w 中心) = softmax(v中心 · Wout)</Formula>
          <ul className="note-list">
            <li>
              <b>CBOW</b>：把 2w 个上下文向量求平均，再预测中心词；每个中心词 1 条样本。训练快，对高频词更友好。
            </li>
            <li>
              <b>Skip-Gram</b>：用中心词分别预测每个上下文词；样本数约为 CBOW 的 2w 倍，低频词能被训练得更充分，但更慢。
            </li>
            <li>
              <b>预测展示</b>：预置模型用完整 Softmax 训练，Top 5 是归一化后的真实概率；负采样是实验 05 的加速方法，也用于页面底部的实时训练。
            </li>
          </ul>
          <div className="model-card-mini">
            <div className="model-card-title">预训练模型档案（完整 Softmax 训练）</div>
            <div className="model-card-row">
              <b>CBOW</b>
              <span>
                {cbowMeta
                  ? `${cbowMeta.dim} 维 · 窗口 ${cbowMeta.window} · 完整 Softmax · ${cbowMeta.epochs} 轮 · 末轮交叉熵 ${format3(cbowMeta.final_loss, 4)}`
                  : '128 维 · 窗口 3 · 完整 Softmax · 30 轮'}
              </span>
            </div>
            <div className="model-card-row">
              <b>Skip-Gram</b>
              <span>
                {sgMeta
                  ? `${sgMeta.dim} 维 · 窗口 ${sgMeta.window} · 完整 Softmax · ${sgMeta.epochs} 轮 · 末轮交叉熵 ${format3(sgMeta.final_loss, 4)}`
                  : '128 维 · 窗口 3 · 完整 Softmax · 15 轮'}
              </span>
            </div>
            <p>
              语料：《西游记》分词语料；词表 {formatInt(meta?.models?.cbow?.vocab_size ?? 4183)} 个词（词频 ≥ 10）；PyTorch 手写训练。
            </p>
          </div>
        </SideNote>
      }
    >
      <Panel
        title="用例句查看预测结果"
        hint="点句子里的任意词切换中心词；右上角切换 CBOW / Skip-Gram，下面的流程和预测会同步更新。"
        action={
          <Segmented
            size="sm"
            ariaLabel="选择算法"
            value={algorithm}
            onChange={(v) => setAlgorithm(v)}
            options={[
              { value: 'cbow', label: 'CBOW · 上下文猜中心' },
              { value: 'sg', label: 'Skip-Gram · 中心猜邻居' },
            ]}
          />
        }
      >
        <div className="chip-row">
          <span className="control-label">语料例句</span>
          {samples.map((s, i) => (
            <button key={i} type="button" className={`example-chip ${sampleIdx === i ? 'on' : ''}`} onClick={() => loadSample(i)}>
              例句 {i + 1} · {s.slice(0, 3).join(' ')}…
            </button>
          ))}
        </div>

        {winError && <ErrorNote message={winError} onRetry={() => setReloadKey((k) => k + 1)} />}
        {!win && winLoading && <Loading label="正在准备例句与上下文…" />}
        {win && (
          <div className={refreshingWin ? 'is-refreshing' : ''}>
            <div className="sentence-stage sentence-stage-compact">
              {win.items.map((item) => (
                <button
                  key={item.index}
                  type="button"
                  className={`tok tok-btn tok-${item.role}`}
                  onClick={() => {
                    setPlaying(false)
                    setCenter(item.index)
                  }}
                  title={`把「${item.token}」设为中心词`}
                >
                  <span>{item.token}</span>
                  <em>{item.role === 'center' ? '中心' : item.role === 'context' ? `${item.distance > 0 ? '+' : ''}${item.distance}` : `${item.distance > 0 ? '+' : ''}${item.distance}`}</em>
                </button>
              ))}
            </div>

            <div className="window-controls window-controls-compact">
              <label htmlFor="cbow-w" className="control-label">
                窗口大小
              </label>
              <div className="range-wrap">
                <input
                  id="cbow-w"
                  type="range"
                  min={1}
                  max={4}
                  step={1}
                  value={w}
                  onChange={(e) => {
                    setPlaying(false)
                    setW(Number(e.target.value))
                  }}
                  style={{ ['--fill' as any]: `${((w - 1) / 3) * 100}%` }}
                />
                <div className="range-ticks">
                  {[1, 2, 3, 4].map((n) => (
                    <span key={n} className={w === n ? 'on' : ''}>
                      {n}
                    </span>
                  ))}
                </div>
              </div>
              <span className="range-value">w = {win.window}</span>
              <button type="button" className={`btn btn-ghost btn-sm`} onClick={() => setPlaying((p) => !p)}>
                {playing ? <Pause size={14} /> : <Play size={14} fill="currentColor" />}
                {playing ? '暂停' : '自动换词'}
              </button>
            </div>

            {/* 架构流程 */}
            <div className="arch-flow" aria-label="模型流程示意">
              {algorithm === 'cbow' ? (
                <>
                  <div className="arch-box arch-box-wide">
                    <em>上下文词（{win.context.length} 个）</em>
                    <div className="chip-wrap">
                      {win.context.length ? (
                        win.context.map((c) => (
                          <span key={c.index} className="word-chip chip-ctx">
                            {c.token}
                          </span>
                        ))
                      ) : (
                        <span className="muted-text">没有上下文</span>
                      )}
                    </div>
                  </div>
                  <ArrowRight size={17} className="arch-arrow" />
                  <div className="arch-box">
                    <em>向量求平均</em>
                    <b>v̄ = mean(vᵢ)</b>
                  </div>
                  <ArrowRight size={17} className="arch-arrow" />
                  <div className="arch-box">
                    <em>输出层</em>
                    <b>softmax</b>
                  </div>
                  <ArrowRight size={17} className="arch-arrow" />
                  <div className="arch-box arch-box-target">
                    <em>预测中心词</em>
                    <b>{pred?.predictions?.[0]?.word ?? '…'}</b>
                  </div>
                </>
              ) : (
                <>
                  <div className="arch-box arch-box-target">
                    <em>中心词</em>
                    <b>{win.center_word}</b>
                  </div>
                  <ArrowRight size={17} className="arch-arrow" />
                  <div className="arch-box">
                    <em>输入向量</em>
                    <b>v中心</b>
                  </div>
                  <ArrowRight size={17} className="arch-arrow" />
                  <div className="arch-box">
                    <em>输出层</em>
                    <b>softmax</b>
                  </div>
                  <ArrowRight size={17} className="arch-arrow" />
                  <div className="arch-box arch-box-wide">
                    <em>逐个预测上下文词</em>
                    <div className="chip-wrap">
                      {win.context.length ? (
                        win.context.map((c) => (
                          <span key={c.index} className="word-chip chip-ctx">
                            {c.token}
                          </span>
                        ))
                      ) : (
                        <span className="muted-text">没有上下文</span>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>

            <div className="predict-box">
              <div className="predict-head">
                <div>
                  <Tag tone={algorithm === 'cbow' ? 'teal' : 'amber'}>{algorithm === 'cbow' ? 'CBOW 预测' : 'Skip-Gram 预测'}</Tag>
                  <h4>
                    {algorithm === 'cbow'
                      ? `看到这几个上下文词，猜中心词是谁？`
                      : `看到「${win.center_word}」，猜它周围最可能出现哪些词？`}
                  </h4>
                </div>
                <ExportButton onClick={() => predChartRef.current?.exportPng(algorithm === 'cbow' ? 'CBOW预测Top5' : 'SkipGram预测Top5')} />
              </div>

              {algorithm === 'cbow' && pred && (
                <p className="predict-context">
                  模型实际使用的上下文：
                  {pred.used_context.length ? pred.used_context.map((t) => (
                    <span key={t} className="word-chip chip-ctx">
                      {t}
                    </span>
                  )) : <span className="muted-text">无</span>}
                  <span className="predict-truth">
                    真实答案：<b>{win.center_word}</b>
                  </span>
                </p>
              )}
              {algorithm === 'cbow' && pred && pred.unknown_context.length > 0 && (
                <p className="inline-notice">
                  上下文里的「{pred.unknown_context.join('」「')}」不在词表中（未登录词），CBOW 计算平均时会跳过它们。
                </p>
              )}

              {predError && (
                <div className="inline-notice notice-soft">
                  这个中心词不在 Skip-Gram 词表里（未登录词），换一个句子中高亮的词试试。如果你在 CBOW 下，则仍可用它左右的已知词来预测它。
                </div>
              )}
              {predLoading && !pred && !predError && <Loading label="模型正在计算预测分布…" />}
              {pred && (
                <div className={refreshingPred ? 'is-refreshing' : ''}>
                  <EChart ref={predChartRef} option={predOption} height={186} />
                  <p className="panel-footnote">{pred.note} 概率越高，表示在当前语料里这个组合越常见。</p>
                </div>
              )}
              {predError && algorithm === 'sg' && (
                <p className="inline-notice notice-soft">当前中心词：{win.center_word}；点击句子中其他词即可继续观察。</p>
              )}
            </div>
          </div>
        )}
      </Panel>

      <Panel
        title="查询词向量的近邻"
        hint="输入一个词，查看预训练模型里与它余弦相似度最高的 8 个词；相似度越接近 1 越相近。"
      >
        <form className="neighbor-toolbar" onSubmit={submitNeighbor}>
          <Segmented
            size="sm"
            ariaLabel="近邻模型"
            value={nbModel}
            onChange={setNbModel}
            options={[
              { value: 'cbow', label: 'CBOW' },
              { value: 'sg', label: 'Skip-Gram' },
            ]}
          />
          <div className="neighbor-input-wrap">
            <Search size={15} />
            <input
              className="text-input text-input-single"
              value={nbInput}
              onChange={(e) => setNbInput(e.target.value)}
              placeholder="输入一个词，比如：行者"
              maxLength={12}
              aria-label="要查找近邻的词"
            />
          </div>
          <button type="submit" className="btn btn-primary">
            查近邻 <ArrowRight size={14} />
          </button>
        </form>
        <div className="chip-row chip-row-tight">
          <span className="control-label">试试</span>
          {NEIGHBOR_EXAMPLES.map((w) => (
            <button
              key={w}
              type="button"
              className={`example-chip ${nbQuery.word === w ? 'on' : ''}`}
              onClick={() => {
                setNbInput(w)
                setNbQuery((prev) => ({ word: w, nonce: prev.nonce + 1 }))
              }}
            >
              {w}
            </button>
          ))}
        </div>
        {nbError && <ErrorNote message={nbError} />}
        {nbLoading && !nbResult && <Loading label="正在扫描 4,183 个词向量…" />}
        {nbResult && (
          <div className={`neighbor-result ${nbLoading ? 'is-refreshing' : ''}`}>
            <div className="neighbor-result-head">
              <div>
                <span className="eyebrow">与「{nbResult.word}」最相近的 8 个词</span>
                <h4>{nbModel === 'cbow' ? 'CBOW' : 'Skip-Gram'} 向量空间 · 余弦相似度</h4>
              </div>
              <ExportButton onClick={() => nbChartRef.current?.exportPng(`${nbResult.word}的近邻`)} />
            </div>
            <EChart ref={nbChartRef} option={nbOption} height={8 * 32 + 16} />
            <p className="panel-footnote">
              <Telescope size={14} /> 这些近邻完全由训练语料统计出来，没有人工编写同义词表；小语料上的近邻会带有噪声，属于正常现象。
            </p>
          </div>
        )}
      </Panel>


    </LabColumns>
  )
}
