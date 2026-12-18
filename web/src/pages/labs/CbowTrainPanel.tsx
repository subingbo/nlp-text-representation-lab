import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Ban, LoaderCircle, Play, RotateCcw, Sparkles, Square } from 'lucide-react'
import { apiGet, apiPost, errorMessage, format3, formatInt } from '../../api'
import { EChart, ErrorNote, ExportButton, Panel, Segmented, type EChartHandle } from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'

interface TrainPreset {
  id: string
  name: string
  description: string
  corpus: string
  tokens: number
  sentences: number
}

interface TrainSnapshot {
  epoch: number
  points: [number, number][]
}

interface TrainResult {
  job_id: string
  algorithm: 'cbow' | 'sg'
  config: { dim: number; window: number; negatives: number; epochs: number; lr: number }
  vocab_size: number
  tokens: number
  sentences: number
  pairs_per_epoch: number
  loss_history: number[]
  final_loss: number
  first_loss: number
  display_words: string[]
  snapshots: TrainSnapshot[]
  final_points: { word: string; x: number; y: number }[]
  neighbors: { word: string; freq: number; neighbors: { word: string; score: number }[] }[]
  freq: number[]
  projection_note: string
  elapsed_note: string
  device: string
}

const CUSTOM_EXAMPLE = `小猴子喜欢爬树，小猴子在树上摘桃子。
小猴子把桃子分给小兔子，小兔子很高兴。
小兔子喜欢胡萝卜，小兔子在菜地里拔胡萝卜。
小兔子把胡萝卜分给小猴子，小猴子很高兴。
小猫在河边钓鱼，小猫钓到一条大鱼。
小猫把鱼分给小猴子和小兔子，大家都很高兴。
小猴子和小兔子请小猫吃桃子和胡萝卜。`

type Status = 'idle' | 'starting' | 'running' | 'done' | 'cancelled' | 'error'

function paramSlider(
  label: string,
  value: number,
  min: number,
  max: number,
  step: number,
  onChange: (v: number) => void,
  display: string,
  hint?: string,
) {
  return (
    <div className="param-item" key={label}>
      <div className="param-head">
        <label>{label}</label>
        <b>{display}</b>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={false}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ ['--fill' as any]: `${((value - min) / Math.max(1, max - min)) * 100}%` }}
        aria-label={label}
      />
      {hint && <span className="param-hint">{hint}</span>}
    </div>
  )
}

export function CbowTrainPanel() {
  const [presets, setPresets] = useState<TrainPreset[]>([])
  const [presetId, setPresetId] = useState('xiyouji')
  const [algorithm, setAlgorithm] = useState<'cbow' | 'sg'>('cbow')
  const [corpusSource, setCorpusSource] = useState<'preset' | 'custom'>('preset')
  const [customText, setCustomText] = useState('')
  const [dim, setDim] = useState(32)
  const [windowSize, setWindowSize] = useState(2)
  const [negatives, setNegatives] = useState(5)
  const [epochs, setEpochs] = useState(30)
  const [status, setStatus] = useState<Status>('idle')
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [infoMsg, setInfoMsg] = useState<string | null>(null)
  const [losses, setLosses] = useState<{ epoch: number; loss: number }[]>([])
  const [progress, setProgress] = useState({ epoch: 0, epochs: 30, loss: null as number | null })
  const [startInfo, setStartInfo] = useState<{ vocab_size: number; tokens: number; sentences: number; epochs: number } | null>(null)
  const [result, setResult] = useState<TrainResult | null>(null)
  const [snapIndex, setSnapIndex] = useState(0)
  const [playingVec, setPlayingVec] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const esRef = useRef<EventSource | null>(null)
  const activeJobRef = useRef<string | null>(null)
  const lossChartRef = useRef<EChartHandle>(null)
  const vecChartRef = useRef<EChartHandle>(null)

  useEffect(() => {
    apiGet<{ presets: TrainPreset[] }>('/train/presets')
      .then((res) => {
        setPresets(res.presets || [])
      })
      .catch(() => undefined)
  }, [])

  const closeJob = useCallback(() => {
    esRef.current?.close()
    esRef.current = null
    activeJobRef.current = null
    setCancelling(false)
  }, [])

  useEffect(() => {
    return () => {
      esRef.current?.close()
      const jid = activeJobRef.current
      if (jid) apiPost(`/train/${jid}/cancel`, {}).catch(() => undefined)
    }
  }, [])

  const selectedPreset = presets.find((p) => p.id === presetId) ?? presets[0]
  const busy = status === 'starting' || status === 'running'

  const startTraining = async () => {
    closeJob()
    setErrorMsg(null)
    setInfoMsg(null)
    const corpus = corpusSource === 'preset' ? selectedPreset?.corpus ?? '' : customText
    if (!corpus.trim()) {
      setErrorMsg(
        corpusSource === 'preset'
          ? '预置语料还在加载，请稍候再试；也可以切到“自己粘贴”输入语料。'
          : '请先粘贴一段中文语料（至少约 24 个有效词、包含 2 句以上）。',
      )
      return
    }
    if (corpusSource === 'custom' && corpus.trim().length < 15) {
      setErrorMsg('语料太短了：多写几句，至少约 24 个有效词，才能按窗口取上下文。')
      return
    }
    setStatus('starting')
    setLosses([])
    setResult(null)
    setStartInfo(null)
    setProgress({ epoch: 0, epochs, loss: null })
    setSnapIndex(0)
    setPlayingVec(false)
    try {
      const { job_id } = await apiPost<{ job_id: string }>('/train', {
        algorithm,
        corpus,
        dim,
        window: windowSize,
        negatives,
        epochs,
        lr: 0.01,
      })
      const jid = job_id as string
      activeJobRef.current = jid
      setStatus('running')
      const es = new EventSource(`/api/train/${jid}/events`)
      esRef.current = es
      es.onmessage = (evt) => {
        let data: any
        try {
          data = JSON.parse(evt.data)
        } catch {
          return
        }
        if (data.type === 'start') {
          setStartInfo({
            vocab_size: data.vocab_size,
            tokens: data.tokens,
            sentences: data.sentences,
            epochs: data.epochs,
          })
          setProgress({ epoch: 0, epochs: data.epochs, loss: null })
        } else if (data.type === 'epoch') {
          setLosses((prev) => [...prev, { epoch: data.epoch, loss: data.loss }])
          setProgress({ epoch: data.epoch, epochs: data.epochs, loss: data.loss })
        } else if (data.type === 'done') {
          activeJobRef.current = null
          es.close()
          esRef.current = null
          setResult(data.result as TrainResult)
          setStatus('done')
          setLosses(
            (data.result.loss_history as number[]).map((loss, i) => ({ epoch: i + 1, loss })),
          )
          setProgress({
            epoch: data.result.config.epochs,
            epochs: data.result.config.epochs,
            loss: data.result.final_loss,
          })
          setSnapIndex(0)
          setPlayingVec(true)
        } else if (data.type === 'cancelled') {
          closeJob()
          setStatus('cancelled')
          setInfoMsg(data.message || '训练已取消，可以调整参数后重新开始。')
        } else if (data.type === 'error') {
          closeJob()
          setStatus('error')
          setErrorMsg(data.message || '训练失败，请调整语料或参数后再试。')
        }
      }
      es.onerror = () => {
        if (activeJobRef.current === jid) {
          activeJobRef.current = null
          es.close()
          esRef.current = null
          setCancelling(false)
          setStatus('error')
          setErrorMsg('训练事件流中断了，请确认后端服务仍在运行后重试。')
        }
      }
    } catch (err) {
      setStatus('error')
      setErrorMsg(errorMessage(err))
    }
  }

  const cancelTraining = async () => {
    const jid = activeJobRef.current
    if (!jid) return
    setCancelling(true)
    try {
      await apiPost(`/train/${jid}/cancel`, {})
    } catch (err) {
      setCancelling(false)
      setErrorMsg(errorMessage(err))
    }
  }

  // 向量演化自动播放
  useEffect(() => {
    if (!result || !playingVec) return
    const last = result.snapshots.length - 1
    if (last <= 0) {
      setPlayingVec(false)
      return
    }
    const timer = window.setInterval(() => {
      setSnapIndex((i) => {
        if (i >= last) return last
        return i + 1
      })
    }, 420)
    return () => window.clearInterval(timer)
  }, [result, playingVec])

  useEffect(() => {
    if (result && playingVec && snapIndex >= result.snapshots.length - 1) {
      setPlayingVec(false)
    }
  }, [snapIndex, result, playingVec])

  // ------------------------------------------------------------ 图表
  const maxEpochs = Math.max(progress.epochs, epochs, ...losses.map((l) => l.epoch), 1)
  const lossOption = useMemo(() => {
    return {
      animationDuration: 300,
      animationDurationUpdate: 260,
      grid: { left: 12, right: 18, top: 26, bottom: 28, containLabel: true },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        formatter: (params: any[]) => {
          const p = params[0]
          return `第 <b>${p.value[0]}</b> 轮<br/>平均损失：<b>${Number(p.value[1]).toFixed(4)}</b>`
        },
      },
      xAxis: {
        type: 'value',
        name: '训练轮次',
        nameLocation: 'middle',
        nameGap: 22,
        nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY },
        min: 1,
        max: maxEpochs,
        minInterval: 1,
        axisLine: { lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        scale: true,
        name: '损失',
        nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY, padding: [0, 0, 0, 4] },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_NUM, formatter: (v: number) => v.toFixed(2) },
        splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
      },
      series: [
        {
          type: 'line',
          data: losses.map((l) => [l.epoch, l.loss]),
          smooth: 0.25,
          symbol: 'circle',
          symbolSize: 5,
          showSymbol: losses.length <= 16,
          lineStyle: { color: COLORS.teal, width: 2.2 },
          itemStyle: { color: COLORS.teal, borderColor: '#fff', borderWidth: 1 },
          areaStyle: {
            color: {
              type: 'linear',
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: 'rgba(14,111,100,0.22)' },
                { offset: 1, color: 'rgba(14,111,100,0.015)' },
              ],
            },
          },
        },
      ],
    }
  }, [losses, maxEpochs])

  const vecOption = useMemo(() => {
    if (!result) return {}
    const snap = result.snapshots[Math.min(snapIndex, result.snapshots.length - 1)]
    if (!snap) return {}
    const allX: number[] = []
    const allY: number[] = []
    for (const s of result.snapshots) {
      for (const p of s.points) {
        allX.push(p[0])
        allY.push(p[1])
      }
    }
    const pad = 0.12
    const minX = Math.min(...allX)
    const maxX = Math.max(...allX)
    const minY = Math.min(...allY)
    const maxY = Math.max(...allY)
    const dx = (maxX - minX) * pad || 1
    const dy = (maxY - minY) * pad || 1
    const labelCandidates = new Set<string>()
    for (const w of result.display_words) {
      if (w.length >= 2) {
        labelCandidates.add(w)
        if (labelCandidates.size >= 8) break
      }
    }
    const data = result.display_words.map((word, i) => {
      const p = snap.points[i] ?? [0, 0]
      const highlight = i < 4
      const showLabel = highlight || labelCandidates.has(word)
      return {
        name: word,
        word,
        value: [p[0], p[1]],
        showLabel,
        isHighlight: highlight,
        itemStyle: {
          color: highlight ? COLORS.amber : COLORS.teal,
          opacity: highlight ? 1 : 0.72,
          borderColor: '#FFFFFF',
          borderWidth: 1.2,
        },
        label: {
          show: showLabel,
          position: 'right',
          distance: 4,
          formatter: word,
          color: highlight ? '#8A5510' : COLORS.inkSoft,
          fontSize: highlight ? 12 : 10.5,
          fontWeight: highlight ? 700 : 500,
          fontFamily: FONT_BODY,
        },
      }
    })
    return {
      animationDuration: 360,
      animationDurationUpdate: 320,
      animationEasingUpdate: 'cubicOut',
      grid: { left: 18, right: 28, top: 16, bottom: 18, containLabel: true },
      tooltip: {
        ...tooltipBase,
        formatter: (p: any) => `<b>${p.data.word}</b><br/>第 ${snap.epoch} 轮坐标：(${p.value[0].toFixed(2)}, ${p.value[1].toFixed(2)})`,
      },
      xAxis: {
        type: 'value',
        min: +(minX - dx).toFixed(4),
        max: +(maxX + dx).toFixed(4),
        axisLine: { show: true, lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { lineStyle: { color: '#EEF1EC' } },
      },
      yAxis: {
        type: 'value',
        min: +(minY - dy).toFixed(4),
        max: +(maxY + dy).toFixed(4),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { lineStyle: { color: '#EEF1EC' } },
      },
      series: [
        {
          type: 'scatter',
          data,
          symbolSize: (_value: any, p: any) => (p.data.isHighlight ? 10 : p.data.showLabel ? 8 : 6),
          labelLayout: { hideOverlap: true },
          emphasis: { scale: 1.3 },
        },
      ],
    }
  }, [result, snapIndex])

  const done = status === 'done' && result
  const shownInfo = startInfo ?? (result ? { vocab_size: result.vocab_size, tokens: result.tokens, sentences: result.sentences, epochs: result.config.epochs } : null)

  return (
    <Panel
      id="train"
      eyebrow="实时训练实验室"
      title="自己训一个：看损失下降，看词向量移动"
      hint="选一段小语料，调好参数后在浏览器里现场训练一个 CBOW 或 Skip-Gram。语料小、轮数少，重点是观察过程，而不是追求最好的词向量。"
    >
      <div className="train-config">
        <div className="train-config-row">
          <div className="config-block">
            <span className="control-label">算法</span>
            <Segmented
              ariaLabel="算法"
              value={algorithm}
              onChange={(v) => setAlgorithm(v)}
              options={[
                { value: 'cbow', label: 'CBOW', title: '上下文平均 → 预测中心词' },
                { value: 'sg', label: 'Skip-Gram', title: '中心词 → 逐个预测上下文词' },
              ]}
            />
          </div>
          <div className="config-block">
            <span className="control-label">语料</span>
            <Segmented
              ariaLabel="语料来源"
              value={corpusSource}
              onChange={(v) => {
                setCorpusSource(v)
                if (v === 'custom' && !customText.trim()) setCustomText(CUSTOM_EXAMPLE)
              }}
              options={[
                { value: 'preset', label: '预置语料' },
                { value: 'custom', label: '自己粘贴' },
              ]}
            />
          </div>
        </div>

        {corpusSource === 'preset' ? (
          <div className="preset-box">
            <div className="chip-row">
              {presets.length ? (
                presets.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={`example-chip ${presetId === p.id || selectedPreset?.id === p.id ? 'on' : ''}`}
                    onClick={() => setPresetId(p.id)}
                  >
                    {p.name} · 约 {p.tokens} 词
                  </button>
                ))
              ) : (
                <span className="muted-text">正在读取预置语料…</span>
              )}
            </div>
            {selectedPreset && <p className="preset-desc">{selectedPreset.description}</p>}
          </div>
        ) : (
          <div className="custom-box custom-box-embedded">
            <div className="custom-box-head">
              <div>
                <strong>粘贴自己的小语料</strong>
                <span>建议 10 句以上、同一主题的词反复出现；训练只会使用这次输入的内容。</span>
              </div>
              <button type="button" className="btn btn-quiet btn-sm" onClick={() => setCustomText(CUSTOM_EXAMPLE)}>
                <RotateCcw size={14} /> 填入示例
              </button>
            </div>
            <textarea
              className="text-input"
              rows={5}
              value={customText}
              maxLength={6000}
              onChange={(e) => setCustomText(e.target.value)}
              placeholder="每行一句，例如：小猴子喜欢爬树，小猴子在树上摘桃子。"
            />
          </div>
        )}

        <div className="train-params">
          <div className="param-item">
            <div className="param-head">
              <label>向量维度</label>
              <b>{dim} 维</b>
            </div>
            <Segmented
              size="sm"
              ariaLabel="向量维度"
              value={String(dim)}
              onChange={(v) => setDim(Number(v))}
              options={[
                { value: '16', label: '16' },
                { value: '32', label: '32' },
                { value: '64', label: '64' },
              ]}
            />
          </div>
          {paramSlider('窗口大小 w', windowSize, 1, 4, 1, setWindowSize, `${windowSize}`, '左右各看几个词')}
          {paramSlider('负样本数 K', negatives, 1, 8, 1, setNegatives, `${negatives}`, '每个正样本配 K 个负样本')}
          {paramSlider('训练轮数', epochs, 10, 60, 5, setEpochs, `${epochs} 轮`, '小语料 20–40 轮通常足够')}
        </div>

        <div className="train-actions">
          <button type="button" className="btn btn-primary" onClick={startTraining} disabled={busy}>
            {busy ? <LoaderCircle size={15} className="spin" /> : <Play size={15} fill="currentColor" />}
            {busy ? (status === 'starting' ? '正在创建任务…' : '训练中…') : done ? '重新训练' : '开始训练'}
          </button>
          {busy && (
            <button type="button" className="btn btn-ghost" onClick={cancelTraining} disabled={cancelling}>
              <Ban size={15} /> {cancelling ? '正在取消…' : '取消训练'}
            </button>
          )}
          <span className="control-hint">
            {busy ? '可以继续操作页面，训练在后台进行，进度会实时推送。' : '训练完成后会自动播放一轮“向量演化”。'}
          </span>
        </div>
      </div>

      {errorMsg && <ErrorNote message={errorMsg} />}
      {infoMsg && <p className="inline-notice">{infoMsg}</p>}

      {busy && (
        <div className="train-progress">
          <div className="train-progress-head">
            <span>
              正在训练 <b>{algorithm === 'cbow' ? 'CBOW' : 'Skip-Gram'}</b>
              {shownInfo && (
                <>
                  {' '}
                  · {formatInt(shownInfo.vocab_size)} 个词 · {formatInt(shownInfo.tokens)} 个词元
                </>
              )}
            </span>
            <span className="mono">
              第 {progress.epoch} / {progress.epochs} 轮
              {progress.loss !== null && <> · loss {progress.loss.toFixed(4)}</>}
            </span>
          </div>
          <div className="progress-track">
            <i style={{ width: `${Math.min(100, (progress.epoch / Math.max(1, progress.epochs)) * 100)}%` }} />
          </div>
        </div>
      )}

      {losses.length > 0 && (
        <div className="train-charts">
          <div className="chart-card">
            <div className="chart-card-head">
              <span>损失曲线（每个正样本对的平均损失，越小越好）</span>
              <ExportButton onClick={() => lossChartRef.current?.exportPng('小语料训练损失曲线')} />
            </div>
            <EChart ref={lossChartRef} option={lossOption} height={272} />
            <div className="chart-foot-row">
              <span>
                起点 <b>{losses[0]?.loss.toFixed(4)}</b>
              </span>
              <span>
                当前 <b>{losses[losses.length - 1]?.loss.toFixed(4)}</b>
              </span>
              {result && (
                <span>
                  共 {result.config.epochs} 轮 · 每轮 {formatInt(result.pairs_per_epoch)} 个正样本对
                </span>
              )}
            </div>
          </div>

          {result && done && (
            <div className="chart-card">
              <div className="chart-card-head">
                <span>向量演化（{result.algorithm === 'cbow' ? 'CBOW' : 'Skip-Gram'} · PCA 二维投影）</span>
                <ExportButton onClick={() => vecChartRef.current?.exportPng('小语料词向量演化')} />
              </div>
              <EChart ref={vecChartRef} option={vecOption} height={272} />
              <div className="vec-controls">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => {
                    if (snapIndex >= result.snapshots.length - 1) setSnapIndex(0)
                    setPlayingVec((p) => !p)
                  }}
                >
                  {playingVec ? <Square size={13} fill="currentColor" /> : <Play size={13} fill="currentColor" />}
                  {playingVec ? '暂停' : '播放演化'}
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, result.snapshots.length - 1)}
                  step={1}
                  value={Math.min(snapIndex, result.snapshots.length - 1)}
                  onChange={(e) => {
                    setPlayingVec(false)
                    setSnapIndex(Number(e.target.value))
                  }}
                  aria-label="回放训练轮次"
                  style={{
                    ['--fill' as any]: `${(snapIndex / Math.max(1, result.snapshots.length - 1)) * 100}%`,
                  }}
                />
                <span className="vec-epoch">第 {result.snapshots[Math.min(snapIndex, result.snapshots.length - 1)]?.epoch ?? 0} 轮</span>
              </div>
            </div>
          )}
        </div>
      )}

      {!losses.length && !busy && !errorMsg && (
        <div className="train-empty">
          <Sparkles size={18} />
          <div>
            <strong>还没有开始训练</strong>
            <p>默认参数是 CBOW · 32 维 · 窗口 2 · 负采样 5 · 30 轮，直接点“开始训练”就行。想对比，就把算法切到 Skip-Gram 再训一次。</p>
          </div>
        </div>
      )}

      {result && done && (
        <div className="train-result">
          <div className="inline-stats">
            <span>
              词表 <b>{formatInt(result.vocab_size)}</b>
            </span>
            <span>
              词元 <b>{formatInt(result.tokens)}</b>
            </span>
            <span>
              句子 <b>{formatInt(result.sentences)}</b>
            </span>
            <span>
              维度 <b>{result.config.dim}</b>
            </span>
            <span>
              首轮 → 末轮损失 <b>{format3(result.first_loss, 4)} → {format3(result.final_loss, 4)}</b>
            </span>
            <span className="mono">device: {result.device}</span>
          </div>
          <div className="neighbor-cards">
            {result.neighbors.slice(0, 6).map((row) => (
              <div className="neighbor-card" key={row.word}>
                <div className="neighbor-card-head">
                  <b>{row.word}</b>
                  <span>词频 {row.freq}</span>
                </div>
                <div className="neighbor-list">
                  {row.neighbors.map((n) => (
                    <span key={n.word} className="neighbor-chip">
                      {n.word} <em>{n.score.toFixed(2)}</em>
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
          <p className="panel-footnote">
            {result.projection_note} {result.elapsed_note}
          </p>
        </div>
      )}
    </Panel>
  )
}
