import { useEffect, useMemo, useRef, useState } from 'react'
import { Play, Square } from 'lucide-react'
import { format3, formatInt } from '../../api'
import { EChart, ErrorNote, ExportButton, type EChartHandle } from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'
import type { Run } from '../../context/Training'
import { useTool } from '../../components/Workspace'

interface TrainSnapshot {
  epoch: number
  points: [number, number][]
}

export interface TrainResult {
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

export function CbowTrainPanel({ run }: { run: Run }) {
  const { visible } = useTool()
  const { status, result, config } = run
  const { algorithm, epochs } = config
  const busy = status === 'running'
  const losses = useMemo(() => run.losses.map((loss, i) => ({ epoch: i + 1, loss })), [run.losses])
  const progress = { epoch: losses.length, epochs, loss: losses[losses.length - 1]?.loss ?? null }
  const startInfo = run.vocab_size ? run : null
  const [snapIndex, setSnapIndex] = useState(0)
  const [playingVec, setPlayingVec] = useState(true)
  const lossChartRef = useRef<EChartHandle>(null)
  const vecChartRef = useRef<EChartHandle>(null)
  // 向量演化自动播放
  useEffect(() => {
    if (!visible || !result || !playingVec) return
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
  }, [result, playingVec, visible])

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
        axisLabel: {
          color: COLORS.muted,
          fontSize: 11,
          fontFamily: FONT_NUM,
          formatter: (v: number) => v.toFixed(2),
        },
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
          areaStyle: { color: 'rgba(37, 101, 216, 0.08)' },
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
        formatter: (p: any) =>
          `<b>${p.data.word}</b><br/>第 ${snap.epoch} 轮坐标：(${p.value[0].toFixed(2)}, ${p.value[1].toFixed(2)})`,
      },
      xAxis: {
        type: 'value',
        min: +(minX - dx).toFixed(4),
        max: +(maxX + dx).toFixed(4),
        axisLine: { show: true, lineStyle: { color: COLORS.lineStrong } },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { lineStyle: { color: '#ebeff6' } },
      },
      yAxis: {
        type: 'value',
        min: +(minY - dy).toFixed(4),
        max: +(maxY + dy).toFixed(4),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { lineStyle: { color: '#ebeff6' } },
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
  const shownInfo =
    startInfo ??
    (result
      ? {
          vocab_size: result.vocab_size,
          tokens: result.tokens,
          sentences: result.sentences,
          epochs: result.config.epochs,
        }
      : null)

  return (
    <div className="legacy train-body">
      <p className="note">
        {config.dim} 维　窗口 {config.window}　负采样 {config.negatives}　学习率 {config.lr}
      </p>
      {status === 'error' && <ErrorNote message={run.message || '训练失败'} />}
      {status === 'cancelled' && <p className="inline-notice">{run.message || '已停止训练'}</p>}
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
                <span className="vec-epoch">
                  第 {result.snapshots[Math.min(snapIndex, result.snapshots.length - 1)]?.epoch ?? 0} 轮
                </span>
              </div>
            </div>
          )}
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
              首轮 → 末轮损失{' '}
              <b>
                {format3(result.first_loss, 4)} → {format3(result.final_loss, 4)}
              </b>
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
    </div>
  )
}
