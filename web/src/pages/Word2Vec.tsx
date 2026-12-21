import { useEffect, useState } from 'react'
import { ArrowRight, ChevronDown, Download, Play, SlidersHorizontal, Square } from 'lucide-react'
import { Link } from 'react-router-dom'
import { apiGet, apiPost, errorMessage } from '../api'
import { useTraining, modelName, statusNames } from '../context/Training'
import { Choice, Range, Workspace, useTool } from '../components/Workspace'
import { CbowTrainPanel } from './labs/CbowTrainPanel'
import { CbowLab } from './labs/CbowLab'
import { WordGraph } from './WordGraph'
import type { Meta, Neighbor } from '../types'
import { EChart, ErrorNote } from '../components/ui'
import { useDemo } from '../context/DemoContext'

interface Preset {
  id: string
  name: string
  corpus: string
  tokens: number
}
const dimensions = [16, 32, 64]
const defaults = { dim: 32, window: 3, epochs: 30, negatives: 5, lr: 0.01, algorithm: 'cbow' as 'cbow' | 'sg' }
function TrainingForm({ resetKey }: { resetKey: number }) {
  const { start, starting, cancel, stopping, current } = useTraining()
  const { dismiss } = useTool()
  const [presets, setPresets] = useState<Preset[]>([])
  const [source, setSource] = useState('xiyouji')
  const [text, setText] = useState('')
  const [cfg, setCfg] = useState(defaults)
  const [error, setError] = useState('')
  const [presetError, setPresetError] = useState('')
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    setCfg(defaults)
    setError('')
  }, [resetKey])
  const running = current?.status === 'running'
  useEffect(() => {
    let alive = true
    setPresetError('')
    apiGet<{ presets: Preset[] }>('/train/presets')
      .then((r) => {
        if (alive) setPresets(r.presets)
      })
      .catch((e) => {
        if (alive) setPresetError(errorMessage(e))
      })
    return () => {
      alive = false
    }
  }, [retry])
  const preset = presets.find((p) => p.id === source)
  async function submit() {
    setError('')
    const corpus = source === 'custom' ? text : preset?.corpus
    if (!corpus?.trim()) {
      setError('请先填写语料，至少两句、24 个有效词。')
      return
    }
    try {
      await start({ ...cfg, corpus }, preset?.name ?? '自定义语料')
      dismiss()
    } catch (e) {
      setError(errorMessage(e))
    }
  }
  return (
    <>
      <label htmlFor="corpus">训练语料</label>
      <select
        id="corpus"
        value={source}
        onChange={(e) => {
          setSource(e.target.value)
          setError('')
        }}
      >
        {!presets.length && (
          <option value="xiyouji" disabled>
            {presetError ? '预置语料不可用' : '读取中…'}
          </option>
        )}
        {presets.map((p) => (
          <option key={p.id} value={p.id}>
            {p.id === 'xiyouji' ? '《西游记》选段' : p.name}
          </option>
        ))}
        <option value="custom">自定义语料</option>
      </select>
      {presetError && <ErrorNote message={presetError} onRetry={() => setRetry((n) => n + 1)} />}
      {source === 'custom' && (
        <textarea
          rows={5}
          maxLength={6000}
          value={text}
          onChange={(e) => setText(e.target.value)}
          aria-label="自定义语料"
          placeholder="粘贴中文语料，至少两句、24 个有效词。"
        />
      )}
      <Choice
        title="训练算法"
        values={['CBOW', 'Skip-Gram']}
        index={cfg.algorithm === 'cbow' ? 0 : 1}
        change={(i) => setCfg({ ...cfg, algorithm: i ? 'sg' : 'cbow' })}
      />
      <Choice
        title="向量维度"
        values={dimensions}
        index={dimensions.indexOf(cfg.dim)}
        change={(i) => setCfg({ ...cfg, dim: dimensions[i] })}
      />
      <Range title="窗口大小" min={1} max={4} value={cfg.window} change={(window) => setCfg({ ...cfg, window })} />
      <Range
        title="训练轮数"
        min={5}
        max={80}
        step={5}
        value={cfg.epochs}
        change={(epochs) => setCfg({ ...cfg, epochs })}
      />
      <details>
        <summary>
          <SlidersHorizontal size={16} />
          高级设置
          <ChevronDown size={16} />
        </summary>
        <Range
          title="负采样数量"
          min={1}
          max={8}
          value={cfg.negatives}
          change={(negatives) => setCfg({ ...cfg, negatives })}
        />
        <label htmlFor="rate">学习率</label>
        <select id="rate" value={cfg.lr} onChange={(e) => setCfg({ ...cfg, lr: +e.target.value })}>
          {[0.001, 0.01, 0.05, 0.1].map((v) => (
            <option key={v}>{v}</option>
          ))}
        </select>
      </details>
      {running ? (
        <button className="primary" disabled={stopping} onClick={cancel}>
          <Square size={14} fill="currentColor" />
          {stopping ? '正在取消…' : '停止训练'}
        </button>
      ) : (
        <button className="primary" onClick={submit} disabled={starting || (!preset && source !== 'custom')}>
          <Play size={15} fill="currentColor" />
          {starting ? '创建任务中…' : '开始训练'}
        </button>
      )}
      <div className="center note">
        {running
          ? '后台训练中 · 参数变更下次生效'
          : preset
            ? '本地训练 · 预置语料 ' + preset.tokens + ' 个词元'
            : '本地训练 · 最多 6,000 字'}
      </div>
      {error && <ErrorNote message={error} />}
    </>
  )
}

function useNeighbors(word: string, count: number) {
  const [items, setItems] = useState<Neighbor[]>([])
  const [error, setError] = useState('')
  const [retry, reload] = useState(0)
  useEffect(() => {
    let alive = true
    setError('')
    setItems([])
    apiPost<{ neighbors: Neighbor[] }>('/embedding/neighbors', { model: 'cbow', word, top_k: count })
      .then((r) => {
        if (alive) setItems(r.neighbors)
      })
      .catch((e) => {
        if (alive) setError(errorMessage(e))
      })
    return () => {
      alive = false
    }
  }, [word, count, retry])
  return { items, error, reload: () => reload((n) => n + 1) }
}

function Neighbors({ word }: { word: string }) {
  const { items, error, reload } = useNeighbors(word, 5)
  return (
    <div id="near">
      <div className="row between">
        <div className="row">
          <h2>相似词</h2>
          <span className="target">{word}</span>
        </div>
        <Link className="lite" to={'/explore?word=' + encodeURIComponent(word)}>
          向量探索
          <ArrowRight size={15} />
        </Link>
      </div>
      {error ? (
        <ErrorNote message={error} onRetry={reload} />
      ) : (
        <div className="near-grid">
          {items.length
            ? items.map((item) => (
                <div className="resultcell" key={item.word}>
                  <b>{item.word}</b>
                  <span className="score">{item.score.toFixed(4)}</span>
                  <div className="track">
                    <i style={{ width: Math.max(0, item.score * 100) + '%' }} />
                  </div>
                </div>
              ))
            : '正在查询…'}
        </div>
      )}
      <div className="note" style={{ marginTop: 11 }}>
        按余弦相似度排序 · 前 5 个词
      </div>
    </div>
  )
}

const tabs = [
  ['network', '词向量关系'],
  ['curve', '训练曲线'],
  ['predict', '预测与查询'],
]
function saveCSV(rows: (number | string)[][], name: string) {
  const csv = rows.map((row) => row.map((v) => '"' + String(v).replace(/"/g, '""') + '"').join(',')).join('\r\n')
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' }))
  a.download = name + '.csv'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
export function Word2Vec() {
  const { viewed, tab, changeTab, view } = useTraining()
  const [word, setWord] = useState('金箍棒')
  const [pre, setPre] = useState<number[]>([])
  const [error, setError] = useState('')
  const [resetKey, reset] = useState(0)
  const [predictionOpened, openPrediction] = useState(false)
  const { active } = useDemo()
  const { visible } = useTool()
  useEffect(() => {
    if (active && visible) changeTab('predict')
  }, [active, visible, changeTab])
  useEffect(() => {
    if (tab === 'predict') openPrediction(true)
  }, [tab])
  useEffect(() => {
    apiGet<Meta>('/meta')
      .then((r) => setPre(r.models.cbow.meta.loss_history))
      .catch((e) => setError(errorMessage(e)))
  }, [])
  const run = tab === 'curve' ? viewed : undefined
  const losses = run ? run.losses : pre
  async function download() {
    try {
      if (tab === 'curve') saveCSV([['轮次', '损失'], ...losses.map((x, i) => [i + 1, x])], '训练损失')
      else {
        const data = await apiPost<{ neighbors: Neighbor[] }>('/embedding/neighbors', {
          model: 'cbow',
          word,
          top_k: 5,
        })
        saveCSV(
          [['查询词', '近邻', '余弦相似度'], ...data.neighbors.map((n) => [word, n.word, n.score])],
          word + '-相似词',
        )
      }
    } catch (e) {
      setError(errorMessage(e))
    }
  }
  return (
    <Workspace
      panelTitle="训练参数"
      reset={() => reset((i) => i + 1)}
      settings={<TrainingForm resetKey={resetKey} />}
    >
      <div className="row between">
        <div>
          <h1>Word2Vec</h1>
          <div className="meta">
            {run ? (
              <>
                {run.source}
                <i />
                {modelName(run.config.algorithm)}
                <i />
                {run.config.dim} 维<i />
                {statusNames[run.status]}
              </>
            ) : (
              <>
                预训练模型
                <i />
                {tab === 'predict' ? 'CBOW / Skip-Gram' : 'CBOW'}
                <i />
                《西游记》
                <i />
                128 维
              </>
            )}
          </div>
        </div>
        {tab !== 'predict' && (
          <button className="flat" disabled={tab === 'curve' && !losses.length} onClick={download}>
            <Download size={16} />
            导出
          </button>
        )}
      </div>
      <div className="tabs">
        {tabs.map(([key, title]) => (
          <button key={key} aria-pressed={tab === key} onClick={() => changeTab(key)}>
            {title}
          </button>
        ))}
      </div>
      {error && <ErrorNote message={error} />}
      <div hidden={tab !== 'network'}>
        <WordGraph selected={word} select={setWord} />
        <Neighbors key={word} word={word} />
      </div>
      {tab === 'curve' && (
        <>
          <div className="row between">
            <h2>{run ? '训练损失' : '预训练损失'}</h2>
            {run && (
              <button className="flat" onClick={() => view('')}>
                查看预训练曲线
              </button>
            )}
          </div>
          {run ? (
            <CbowTrainPanel key={run.id} run={run} />
          ) : (
            <>
              <div className="stats">
                <div>
                  <small>训练轮数</small>
                  <strong className="metric">{pre.length}</strong>
                </div>
                <div>
                  <small>最终损失</small>
                  <strong className="metric">{pre[pre.length - 1]?.toFixed(4)}</strong>
                </div>
              </div>
              <EChart
                option={{
                  tooltip: { trigger: 'axis' },
                  grid: { containLabel: true, left: 8, right: 20, top: 12, bottom: 22 },
                  xAxis: { type: 'category', data: pre.map((_, i) => i + 1) },
                  yAxis: { type: 'value' },
                  series: [
                    { name: 'Loss', type: 'line', data: pre, color: '#3478f6', areaStyle: { opacity: 0.07 } },
                  ],
                }}
              />
              <p className="note">横轴为训练轮次，纵轴为平均损失。点击「开始训练」可查看新任务的实时曲线。</p>
            </>
          )}
        </>
      )}
      {(predictionOpened || tab === 'predict') && (
        <div hidden={tab !== 'predict'}>
          <CbowLab />
        </div>
      )}
    </Workspace>
  )
}

export function HistoryPage() {
  const { runs, view } = useTraining()
  return (
    <Workspace>
      <h1>训练记录</h1>
      <p className="meta">仅保留本页会话中的训练任务，刷新或关闭页面后清空。</p>
      {!runs.length && (
        <section className="sheet">
          <h2>暂无训练记录</h2>
          <Link className="flat" to="/labs/cbow">
            前往 Word2Vec
            <ArrowRight size={15} />
          </Link>
        </section>
      )}
      {runs.map((run) => (
        <section className="sheet" key={run.id}>
          <div className="row between">
            <h2>
              {modelName(run.config.algorithm)} · {run.source}
            </h2>
            <span>{statusNames[run.status]}</span>
          </div>
          <div className="row between">
            <span className="quiet">
              {new Date(run.created).toLocaleTimeString()}　{run.config.dim} 维　{run.losses.length} /{' '}
              {run.config.epochs} 轮　{run.result && 'Loss ' + run.result.final_loss.toFixed(4)}
            </span>
            <Link className="flat" to="/labs/cbow" onClick={() => view(run.id)}>
              查看详情
              <ArrowRight size={15} />
            </Link>
          </div>
        </section>
      ))}
    </Workspace>
  )
}
