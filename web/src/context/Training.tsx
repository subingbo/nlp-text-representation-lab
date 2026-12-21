import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { apiPost, errorMessage } from '../api'
import type { TrainResult } from '../pages/labs/CbowTrainPanel'

export interface Config {
  algorithm: 'cbow' | 'sg'
  corpus: string
  dim: number
  epochs: number
  window: number
  negatives: number
  lr: number
}

export interface Run {
  id: string
  created: number
  config: Config
  source: string
  status: 'running' | 'done' | 'error' | 'cancelled'
  losses: number[]
  result?: TrainResult
  message?: string
  vocab_size?: number
  tokens?: number
}
export const statusNames = { running: '训练中', done: '训练完成', error: '训练失败', cancelled: '已取消' }
export const modelName = (algo: string) => (algo === 'cbow' ? 'CBOW' : 'Skip-Gram')

function useSession() {
  const [runs, setRuns] = useState<Run[]>([])
  const [starting, setStarting] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [notice, setNotice] = useState('')
  const stream = useRef<EventSource | null>(null)
  const lock = useRef(false)
  const [selected, select] = useState('')
  const [tab, changeTab] = useState('network')
  const current = runs[0] as Run | undefined
  const viewed = runs.find((r) => r.id === selected)
  function view(id: string) {
    select(id)
    changeTab('curve')
  }
  useEffect(() => () => stream.current?.close(), [])
  useEffect(() => {
    if (!notice) return
    const timer = setTimeout(() => setNotice(''), 4200)
    return () => clearTimeout(timer)
  }, [notice])

  async function start(config: Config, source: string) {
    if (lock.current) return
    lock.current = true
    setStarting(true)
    setNotice('')
    try {
      const { job_id: id } = await apiPost<{ job_id: string }>('/train', config)
      const es = new EventSource('/api/train/' + id + '/events')
      stream.current = es
      setRuns((previous) => [
        { id, config, source, losses: [], created: Date.now(), status: 'running' },
        ...previous,
      ])
      view(id)
      const update = (patch: (r: Run) => Partial<Run>) => {
        setRuns((previous) => previous.map((r) => (r.id === id ? { ...r, ...patch(r) } : r)))
      }
      function finish(status: Run['status'], message?: string, result?: TrainResult) {
        es.close()
        stream.current = null
        lock.current = false
        setStopping(false)
        update((r) => ({ status, message, result, losses: result?.loss_history ?? r.losses }))
        setNotice(message || 'Word2Vec · ' + statusNames[status])
      }
      es.onmessage = (event) => {
        if (stream.current !== es) return
        const data = JSON.parse(event.data)
        switch (data.type) {
          case 'start':
            update(() => ({ vocab_size: data.vocab_size, tokens: data.tokens }))
            break
          case 'epoch':
            // 断线重连时后端从头发送，已收到的轮次不应重复计入。
            update((r) => (data.epoch > r.losses.length ? { losses: [...r.losses, data.loss] } : {}))
            break
          case 'done':
            finish('done', undefined, data.result)
            break
          case 'cancelled':
            finish('cancelled', data.message)
            break
          case 'error':
            finish('error', data.message)
            break
        }
      }
      es.onerror = () => {
        if (stream.current !== es) return
        if (es.readyState === EventSource.CLOSED) finish('error', '训练连接已关闭，请检查服务后重试。')
        else setNotice('正在重新连接训练任务…')
      }
    } catch (err) {
      lock.current = false
      throw err
    } finally {
      setStarting(false)
    }
  }
  async function cancel() {
    if (!current || current.status !== 'running' || stopping) return
    setStopping(true)
    try {
      await apiPost('/train/' + current.id + '/cancel')
    } catch (err) {
      setStopping(false)
      setNotice(errorMessage(err))
    }
  }
  return { start, cancel, starting, stopping, runs, current, viewed, view, tab, changeTab, notice }
}

const Training = createContext<ReturnType<typeof useSession> | null>(null)
export function TrainingProvider({ children }: { children: ReactNode }) {
  return <Training.Provider value={useSession()}>{children}</Training.Provider>
}
export function useTraining() {
  const context = useContext(Training)
  if (!context) throw new Error('Missing training provider')
  return context
}
