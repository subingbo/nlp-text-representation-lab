import { useTool } from '../../components/Workspace'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, FileText, Play, RotateCcw, Upload } from 'lucide-react'
import { apiPost, errorMessage, formatInt } from '../../api'
import type { PreprocessResult } from '../../types'
import { useNavigate } from 'react-router-dom'
import { LabColumns } from '../../components/LabColumns'
import {
  EChart,
  ErrorNote,
  ExportButton,
  Formula,
  Loading,
  Panel,
  SideNote,
  type EChartHandle,
} from '../../components/ui'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'

const DEFAULT_TEXT = '行者抡起金箍棒，八戒在旁大声喝彩。'
const EXAMPLES = [
  '行者抡起金箍棒，八戒在旁大声喝彩。',
  '公园里的花开了，特别香。',
  '今天的阳光非常刺眼，我睁不开眼。',
]

export function PreprocessLab() {
  const { visible } = useTool()
  const navigate = useNavigate()
  const [input, setInput] = useState(DEFAULT_TEXT)
  const [keepStop, setKeepStop] = useState(false)
  const [keepPunct, setKeepPunct] = useState(false)
  const [result, setResult] = useState<PreprocessResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const seqRef = useRef(0)
  const didInit = useRef(false)
  const chartRef = useRef<EChartHandle>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const analyze = useCallback(
    async (text: string, opts?: { keepStop?: boolean; keepPunct?: boolean }) => {
      const clean = text.trim()
      if (!clean) {
        setError('请先输入一句话或一段文本')
        return
      }
      const seq = ++seqRef.current
      setLoading(true)
      setError(null)
      try {
        const res = await apiPost<PreprocessResult>('/preprocess', {
          text: clean,
          keep_stopwords: opts?.keepStop ?? keepStop,
          keep_punct: opts?.keepPunct ?? keepPunct,
        })
        if (seq === seqRef.current) setResult(res)
      } catch (err) {
        if (seq === seqRef.current) setError(errorMessage(err))
      } finally {
        if (seq === seqRef.current) setLoading(false)
      }
    },
    [keepStop, keepPunct],
  )

  useEffect(() => {
    if (!visible) return
    // 从首页“用这句话做实验”带过来的句子优先；其余情况使用默认示例
    let incoming = ''
    try {
      incoming = sessionStorage.getItem('cijian_work_sentence') || ''
      if (incoming) sessionStorage.removeItem('cijian_work_sentence')
    } catch {
      /* ignore */
    }
    if (didInit.current && !incoming.trim()) return
    didInit.current = true
    setKeepStop(false)
    setKeepPunct(false)
    const text = incoming.trim() || DEFAULT_TEXT
    if (incoming.trim()) setInput(text)
    analyze(text, { keepStop: false, keepPunct: false })
  }, [visible])

  const onToggleStop = (checked: boolean) => {
    setKeepStop(checked)
    analyze(input, { keepStop: checked, keepPunct: keepPunct })
  }
  const onTogglePunct = (checked: boolean) => {
    setKeepPunct(checked)
    analyze(input, { keepStop: keepStop, keepPunct: checked })
  }

  const onFile = async (file: File | undefined) => {
    if (!file) return
    setNotice(null)
    if (!/\.(txt|md|csv)$/i.test(file.name)) {
      setNotice('请选择 .txt / .md / .csv 文本文件')
      return
    }
    try {
      const raw = await file.text()
      const clipped = raw.replace(/\s+/g, ' ').trim().slice(0, 4000)
      if (!clipped) {
        setNotice('文件内容为空')
        return
      }
      setInput(clipped)
      if (raw.length > 4000) setNotice(`文件较长，已截取前 4000 个字符用于实时演示。`)
      analyze(clipped)
    } catch {
      setNotice('读取文件失败，请确认它是 UTF-8 编码的纯文本文件')
    } finally {
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const chartOption = useMemo(() => {
    const rows = (result?.top_words ?? []).slice(0, 8)
    const max = Math.max(...rows.map((r) => r.count), 1)
    return {
      animationDuration: 420,
      grid: { left: 8, right: 34, top: 6, bottom: 4, containLabel: true },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(24,35,30,0.04)' } },
        formatter: (params: any) => `${params[0].name}<br/>出现 <b>${params[0].value}</b> 次`,
      },
      xAxis: { type: 'value', max, show: false },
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
          data: rows.map((r) => r.count),
          barWidth: 14,
          itemStyle: { color: COLORS.teal, borderRadius: [0, 7, 7, 0] },
          label: {
            show: true,
            position: 'right',
            color: COLORS.inkSoft,
            fontFamily: FONT_NUM,
            fontSize: 11.5,
          },
          showBackground: true,
          backgroundStyle: { color: '#ebeff6', borderRadius: 7 },
        },
      ],
    }
  }, [result])

  const removed = result?.removed ?? []
  const hasResult = Boolean(result && !loading)

  return (
    <LabColumns
      controls={
        <div className="toggle-row">
          <label className="switch">
            <input type="checkbox" checked={keepStop} onChange={(e) => onToggleStop(e.target.checked)} />
            <span className="switch-track" />
            <span>保留停用词</span>
          </label>
          <label className="switch">
            <input type="checkbox" checked={keepPunct} onChange={(e) => onTogglePunct(e.target.checked)} />
            <span className="switch-track" />
            <span>保留标点</span>
          </label>
        </div>
      }
      reset={() => {
        setKeepStop(false)
        setKeepPunct(false)
        analyze(input, { keepStop: false, keepPunct: false })
      }}
      notes={
        <SideNote
          eyebrow="原理说明"
          title="分词与预处理"
          footer={<span>观察点：打开“保留停用词”再处理一次，看看词表大小和后续窗口里的上下文发生了什么变化。</span>}
        >
          <p>
            计算机看到的不是“句子”，而是一串符号。中文没有天然空格，所以要先用 <b>jieba 分词</b>把句子切成词元。
          </p>
          <Formula label="处理链">原文 → 分句 → 分词 → 过滤 → 词表 ID</Formula>
          <ul className="note-list">
            <li>
              <b>分句</b>：按句号、问号、感叹号、分号或换行切开，保留句子边界。
            </li>
            <li>
              <b>分词</b>：jieba 基于前缀词典构造候选词，再用动态规划找切分路径；未登录词由 HMM 发现。
            </li>
            <li>
              <b>过滤</b>：标点与高频虚词（“的、了、在……”）通常不携带主题信息；它们不会消失，而是显示在灰色标签里。
            </li>
            <li>
              <b>词表</b>：每个保留下来的词对应一个整数 ID，这就是后面所有模型的输入。
            </li>
          </ul>
          <p className="note-quiet">
            参数面板中的“保留停用词 /
            保留标点”是真实开关：切到开启后，停用词和标点会重新进入词元序列，后续窗口与样本也会随之改变。
          </p>
        </SideNote>
      }
    >
      <Panel
        title="输入文本"
        hint="输入一句话或一小段中文，也可以上传 .txt 文件；切换选项会重新计算。"
        action={
          <button
            type="button"
            className="btn btn-quiet btn-sm"
            onClick={() => {
              setInput(DEFAULT_TEXT)
              setKeepStop(false)
              setKeepPunct(false)
              setNotice(null)
              analyze(DEFAULT_TEXT, { keepStop: false, keepPunct: false })
            }}
          >
            <RotateCcw size={14} /> 恢复默认
          </button>
        }
      >
        <textarea
          className="text-input"
          rows={3}
          value={input}
          maxLength={4000}
          onChange={(e) => setInput(e.target.value)}
          placeholder="输入一句话或一小段中文……"
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
              e.preventDefault()
              analyze(input)
            }
          }}
        />
        <div className="control-row control-row-wrap">
          <div className="chip-row">
            <span className="control-label">示例</span>
            {EXAMPLES.map((ex) => (
              <button
                key={ex}
                type="button"
                className={`example-chip ${input === ex ? 'on' : ''}`}
                onClick={() => {
                  setInput(ex)
                  setNotice(null)
                  analyze(ex)
                }}
              >
                {ex.length > 13 ? ex.slice(0, 12) + '…' : ex}
              </button>
            ))}
          </div>
          <div className="row-end">
            <input
              ref={fileRef}
              type="file"
              accept=".txt,.md,.csv,text/plain"
              className="visually-hidden"
              id="corpus-file"
              onChange={(e) => onFile(e.target.files?.[0])}
            />
            <label htmlFor="corpus-file" className="btn btn-ghost btn-sm upload-label">
              <Upload size={14} /> 上传 .txt
            </label>
            <button type="button" className="btn btn-primary" onClick={() => analyze(input)} disabled={loading}>
              <Play size={14} fill="currentColor" /> 开始处理
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm forward-text"
              disabled={!input.trim()}
              onClick={() => navigate('/labs/window', { state: { sentence: input, keepStop, keepPunct } })}
            >
              用于滑动窗口
              <ArrowRight size={15} />
            </button>
          </div>
        </div>
        {notice && <p className="inline-notice">{notice}</p>}
        {error && <ErrorNote message={error} onRetry={() => analyze(input)} />}
      </Panel>

      <Panel title="处理结果" hint="按“原文 → 分句 → 分词 → 过滤 → 词表”的顺序展示。" collapsible>
        {loading && !result && <Loading label="正在分句、分词并统计词频…" />}
        {result && (
          <div className={loading ? 'is-refreshing' : ''}>
            <div className="step-chain" aria-label="处理步骤统计">
              <div className="step-node">
                <em>原文</em>
                <b>{formatInt(result.stats.chars)}</b>
                <span>字符</span>
              </div>
              <ArrowRight size={15} className="step-arrow" />
              <div className="step-node">
                <em>分句</em>
                <b>{formatInt(result.stats.sentences)}</b>
                <span>句</span>
              </div>
              <ArrowRight size={15} className="step-arrow" />
              <div className="step-node">
                <em>分词</em>
                <b>{formatInt(result.stats.raw_tokens)}</b>
                <span>个词元</span>
              </div>
              <ArrowRight size={15} className="step-arrow" />
              <div className="step-node step-node-accent">
                <em>过滤后保留</em>
                <b>{formatInt(result.stats.kept_tokens)}</b>
                <span>个词元</span>
              </div>
              <ArrowRight size={15} className="step-arrow" />
              <div className="step-node">
                <em>词表</em>
                <b>{formatInt(result.stats.unique)}</b>
                <span>个不同词</span>
              </div>
            </div>

            <div className="sent-list">
              {result.sentences.map((s, si) => (
                <div className="sent-row" key={si}>
                  <span className="sent-no">句 {si + 1}</span>
                  <div className="sent-content">
                    <p className="sent-raw">{s.text}</p>
                    <div className="token-row">
                      {s.tokens.length ? (
                        s.tokens.map((t, ti) => (
                          <span
                            key={ti}
                            className={`tok tok-kept ${keepPunct && !/[\u4e00-\u9fffA-Za-z0-9]/.test(t) ? 'tok-punct' : ''}`}
                          >
                            {t}
                          </span>
                        ))
                      ) : (
                        <span className="muted-text">（过滤后没有保留词元）</span>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <div className="removed-block">
              <div className="subhead">
                <FileText size={15} />
                <span>被过滤的词</span>
                <span className="subhead-count">{formatInt(result.stats.removed_tokens)} 个</span>
              </div>
              {removed.length === 0 ? (
                <p className="muted-text">当前选项下没有被过滤的词元。</p>
              ) : (
                <div className="removed-chips">
                  {removed.map((r) => (
                    <span
                      key={`${r.reason}-${r.token}`}
                      className={`removed-chip ${r.reason === '停用词' ? 'is-stop' : ''}`}
                      title={`${r.reason} · 出现 ${r.count} 次`}
                    >
                      {r.token === ' ' ? '空格' : r.token}
                      {r.count > 1 && <em>×{r.count}</em>}
                    </span>
                  ))}
                </div>
              )}
              {removed.length > 0 && (
                <p className="removed-legend">
                  <i className="dot dot-slate" /> 灰色 = 标点与空白
                  <i className="dot dot-teal" style={{ marginLeft: 14 }} /> 蓝色 = 停用词
                </p>
              )}
            </div>
          </div>
        )}
      </Panel>

      {hasResult && result && result.top_words.length > 0 && (
        <Panel
          title="词频统计"
          hint="展开查看每个词出现了多少次。"
          collapsible
          defaultOpen={false}
          action={<ExportButton onClick={() => chartRef.current?.exportPng('词频统计')} />}
        >
          <div className={loading ? 'is-refreshing' : ''}>
            <EChart
              ref={chartRef}
              option={chartOption}
              height={Math.max(170, result.top_words.slice(0, 8).length * 34 + 30)}
            />
            <div className="inline-stats">
              <span>
                保留 <b>{formatInt(result.stats.kept_tokens)}</b> 个词元
              </span>
              <span>
                其中 <b>{formatInt(result.stats.removed_tokens)}</b> 个被过滤
              </span>
              <span>
                不同词 <b>{formatInt(result.stats.unique)}</b> 个
              </span>
              {result.stats.raw_tokens > 0 && (
                <span>
                  保留率 <b>{Math.round((result.stats.kept_tokens / result.stats.raw_tokens) * 100)}%</b>
                </span>
              )}
            </div>
          </div>
        </Panel>
      )}
    </LabColumns>
  )
}
