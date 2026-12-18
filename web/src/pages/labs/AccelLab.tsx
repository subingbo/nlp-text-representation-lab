import { useEffect, useMemo, useRef, useState } from 'react'
import { Calculator, Dices, GitBranch, RefreshCw, Sigma } from 'lucide-react'
import { apiGet, apiPost, errorMessage, format3, formatInt } from '../../api'
import type { Meta } from '../../types'
import { LabColumns } from '../../components/LabColumns'
import { EChart, ErrorNote, ExportButton, Formula, Loading, Panel, Segmented, SideNote, type EChartHandle } from '../../components/ui'
import { useDebouncedValue } from '../../hooks'
import { COLORS, FONT_BODY, FONT_NUM, tooltipBase } from '../../lib/theme'

interface HuffNode {
  id: number
  freq: number
  word?: string | null
  left?: HuffNode
  right?: HuffNode
}

interface HuffData {
  root: HuffNode
  codes: Record<string, { code: string; depth: number }>
  selected: string
  selected_code: string
  selected_depth: number
  selected_path_ids: number[]
  avg_depth: number
  max_depth: number
  total_freq: number
  source: 'builtin' | 'custom'
  title: string
  note: string
  words: string[]
  freqs: Record<string, number>
  demo_note: string
  full_huffman: null | {
    avg_depth: number
    max_depth: number
    entropy: number | null
    total_freq: number
    V: number
    log2_v: number
    selected_word: null | { word: string; freq: number; code: string; depth: number }
  }
}

interface NegData {
  model: 'sg' | 'cbow'
  center?: string
  context_used?: string[]
  context_unknown?: string[]
  positive: { word: string; freq: number; score: number; sigmoid: number; loss: number; is_positive: boolean }
  negatives: { word: string; freq: number; score: number; sigmoid: number; loss: number; is_positive: boolean }[]
  K: number
  total_loss: number
  loss_formula: string
  note: string
}

const CUSTOM_HUFF_EXAMPLE =
  '行者抡起金箍棒，八戒在旁大声喝彩；师父赶路，行者回头笑，八戒挑担，师父下马，行者上前，八戒大叫，行者大笑，八戒拍手，师父点头。'

// ---------------------------------------------------------------------------
// Huffman 树 SVG 布局
// ---------------------------------------------------------------------------
interface LaidNode {
  id: number
  x: number
  y: number
  depth: number
  freq: number
  word: string | null
  isLeaf: boolean
  isPath: boolean
}

interface LaidEdge {
  id: string
  x1: number
  y1: number
  x2: number
  y2: number
  midY: number
  path: boolean
  bit: string
}

function layoutHuffman(data: HuffData) {
  const pathIds = new Set(data.selected_path_ids)
  const leafCount = Object.keys(data.codes).length
  const width = 1040
  const padX = 56
  const usable = width - padX * 2
  const step = leafCount > 1 ? usable / (leafCount - 1) : 0
  const top = 30
  const levelGap = 47
  let leafIndex = 0
  let maxDepth = 0
  const nodes: LaidNode[] = []
  const edges: LaidEdge[] = []

  const walk = (node: HuffNode, depth: number): LaidNode => {
    maxDepth = Math.max(maxDepth, depth)
    const isLeaf = !node.left && !node.right
    const y = top + depth * levelGap
    if (isLeaf) {
      const x = leafCount === 1 ? width / 2 : padX + leafIndex * step
      leafIndex += 1
      const laid: LaidNode = {
        id: node.id,
        x,
        y,
        depth,
        freq: node.freq,
        word: node.word ?? '',
        isLeaf: true,
        isPath: pathIds.has(node.id),
      }
      nodes.push(laid)
      return laid
    }
    const left = walk(node.left as HuffNode, depth + 1)
    const right = walk(node.right as HuffNode, depth + 1)
    const laid: LaidNode = {
      id: node.id,
      x: (left.x + right.x) / 2,
      y,
      depth,
      freq: node.freq,
      word: null,
      isLeaf: false,
      isPath: pathIds.has(node.id),
    }
    nodes.push(laid)
    for (const [child, bit] of [
      [left, '0'],
      [right, '1'],
    ] as [LaidNode, string][]) {
      const y2 = child.isLeaf ? child.y - 13 : child.y
      edges.push({
        id: `${node.id}-${child.id}`,
        x1: laid.x,
        y1: y + 4,
        x2: child.x,
        y2,
        midY: (y + child.y) / 2,
        path: pathIds.has(node.id) && pathIds.has(child.id),
        bit,
      })
    }
    return laid
  }
  walk(data.root, 0)
  const height = top + maxDepth * levelGap + 72
  return { width, height, nodes, edges }
}

function HuffmanTree({ data, onPick }: { data: HuffData; onPick: (word: string) => void }) {
  const layout = useMemo(() => layoutHuffman(data), [data])
  const { width, height, nodes, edges } = layout
  return (
    <div className="huff-canvas">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Huffman 树，当前选中 ${data.selected}`}>
        {edges.map((e) => (
          <g key={e.id}>
            <path
              d={`M ${e.x1} ${e.y1} C ${e.x1} ${e.midY}, ${e.x2} ${e.midY}, ${e.x2} ${e.y2}`}
              fill="none"
              stroke={e.path ? COLORS.amber : '#CDD6D0'}
              strokeWidth={e.path ? 2.4 : 1.3}
              strokeLinecap="round"
            />
            {e.path && (
              <g>
                <circle cx={(e.x1 + e.x2) / 2} cy={e.midY} r={8.5} fill="#FFFFFF" stroke="#E8D4B4" />
                <text
                  x={(e.x1 + e.x2) / 2}
                  y={e.midY + 3.5}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontFamily={FONT_NUM}
                  fontWeight={700}
                  fill={COLORS.amber}
                >
                  {e.bit}
                </text>
              </g>
            )}
          </g>
        ))}
        {nodes.map((n) =>
          n.isLeaf ? (
            <g
              key={n.id}
              className="huff-leaf"
              onClick={() => n.word && onPick(n.word)}
              style={{ cursor: 'pointer' }}
            >
              <title>{`${n.word} · 词频 ${n.freq} · 编码 ${data.codes[n.word as string]?.code}（${data.codes[n.word as string]?.depth} 位）`}</title>
              <rect
                x={n.x - 29}
                y={n.y - 13}
                width={58}
                height={26}
                rx={8}
                fill={n.isPath ? COLORS.amber : '#FFFFFF'}
                stroke={n.isPath ? COLORS.amber : '#CFD8D2'}
                strokeWidth={n.isPath ? 1.5 : 1}
              />
              <text
                x={n.x}
                y={n.y + 4}
                textAnchor="middle"
                fontSize="12"
                fontWeight={n.isPath ? 700 : 600}
                fontFamily={FONT_BODY}
                fill={n.isPath ? '#FFFFFF' : COLORS.ink}
              >
                {n.word}
              </text>
              <text x={n.x} y={n.y + 26} textAnchor="middle" fontSize="9.5" fontFamily={FONT_NUM} fill={COLORS.muted}>
                {n.freq}
              </text>
            </g>
          ) : (
            <g key={n.id}>
              <title>{`内部节点 · 合并词频 ${n.freq}`}</title>
              <circle
                cx={n.x}
                cy={n.y}
                r={n.isPath ? 5.2 : 4.2}
                fill={n.isPath ? COLORS.amber : '#9BAAA4'}
                stroke="#FFFFFF"
                strokeWidth={1.5}
              />
            </g>
          ),
        )}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------------------
export function AccelLab() {
  const [meta, setMeta] = useState<Meta | null>(null)

  // 计算量
  const [V, setV] = useState(4183)
  const [K, setK] = useState(5)
  const debV = useDebouncedValue(V, 140)
  const debK = useDebouncedValue(K, 140)
  const [cost, setCost] = useState<any | null>(null)
  const [costLoading, setCostLoading] = useState(false)
  const [costError, setCostError] = useState<string | null>(null)
  const costSeq = useRef(0)

  useEffect(() => {
    apiGet<Meta>('/meta')
      .then((m) => setMeta(m))
      .catch(() => undefined)
  }, [])

  useEffect(() => {
    const seq = ++costSeq.current
    setCostLoading(true)
    setCostError(null)
    apiPost('/accel/cost', { V: debV, K: debK })
      .then((res) => {
        if (seq === costSeq.current) {
          setCost(res)
          setCostLoading(false)
        }
      })
      .catch((err) => {
        if (seq === costSeq.current) {
          setCostError(errorMessage(err))
          setCostLoading(false)
        }
      })
  }, [debV, debK])

  // Huffman
  const [hSource, setHSource] = useState<'builtin' | 'custom'>('builtin')
  const [customCorpus, setCustomCorpus] = useState(CUSTOM_HUFF_EXAMPLE)
  const [appliedCorpus, setAppliedCorpus] = useState(CUSTOM_HUFF_EXAMPLE)
  const [applyKey, setApplyKey] = useState(0)
  const [requestedWord, setRequestedWord] = useState<string | null>(null)
  const [huff, setHuff] = useState<HuffData | null>(null)
  const [hLoading, setHLoading] = useState(false)
  const [hError, setHError] = useState<string | null>(null)
  const hSeq = useRef(0)

  useEffect(() => {
    if (hSource === 'custom' && applyKey === 0) return
    const seq = ++hSeq.current
    setHLoading(true)
    setHError(null)
    if (requestedWord === null) setHuff(null)
    const body =
      hSource === 'builtin'
        ? { source: 'builtin', word: requestedWord ?? undefined }
        : { source: 'custom', word: requestedWord ?? undefined, corpus: appliedCorpus }
    apiPost<HuffData>('/accel/huffman', body)
      .then((res) => {
        if (seq === hSeq.current) {
          setHuff(res)
          setHLoading(false)
        }
      })
      .catch((err) => {
        if (seq === hSeq.current) {
          setHError(errorMessage(err))
          setHLoading(false)
        }
      })
    // customCorpus 只在点击“建树”时通过 applyKey 应用
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hSource, requestedWord, applyKey])

  const pickHuffWord = (word: string) => {
    if (huff?.selected === word) return
    setRequestedWord(word)
  }

  const switchHSource = (next: 'builtin' | 'custom') => {
    if (next === hSource) return
    setHSource(next)
    setRequestedWord(null)
    setHuff(null)
    setHError(null)
    if (next === 'custom') {
      setAppliedCorpus(customCorpus)
      setApplyKey((k) => k + 1)
    }
  }

  // 负采样
  const [negModel, setNegModel] = useState<'sg' | 'cbow'>('sg')
  const [centerInput, setCenterInput] = useState('行者')
  const [contextInput, setContextInput] = useState('八戒 保护 沙僧 教')
  const [positiveInput, setPositiveInput] = useState('师父')
  const [negK, setNegK] = useState(5)
  const [applied, setApplied] = useState({
    model: 'sg' as 'sg' | 'cbow',
    center: '行者',
    contextText: '八戒 保护 沙僧 教',
    positive: '师父',
    k: 5,
    seed: 7,
    nonce: 0,
  })
  const [neg, setNeg] = useState<NegData | null>(null)
  const [negLoading, setNegLoading] = useState(false)
  const [negError, setNegError] = useState<string | null>(null)
  const negSeq = useRef(0)
  const negChartRef = useRef<EChartHandle>(null)

  useEffect(() => {
    const seq = ++negSeq.current
    setNegLoading(true)
    setNegError(null)
    const payload: any = {
      model: applied.model,
      positive: applied.positive,
      k: applied.k,
      seed: applied.seed,
    }
    if (applied.model === 'sg') payload.center = applied.center
    else payload.context = applied.contextText.split(/[\s,，、]+/).filter(Boolean)
    apiPost<NegData>('/accel/negative', payload)
      .then((res) => {
        if (seq === negSeq.current) {
          setNeg(res)
          setNegLoading(false)
        }
      })
      .catch((err) => {
        if (seq === negSeq.current) {
          setNeg(null)
          setNegError(errorMessage(err))
          setNegLoading(false)
        }
      })
  }, [applied])

  const switchNegModel = (next: 'sg' | 'cbow') => {
    setNegModel(next)
    // 切到 CBOW 时如果默认词不在语境里，给出一组来自语料的真实上下文；否则保留用户输入
    const ctx = next === 'cbow' && !contextInput.trim() ? '八戒 保护 沙僧 教' : contextInput
    if (next === 'cbow' && !contextInput.trim()) setContextInput(ctx)
    setApplied((prev) => ({
      ...prev,
      model: next,
      center: centerInput,
      contextText: ctx,
      positive: positiveInput,
      nonce: prev.nonce + 1,
    }))
  }

  const applyNegForm = (newSeed?: number) => {
    setNegK(Number(negK))
    setApplied((prev) => ({
      model: negModel,
      center: centerInput,
      contextText: contextInput,
      positive: positiveInput,
      k: negK,
      seed: newSeed ?? prev.seed,
      nonce: prev.nonce + 1,
    }))
  }

  const shuffleNegatives = () => {
    const newSeed = Math.floor(Math.random() * 1_000_000_000)
    setApplied((prev) => ({
      model: negModel,
      center: centerInput,
      contextText: contextInput,
      positive: positiveInput,
      k: negK,
      seed: newSeed,
      nonce: prev.nonce + 1,
    }))
  }

  const onNegKChange = (value: number) => {
    setNegK(value)
    setApplied((prev) => ({
      model: negModel,
      center: centerInput,
      contextText: contextInput,
      positive: positiveInput,
      k: value,
      seed: prev.seed,
      nonce: prev.nonce + 1,
    }))
  }

  // 负采样分布图
  const nsTable = meta?.accel?.ns_table ?? []
  const nsOption = useMemo(() => {
    const rows = nsTable as { word: string; freq: number; raw_prob: number; pow_prob: number }[]
    return {
      animationDuration: 420,
      grid: { left: 12, right: 22, top: 32, bottom: 12, containLabel: true },
      legend: {
        top: 0,
        right: 0,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: { color: COLORS.inkSoft, fontSize: 11.5, fontFamily: FONT_BODY },
        data: ['原始词频占比', '0.75 次方抽样概率'],
      },
      tooltip: {
        ...tooltipBase,
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(23,35,31,0.04)' } },
        formatter: (params: any[]) => {
          const i = params[0].dataIndex
          const row = rows[i]
          return `<b>${row.word}</b> · 词频 ${formatInt(row.freq)}<br/>原始占比：<b>${(row.raw_prob * 100).toFixed(2)}%</b><br/>0.75 次方抽样：<b style="color:#F0BE7A">${(row.pow_prob * 100).toFixed(2)}%</b>`
        },
      },
      xAxis: {
        type: 'value',
        name: '占比 %',
        nameTextStyle: { color: COLORS.muted, fontSize: 11, fontFamily: FONT_BODY },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.muted, fontSize: 10.5, fontFamily: FONT_NUM, formatter: '{value}%' },
        splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' } },
      },
      yAxis: {
        type: 'category',
        inverse: true,
        data: rows.map((r) => r.word),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12, fontFamily: FONT_BODY, margin: 10 },
      },
      series: [
        {
          name: '原始词频占比',
          type: 'bar',
          barWidth: 10,
          barGap: '25%',
          data: rows.map((r) => Number((r.raw_prob * 100).toFixed(3))),
          itemStyle: { color: '#AEBAB4', borderRadius: [0, 5, 5, 0] },
        },
        {
          name: '0.75 次方抽样概率',
          type: 'bar',
          barWidth: 10,
          data: rows.map((r) => Number((r.pow_prob * 100).toFixed(3))),
          itemStyle: { color: COLORS.amber, borderRadius: [0, 5, 5, 0] },
        },
      ],
    }
  }, [nsTable])

  const full = huff?.full_huffman
  const selectedFull = full?.selected_word

  return (
    <LabColumns
      notes={
        <SideNote
          eyebrow="讲解卡 · 05"
          title="为什么大词表也训得动？"
          footer={<span>注意区分：演示树只取 16 个词现场建树，用于看清结构；全词表统计才是 4,183 个词完整 Huffman 树的真实数值。</span>}
        >
          <p>
            朴素 Softmax 每处理一个训练样本，都要为词表里所有 V 个词算分数并归一化，复杂度是 <b>O(V)</b>。词表一大，这一步就成了瓶颈。
          </p>
          <Formula label="朴素 Softmax">P(w | c) = exp(s_w) / Σⱼ exp(sⱼ)　→　O(V)</Formula>
          <ul className="note-list">
            <li>
              <b>层次 Softmax</b>：把所有词摆到一棵 Huffman 树的叶子上，每个词对应一条从根到叶的 0/1 路径。预测一个词只需沿路径做二分类，计算量降为路径长度 <b>O(log V)</b>。高频词靠近根，路径更短。
            </li>
            <li>
              <b>负采样</b>：不计算整个词表，只判断“正样本（真实上下文词）”和随机抽来的 K 个“负样本（噪声词）”，共 <b>K+1</b> 次二分类。优化目标：<span className="mono">log σ(v·w_pos) + Σ log σ(−v·w_neg)</span>。
            </li>
            <li>
              <b>0.75 次方</b>：负样本按 P(w) ∝ f(w)<sup>0.75</sup> 抽。比原始词频更平滑——压低“行者”这类超高频词，抬高低频词被抽到的机会。
            </li>
            <li>
              <b>代价</b>：两者都是对训练目标的近似，换来的是训练速度；层次 Softmax 的路径长度还取决于词的频率和树的形状。
            </li>
          </ul>
        </SideNote>
      }
    >
      {/* ------------------------------------------------ 计算量 */}
      <Panel
        eyebrow="第一步 · 算一笔账"
        title="每处理一个样本，要做多少次计算？"
        hint="拖动词表大小 V 和负样本数 K，对比三种输出层做法。柱形按线性比例绘制，所以后两根会短到几乎看不见——这正是差距。"
      >
        <div className="accel-sliders">
          <div className="slider-block">
            <div className="param-head">
              <label htmlFor="accel-v">词表大小 V</label>
              <b>{formatInt(V)}</b>
            </div>
            <input
              id="accel-v"
              type="range"
              min={1000}
              max={50000}
              step={1}
              value={V}
              onChange={(e) => setV(Number(e.target.value))}
              style={{ ['--fill' as any]: `${((V - 1000) / 49000) * 100}%` }}
            />
            <div className="range-ticks range-ticks-spread">
              <span>1,000</span>
              <span>25,000</span>
              <span>50,000</span>
            </div>
          </div>
          <div className="slider-block">
            <div className="param-head">
              <label htmlFor="accel-k">负样本个数 K</label>
              <b>{K}</b>
            </div>
            <input
              id="accel-k"
              type="range"
              min={1}
              max={15}
              step={1}
              value={K}
              onChange={(e) => setK(Number(e.target.value))}
              style={{ ['--fill' as any]: `${((K - 1) / 14) * 100}%` }}
            />
            <div className="range-ticks range-ticks-spread">
              <span>1</span>
              <span>8</span>
              <span>15</span>
            </div>
          </div>
        </div>

        {costError && <ErrorNote message={costError} />}
        {!cost && costLoading && <Loading label="正在计算…" />}
        {cost && (
          <div className={costLoading ? 'is-refreshing' : ''}>
            <div className="cost-bars">
              <div className="cost-row">
                <div className="cost-label">
                  <b>朴素 Softmax</b>
                  <span>整个词表逐个算指数</span>
                </div>
                <div className="cost-track">
                  <i className="cost-fill cost-naive" style={{ width: '100%' }} />
                </div>
                <div className="cost-num">{formatInt(cost.ops.naive)}</div>
              </div>
              <div className="cost-row">
                <div className="cost-label">
                  <b>层次 Softmax</b>
                  <span>走一条 Huffman 路径（平衡树参考）</span>
                </div>
                <div className="cost-track">
                  <i className="cost-fill cost-huff" style={{ width: `${Math.max(0.8, (cost.ops.huffman / cost.ops.naive) * 100)}%` }} />
                </div>
                <div className="cost-num">{formatInt(cost.ops.huffman)}</div>
              </div>
              <div className="cost-row">
                <div className="cost-label">
                  <b>负采样 K={cost.K}</b>
                  <span>1 个正样本 + {cost.K} 个负样本的二分类</span>
                </div>
                <div className="cost-track">
                  <i className="cost-fill cost-neg" style={{ width: `${Math.max(0.8, (cost.ops.negative / cost.ops.naive) * 100)}%` }} />
                </div>
                <div className="cost-num">{formatInt(cost.ops.negative)}</div>
              </div>
            </div>

            <div className="speedup-row">
              <div className="speedup-card">
                <em>层次 Softmax 计算量约降到</em>
                <b>
                  1 / {format3(cost.speedup.huffman, 1)}
                </b>
                <span>约 {format3(cost.speedup.huffman, 0)} 倍更少</span>
              </div>
              <div className="speedup-card speedup-accent">
                <em>负采样计算量约降到</em>
                <b>
                  1 / {format3(cost.speedup.negative, 1)}
                </b>
                <span>约 {format3(cost.speedup.negative, 0)} 倍更少</span>
              </div>
              <p className="cost-conclusion">{cost.conclusion}</p>
            </div>
          </div>
        )}
      </Panel>

      {/* ------------------------------------------------ Huffman 树 */}
      <Panel
        eyebrow="第二步 · 层次 Softmax"
        title="Huffman 树：高频词走近路，低频词走远路"
        hint="把词频当权重，每次合并最小的两棵树。点树叶（或下方词签）看它从根到叶的 0/1 路径。"
        action={
          <div className="panel-action-stack">
            <Segmented
              size="sm"
              ariaLabel="Huffman 词频来源"
              value={hSource}
              onChange={switchHSource}
              options={[
                { value: 'builtin', label: '西游记词频' },
                { value: 'custom', label: '用我输入的文本' },
              ]}
            />
          </div>
        }
      >
        {hSource === 'custom' && (
          <div className="custom-box custom-box-embedded">
            <div className="custom-box-head">
              <div>
                <strong>用一段自己的文本统计词频</strong>
                <span>取出现次数最多的 16 个实词建树；标点和停用词会被过滤。</span>
              </div>
              <div className="custom-box-actions">
                <button type="button" className="btn btn-quiet btn-sm" onClick={() => setCustomCorpus(CUSTOM_HUFF_EXAMPLE)}>
                  <RefreshCw size={14} /> 填入示例
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => {
                    setRequestedWord(null)
                    setAppliedCorpus(customCorpus)
                    setApplyKey((k) => k + 1)
                  }}
                  disabled={hLoading}
                >
                  <GitBranch size={14} /> 用这段文本建树
                </button>
              </div>
            </div>
            <textarea
              className="text-input"
              rows={2}
              value={customCorpus}
              onChange={(e) => setCustomCorpus(e.target.value)}
              maxLength={3000}
              placeholder="粘贴一段文字，至少包含 4 个不同的实词……"
            />
          </div>
        )}

        {hError && <ErrorNote message={hError} onRetry={() => setApplyKey((k) => k + 1)} />}
        {hLoading && !huff && <Loading label="正在按词频合并建树…" />}
        {huff && (
          <div className={hLoading ? 'is-refreshing' : ''}>
            <div className="huff-toolbar">
              <div className="chip-row chip-row-tight">
                {huff.words.map((word) => (
                  <button
                    key={word}
                    type="button"
                    className={`example-chip ${huff.selected === word ? 'on' : ''}`}
                    onClick={() => pickHuffWord(word)}
                  >
                    {word}
                  </button>
                ))}
              </div>
            </div>

            <HuffmanTree data={huff} onPick={pickHuffWord} />

            <div className="huff-detail">
              <div className="huff-selected">
                <div className="huff-selected-top">
                  <div>
                    <span className="eyebrow">当前选中</span>
                    <h4>{huff.selected}</h4>
                  </div>
                  <div className="huff-code" aria-label={`Huffman 编码 ${huff.selected_code}`}>
                    {huff.selected_code.split('').map((bit, i) => (
                      <span key={i}>{bit}</span>
                    ))}
                  </div>
                </div>
                <div className="huff-facts">
                  <div>
                    <em>词频</em>
                    <b>{formatInt(huff.freqs[huff.selected])}</b>
                  </div>
                  <div>
                    <em>演示树编码长度</em>
                    <b>{huff.selected_depth} 步</b>
                  </div>
                  <div>
                    <em>{full ? '全词表真实编码长度' : '树高 / 最大编码'}</em>
                    <b>{full ? (selectedFull ? `${selectedFull.depth} 步` : '—') : `${huff.max_depth} 步（最大）`}</b>
                  </div>
                </div>
                <p className="huff-path-text">
                  从根出发，{huff.selected_code.split('').join(' → ')}，共做 <b>{huff.selected_depth}</b> 次二分类就到达「{huff.selected}」。
                  {huff.codes && Object.values(huff.codes).some((c) => c.depth > huff.selected_depth) && (
                    <> 每片叶子深度不同：编码越长，走的路越多。</>
                  )}
                </p>
              </div>

              <div className="huff-stats">
                {full ? (
                  <>
                    <div className="eyebrow">全词表真实统计</div>
                    <div className="huff-stat-grid">
                      <div>
                        <span>词表 V</span>
                        <b>{formatInt(full.V)}</b>
                      </div>
                      <div>
                        <span>log₂V 参考</span>
                        <b>{full.log2_v.toFixed(2)}</b>
                      </div>
                      <div className="hl">
                        <span>平均路径长度（按词频加权）</span>
                        <b>{full.avg_depth.toFixed(2)}</b>
                      </div>
                      <div>
                        <span>最长编码</span>
                        <b>{full.max_depth} 步</b>
                      </div>
                    </div>
                    <p className="panel-footnote">
                      真实词频很偏斜（“行者”出现 4,046 次，很多词只出现 10 次），所以 4,183 个词的 Huffman 树平均路径是{' '}
                      <b>{full.avg_depth.toFixed(2)}</b>，而不是简单的 ⌈log₂V⌉ = {Math.ceil(full.log2_v)}；上方的“计算量对比”使用平衡树参考值做统一估算。
                    </p>
                  </>
                ) : (
                  <>
                    <div className="eyebrow">本次输入文本的树</div>
                    <div className="huff-stat-grid">
                      <div>
                        <span>建树词数</span>
                        <b>{huff.words.length}</b>
                      </div>
                      <div className="hl">
                        <span>平均路径长度（按词频加权）</span>
                        <b>{huff.avg_depth.toFixed(2)}</b>
                      </div>
                      <div>
                        <span>最长编码</span>
                        <b>{huff.max_depth} 步</b>
                      </div>
                      <div>
                        <span>总词频</span>
                        <b>{formatInt(huff.total_freq)}</b>
                      </div>
                    </div>
                    <p className="panel-footnote">{huff.demo_note}</p>
                  </>
                )}
              </div>
            </div>
            <p className="panel-footnote huff-note">{huff.note}</p>
          </div>
        )}
      </Panel>

      {/* ------------------------------------------------ 负采样计算 */}
      <Panel
        eyebrow="第三步 · 负采样"
        title="抽 K 个负样本，用真实权重算一次损失"
        hint="中心词 / 上下文来自输入，负样本按 f(w)^0.75 随机抽取；所有得分和损失都由预训练模型权重真实计算。"
      >
        <div className="neg-form">
          <div className="config-block">
            <span className="control-label">模型</span>
            <Segmented
              size="sm"
              ariaLabel="负采样演示模型"
              value={negModel}
              onChange={switchNegModel}
              options={[
                { value: 'sg', label: 'Skip-Gram' },
                { value: 'cbow', label: 'CBOW' },
              ]}
            />
          </div>
          {negModel === 'sg' ? (
            <div className="neg-input-item">
              <label htmlFor="neg-center">中心词</label>
              <input
                id="neg-center"
                className="text-input text-input-single"
                value={centerInput}
                onChange={(e) => setCenterInput(e.target.value)}
                maxLength={12}
                placeholder="例如：行者"
              />
            </div>
          ) : (
            <div className="neg-input-item neg-input-wide">
              <label htmlFor="neg-context">上下文词（空格分隔）</label>
              <input
                id="neg-context"
                className="text-input text-input-single"
                value={contextInput}
                onChange={(e) => setContextInput(e.target.value)}
                maxLength={40}
                placeholder="例如：八戒 保护 沙僧 教"
              />
            </div>
          )}
          <div className="neg-input-item">
            <label htmlFor="neg-pos">{negModel === 'sg' ? '正样本（上下文词）' : '正样本（要预测的中心词）'}</label>
            <input
              id="neg-pos"
              className="text-input text-input-single"
              value={positiveInput}
              onChange={(e) => setPositiveInput(e.target.value)}
              maxLength={12}
              placeholder="例如：师父"
            />
          </div>
          <button type="button" className="btn btn-primary" onClick={() => applyNegForm()} disabled={negLoading}>
            <Calculator size={15} /> 采样并计算
          </button>
        </div>

        <div className="neg-k-row">
          <label htmlFor="neg-k" className="control-label">
            负样本个数 K
          </label>
          <input
            id="neg-k"
            type="range"
            min={1}
            max={8}
            step={1}
            value={negK}
            onChange={(e) => onNegKChange(Number(e.target.value))}
            style={{ ['--fill' as any]: `${((negK - 1) / 7) * 100}%` }}
          />
          <span className="range-value">K = {negK}</span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={shuffleNegatives} disabled={negLoading}>
            <Dices size={14} /> 换一组负样本
          </button>
        </div>

        {negError && <ErrorNote message={negError} />}
        {negLoading && !neg && <Loading label="正在抽样并计算 sigmoid 与损失…" />}
        {neg && (
          <div className={negLoading ? 'is-refreshing' : ''}>
            <div className="neg-summary">
              <div>
                <span className="eyebrow">本次损失</span>
                <b className="neg-total">{neg.total_loss.toFixed(4)}</b>
                <span className="formula-inline">{neg.loss_formula}</span>
              </div>
              <div className="neg-ctx-summary">
                {neg.model === 'sg' ? (
                  <span>
                    中心词 <b className="text-amber">{neg.center}</b> · 正样本 <b className="text-teal">{neg.positive.word}</b>
                  </span>
                ) : (
                  <span>
                    上下文{' '}
                    {neg.context_used?.map((t) => (
                      <span key={t} className="word-chip chip-ctx">
                        {t}
                      </span>
                    ))}
                    {neg.context_unknown && neg.context_unknown.length > 0 && (
                      <em className="unknown-text">未登录词已忽略：{neg.context_unknown.join('、')}</em>
                    )}
                    <span style={{ marginLeft: 10 }}>
                      正样本 <b className="text-teal">{neg.positive.word}</b>
                    </span>
                  </span>
                )}
              </div>
            </div>

            <div className="neg-cards">
              <div className="neg-card neg-card-pos">
                <div className="neg-card-head">
                  <span className="neg-badge neg-badge-pos">正样本 · 标签 1</span>
                  <b className="neg-word">{neg.positive.word}</b>
                  <span className="neg-freq">词频 {formatInt(neg.positive.freq)}</span>
                </div>
                <div className="neg-metrics">
                  <div>
                    <em>点积得分 s</em>
                    <b>{neg.positive.score.toFixed(3)}</b>
                  </div>
                  <div>
                    <em>σ(s)</em>
                    <b>{neg.positive.sigmoid.toFixed(4)}</b>
                  </div>
                  <div>
                    <em>损失 −log σ(s)</em>
                    <b>{neg.positive.loss.toFixed(4)}</b>
                  </div>
                </div>
              </div>

              {neg.negatives.map((row, i) => (
                <div className="neg-card neg-card-neg" key={`${row.word}-${i}`}>
                  <div className="neg-card-head">
                    <span className="neg-badge neg-badge-neg">负样本 · 标签 0</span>
                    <b className="neg-word">{row.word}</b>
                    <span className="neg-freq">词频 {formatInt(row.freq)}</span>
                  </div>
                  <div className="neg-metrics">
                    <div>
                      <em>点积得分 s</em>
                      <b>{row.score.toFixed(3)}</b>
                    </div>
                    <div>
                      <em>σ(s)</em>
                      <b>{row.sigmoid.toFixed(4)}</b>
                    </div>
                    <div>
                      <em>损失 −log σ(−s)</em>
                      <b>{row.loss.toFixed(4)}</b>
                    </div>
                  </div>
                </div>
              ))}
            </div>
            <p className="panel-footnote">
              <Sigma size={14} /> {neg.note}
            </p>
          </div>
        )}
      </Panel>

      {/* ------------------------------------------------ 0.75 分布 */}
      {nsTable.length > 0 && (
        <Panel
          eyebrow="第四步 · 抽样分布"
          title="为什么负采样要用 0.75 次方？"
          hint="看高频词（行者、八戒）和低频词（尾部）的柱形变化：0.75 次方把分布“压平”了一点。"
          action={<ExportButton onClick={() => negChartRef.current?.exportPng('负采样0.75次方分布')} />}
        >
          <EChart ref={negChartRef} option={nsOption} height={Math.max(260, nsTable.length * 30 + 60)} />
          <p className="panel-footnote">
            采样概率：P(w) ∝ f(w)<sup>0.75</sup>。指数小于 1 会压缩高频词的优势：比如“行者”的原始词频占比远高于它的 0.75
            次方占比；而低频词被抽为负样本的机会相对上升，既不会全被高频词占满，也不至于让低频词几乎抽不到。
          </p>
        </Panel>
      )}
    </LabColumns>
  )
}
