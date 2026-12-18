export interface ChapterMeta {
  id: string
  no: string
  short: string
  title: string
  question: string
  minutes: string
  accent: 'teal' | 'amber' | 'rose' | 'slate'
}

export const CHAPTERS: ChapterMeta[] = [
  {
    id: 'preprocess',
    no: '01',
    short: '语料与分词',
    title: '语料与分词',
    question: '一句话进来，先变成什么？',
    minutes: '约 3 分钟',
    accent: 'teal',
  },
  {
    id: 'window',
    no: '02',
    short: '滑动窗口',
    title: '滑动窗口与样本工厂',
    question: '上下文是怎样被“框”出来的？',
    minutes: '约 5 分钟',
    accent: 'amber',
  },
  {
    id: 'lsa',
    no: '03',
    short: 'LSA',
    title: 'LSA 潜在语义分析',
    question: '不靠神经网络，怎样得到词的语义坐标？',
    minutes: '约 6 分钟',
    accent: 'teal',
  },
  {
    id: 'cbow',
    no: '04',
    short: 'CBOW / SG',
    title: 'CBOW 与 Skip-Gram',
    question: '同一个窗口，为什么要用两种方式预测？',
    minutes: '约 8 分钟',
    accent: 'amber',
  },
  {
    id: 'accel',
    no: '05',
    short: '训练加速',
    title: '训练加速：负采样与层次 Softmax',
    question: '词表有几千个词，为什么不必每个都算？',
    minutes: '约 6 分钟',
    accent: 'rose',
  },
  {
    id: 'bert',
    no: '06',
    short: 'BERT',
    title: 'BERT 动态词向量',
    question: '同一个词，换句话为什么就换了向量？',
    minutes: '约 5 分钟',
    accent: 'teal',
  },
]

export function getChapter(id: string | undefined): ChapterMeta | undefined {
  return CHAPTERS.find((c) => c.id === id)
}
