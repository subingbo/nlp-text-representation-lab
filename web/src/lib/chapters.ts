export interface ChapterMeta {
  id: string
  no: string
  short: string
  title: string
  description: string
  howto: string[]
}

export const CHAPTERS: ChapterMeta[] = [
  {
    id: 'preprocess',
    no: '01',
    short: '语料与分词',
    title: '语料与分词',
    description: '输入一句话，查看分句、分词、停用词过滤和词频统计。',
    howto: [
      '在输入框输入一句话，或直接点一个示例、上传 .txt 文件。',
      '按需要打开“保留停用词 / 保留标点”。',
      '点“开始处理”，在下方查看词元列表、被过滤的词和词频。',
    ],
  },
  {
    id: 'window',
    no: '02',
    short: '滑动窗口',
    title: '滑动窗口与样本构造',
    description: '点击句子中的词作为中心词，调整窗口大小 w，查看上下文和两种训练样本。',
    howto: [
      '先点一个例句，或在输入框粘贴自己的句子后点“使用这句”。',
      '在句子里点一个词，把它设为中心词（黄色）。',
      '拖动“窗口大小 w”，观察绿色上下文词怎样变化。',
      '页面下方会自动列出 CBOW / Skip-Gram 样本和整句扫描。',
    ],
  },
  {
    id: 'lsa',
    no: '03',
    short: 'LSA',
    title: 'LSA 潜在语义分析',
    description: '构建词-文档矩阵，调整保留维度 k，并查询近义词或最相似的文档。',
    howto: [
      '先看“词-文档矩阵”，可在 TF-IDF 权重和原始计数之间切换。',
      '拖动“保留维度 k”，观察奇异值和累计解释方差的变化。',
      '要使用自己的文本，切到“自定义文档”，每行写一篇后点重建。',
      '在右下方输入词语或句子并点“查询”；也可以直接点散点。',
    ],
  },
  {
    id: 'cbow',
    no: '04',
    short: 'CBOW / SG',
    title: 'CBOW 与 Skip-Gram',
    description: '用训练好的 CBOW 与 Skip-Gram 查看预测和近邻，也可以在浏览器里训练一个小模型。',
    howto: [
      '在例句里点一个词作为中心词；右上角切换 CBOW / Skip-Gram 看不同预测。',
      '在“查询词向量的近邻”输入一个词，查看 128 维向量里最接近的 8 个词。',
      '页面底部可以实时训练小模型：选语料、调参数，点“开始训练”。',
    ],
  },
  {
    id: 'accel',
    no: '05',
    short: '训练加速',
    title: '训练加速：负采样与层次 Softmax',
    description: '对比三种输出层做法的计算量，查看 Huffman 路径，并计算一次负采样损失。',
    howto: [
      '拖动词表大小 V 和负样本数 K，查看三种方法的计算次数对比。',
      '在 Huffman 树或下方词签里点一个词，查看它的 0/1 路径。',
      '负采样部分保持默认即可，点“采样并计算”或“换一组负样本”查看损失。',
    ],
  },
  {
    id: 'bert',
    no: '06',
    short: 'BERT',
    title: 'BERT 动态词向量',
    description: '比较静态词向量与 BERT 在多义词、同义句和自定义句子上的相似度。',
    howto: [
      '预置实验：点上方“苹果 / 阳光 / 花”，直接查看静态向量与 BERT 的对比。',
      '要输入自己的句子，切到“实时输入两句话”。',
      '填入句子 A、句子 B 和两句都包含的目标词，点“计算 BERT 相似度”。',
      '在结果里查看余弦相似度、逐层曲线和向量条。',
    ],
  },
]

export function getChapter(id: string | undefined): ChapterMeta | undefined {
  return CHAPTERS.find((c) => c.id === id)
}
