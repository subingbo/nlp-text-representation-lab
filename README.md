# 词间 · NLP 实验工作台（文本表示互动实验）

面向《自然语言处理》课程大作业「文本表示」的前后端互动实验网站。  
工作台按顺序组织 6 个可以动手操作的实验：

> 语料与分词 → 滑动窗口与样本 → LSA 潜在语义分析 → CBOW / Skip-Gram → 训练加速（负采样 / 层次 Softmax）→ BERT 动态词向量 → 综合探索与自测

没有登录，不需要数据库。实验完成进度保存在浏览器 `localStorage` 里，自测只显示本轮结果、不保存历史成绩。

---

## 一键启动

前提：Python 3.10+（已安装 `app/requirements.txt` 中的依赖）；前端已经构建在 `web/dist/`，所以演示时**不需要 Node**。

```bat
:: Windows 直接双击，或在项目根目录运行
start.bat
```

等价的手动启动：

```powershell
python run.py
# 或者
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

启动后访问 <http://127.0.0.1:8000>。`run.py` 会等服务就绪后自动打开浏览器。

首次使用或换电脑：

```powershell
pip install -r app/requirements.txt
cd web
npm install
npm run build
cd ..
python run.py
```

开发模式（前端热更新，Vite 会把 `/api` 代理到 8000 端口）：

```powershell
# 终端 1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 终端 2
cd web
npm run dev        # http://localhost:5173
```

> 如果 8000 端口被占用，可先停掉旧进程，或设置环境变量 `PORT=8010 python run.py`（此时开发模式的 Vite 代理需要同步改）。

---

## 页面结构（统一在左侧导航的工作台）

工作台由 **左侧实验导航 + 顶部工具栏 + 中间工作区 + 右侧参数/学习资源栏** 组成；切换工具时保留各自的输入、参数和结果，不会因为切页丢失。

| 导航分组 | 页面与路由 | 内容 |
| --- | --- | --- |
| 实验工具 | **文本预处理** `/labs/preprocess` | 输入句子、分词、停用词过滤与词频 |
| 实验工具 | **滑动窗口** `/labs/window` | 点击中心词、调整窗口、样本扫描 |
| 实验工具 | **LSA 语义分析** `/labs/lsa` | 词-文档矩阵、SVD、相似词/句子查询 |
| 实验工具 | **Word2Vec** `/labs/cbow` | 「词向量关系」交互图 + 近邻；「训练曲线」预训练完整 Softmax 损失 / 实时训练损失；「预测与查询」；右侧固定训练参数面板（CBOW / Skip-Gram、维度、窗口、轮数、负样本、预置或自定义语料） |
| 实验工具 | **训练加速** `/labs/accel` | 计算量对比、Huffman 树、负采样损失与 0.75 次方分布 |
| 实验工具 | **BERT 语义分析** `/labs/bert` | 预置多义词实验、逐层曲线与实时输入两句话 |
| 分析与记录 | **向量探索** `/explore` | CBOW / Skip-Gram / LSA 二维地图、近邻、跨模型对比、模型信息 |
| 分析与记录 | **训练记录** `/history` | 当前浏览器会话里提交的后台训练任务记录，可回到曲线查看 |
| 学习资源 | **学习地图** `/map` | 首页：快速试一句、6 个实验列表与完成进度 |
| 学习资源 | **随堂自测** `/quiz` | 6 道概念题 + 2 道随机计算题，即时解析；只展示本轮结果 |

- 根路径 `/` 默认进入 Word2Vec 工作台；左侧“演示模式”按钮对应 9 个讲解点，底部控制条显示讲解提示，`←` / `→` 切换，`Esc` 退出。
- 后台实时训练通过 SSE 推送进度；训练在切换工具、查看其他页面时继续运行，左侧导航显示当前进度；任务完成后可查看损失曲线，使用导出功能保存图表或 CSV。
- 每个实验工作区上方/面板中的“怎么操作”或“操作说明”给出 3–4 步；探索页的“对比两个词”和“模型信息”仍可折叠。

1. **语料与分词**：输入句子/段落、上传 `.txt`；开关“保留停用词 / 保留标点”；分句、分词、过滤后的词元与词频实时更新。
2. **滑动窗口**：点击词块换中心词、拖动 `w=1..6`、自动扫描整句、逐行扫描条；CBOW / Skip-Gram 两种样本并排展示，整句样本数实时对比；支持把首页输入的句子带进来。
3. **LSA**：西游记 80 片段×100 词矩阵或自定义文档（每行一篇，现场重建）；矩阵热力图（TF-IDF / 原始计数）；拖动 `k` 看奇异值、累计解释方差、重构误差；二维词图可点击；支持查词语和查句子。
4. **CBOW / Skip-Gram（Word2Vec 工作台）**：用完整 Softmax 训练的模型展示词向量关系图、近邻、Top5 真实概率和未登录词提示；右侧面板可启动后台实时训练（预置语料或自定义小语料，算法、维度、窗口、轮数、负样本数可调），曲线与训练后结果保存在会话中；切到其他工具时训练不中断，完成后可导出。
5. **训练加速**：拖动 `V`、`K` 对比朴素 Softmax、层次 Softmax（平衡树参考）、负采样；按真实词频构建 Huffman 演示树（可切换为自定义文本词频），点击叶子查看 0/1 路径，并对照 4,183 词全词表真实统计；负采样演示用预训练模型权重真实计算得分、sigmoid 与损失，可换负样本；查看 `f(w)^0.75` 抽样分布。
6. **BERT**：预置「苹果 / 阳光 / 花」三组多义词实验（含同义对照基线与逐层相似度曲线）；**实时输入两句话**，调用本地 `bert-base-chinese` 计算目标词的上下文余弦相似度、12 层逐层曲线、分词结果和前 24 维向量热力条。

---

## 数据、模型与“数字是真的”

所有结果都来自真实计算，或者明确标注为预计算产物。

- **语料**：Project Gutenberg 公版《西游记》繁体原文，经繁转简、清洗、jieba 分词后得到：
  - 31,705 句、267,350 个词元、48,446 个唯一词、词频 ≥10 的词 4,183 个；
  - 文件：`data/xiyouji_clean.txt`、`data/xiyouji_seg.txt`。
- **CBOW / Skip-Gram**：`scripts/prepare_artifacts.py` 用 PyTorch 手写训练**完整 Softmax（全词表交叉熵）**版本，产物在 `app/artifacts/cbow.npz`、`sg.npz`：
  - 词表 4,183，128 维，窗口 3，Adam，学习率 0.003；
  - CBOW：batch 512，30 轮，末轮交叉熵 2.9074；
  - Skip-Gram：batch 1024，15 轮，末轮交叉熵 6.0822；
  - 词频≥10 的 4,183 个词用于建模；更少见的词显示为未登录词（OOV），不伪造近邻。
  - 预测页面的 Top5 是完整 Softmax 归一化后的真实概率；Skip-Gram 的候选词已排除中心词本身，避免“中心词预测自己”。
  - 早期尝试过用负采样权重直接做全词表 Softmax，结果会出现“讲→讲 63%”这类未校准概率，因此预训练模型改为完整 Softmax；负采样仍是第 05 个实验和实时训练的加速方法，两种模型不要混用口径。
- **LSA**：80 个连续语料片段（每片段约 396 句）× 词频最高的 100 个实词，TF-IDF 后做 SVD；`k=12` 时累计解释方差 94.6%。LSA 词表不含「金箍棒」，跨模型对比时若输入该词会明确显示“不在 LSA 词表”。
- **Huffman / 负采样**：
  - “计算量对比”中层次 Softmax 使用平衡树参考 ⌈log₂V⌉；
  - 4,183 个词按真实词频构造的 Huffman 树，平均路径长度 10.8729，最大深度 14，熵 10.8448；
  - 演示树只取 16 个高频/低频词现场建树（方便看清结构），相关数字与全词表统计在页面里分开标注，不会混用。
- **BERT**：
  - 模型 `bert-base-chinese`（12 层，768 维），取目标词对应 token 的**最后 4 层隐藏状态均值**，算余弦相似度；
  - 预置三组最终值：苹果 0.7668 / 0.9256，阳光 0.6495 / 0.9247，花 0.4794 / 0.9301；
  - 注意「阳光」的同义对照句对是 `sentB`（太阳光）与 `sentA2`（正午阳光），不是 `sentA`（性格开朗）；`app/artifacts/bert_presets.json` 中的 `baseline_with` 字段和页面展示均按真实配对处理；
  - 逐层曲线、实时输入、向量热力条都由本地真实推理计算。
- **实时训练**：复用同一套 PyTorch 代码的**负采样近似**版本（带 K 参数），为了在浏览器里几十秒内看到过程，使用小语料（预置 100 句高频繁词句，约 780 词元），词表上限 300，学习率 0.01，CBOW batch 64 / Skip-Gram batch 256，5–80 轮可选。页面明确提示“实时训练采用负采样近似；默认参数可直接开始”。
  - 向量演化动画：先记录每轮展示词的输入向量；训练结束后用**最终一轮的主成分方向**统一投影所有快照，所以点的移动反映训练带来的变化，而不是坐标轴乱跳。
  - 任务在后台线程运行，前端通过 `GET /api/train/{job_id}/events` 的 SSE 接收事件；支持取消，页面卸载时若仍在训练会自动发取消请求。

### 关于 BERT 模型离线

代码仓库不包含 400 MB 的 BERT 权重；`transformers` 会使用本机 Hugging Face 缓存。开发机已经缓存并在 `app/artifacts/bert_presets.json` 里保存了预置实验的逐层结果：

- 没有网络或模型缓存时：预置实验、LSA、词向量、训练、加速、探索、自测全部可用；实时 BERT 会给出明确错误提示，预置实验不受影响。
- 换电脑首次联网时，访问一次实时模式或执行下面命令即可拉取模型缓存：

```powershell
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('bert-base-chinese'); AutoModel.from_pretrained('bert-base-chinese')"
```

---

## 目录结构

```text
nlp_big_homework/
├─ start.bat                    # 双击启动（缺前端构建时会自动构建）
├─ run.py                       # 启动 FastAPI 并自动打开浏览器
├─ README.md
├─ app/                         # FastAPI 后端
│  ├─ main.py                   # 路由、SSE、静态托管
│  ├─ requirements.txt
│  ├─ nlp/
│  │  ├─ common.py              # 分词、清洗、Huffman、工具
│  │  ├─ corpus.py              # 西游记语料访问
│  │  ├─ window.py              # 滑动窗口与样本
│  │  ├─ lsa.py                 # TF-IDF / SVD / 查询
│  │  ├─ word2vec.py            # PyTorch 手写 CBOW / Skip-Gram
│  │  ├─ embeddings.py          # 预训练模型加载、近邻、预测
│  │  ├─ train_service.py       # 实时训练任务与事件
│  │  ├─ accel_service.py       # 计算量、Huffman、负采样演示
│  │  └─ bert_service.py        # BERT 加载与实时推理
│  └─ artifacts/                # 已生成的模型与统计产物（可复现）
├─ web/                         # React + TypeScript + Vite + ECharts 前端（工作台界面）
│  ├─ src/
│  │  ├─ pages/                 # Word2Vec / WordGraph 工作台、学习地图、实验页、探索、自测
│  │  ├─ components/            # Layout、Navigation 侧栏、Workspace 工具栏/面板、图表包装
│  │  ├─ context/               # 演示模式、Training 后台训练上下文
│  │  ├─ lib/                   # 章节信息、图表主题
│  │  ├─ hooks.ts, api.ts, types.ts, styles.css, workbench.css
│  │  └─ main.tsx, App.tsx
│  ├─ public/cijian.svg         # 词间图标
│  ├─ dist/                     # 已构建产物（FastAPI 直接托管）
│  └─ package.json
├─ data/                        # 清洗/分词语料、原始 bert_result.json
├─ scripts/prepare_artifacts.py # 重新生成模型与产物的脚本
├─ tests/                       # pytest 核心与接口测试
├─ reference/                   # 原始资料包（原 HTML、结果图、原脚本等，仅对照）
└─ 自然语言处理大作业.zip       # 原始压缩包（未改动）
```

### 重新生成产物（可选）

```powershell
python scripts/prepare_artifacts.py               # 全部重跑（含 BERT 预设逐层计算）
python scripts/prepare_artifacts.py --skip-train  # 复用已有 cbow.npz / sg.npz
python scripts/prepare_artifacts.py --skip-train --skip-projections --skip-lsa --skip-accel  # 只重算 BERT 预设
```

训练在 GPU 上约十几秒；t-SNE 使用 `method="exact"` 以避开部分 Windows 环境下 `threadpoolctl` 的错误。产物的关键统计也由 `tests/test_core.py` 检查。

---

## 测试与验证

```powershell
python -m pytest tests -q        # 15 项：算法性质、接口冒烟、产物与预测校准检查
cd web && npm run build          # TypeScript 严格检查 + 生产构建
```

另外用 Playwright + Chrome 对新工作台与修复后的模型做了真实浏览器冒烟检查（20 项通过）：Word2Vec 预测页默认例句与 CBOW 预测、Skip-Gram 切换与中心词排除说明、未登录词提示、预训练完整 Softmax 损失曲线、后台训练启动并在切换工具后保留/完成、学习地图/预处理/窗口/LSA/训练加速/BERT/探索/自测/训练记录 9 个页面可访问、探索页模型信息正确显示“完整 Softmax”且无 `undefined`、390px 移动端 4 个代表页面无横向溢出。

---

## 交互与设计说明

- **界面与布局**：采用统一工作台设计——浅色底、科技蓝主色与词间图标；左侧为实验工具/分析记录/学习资源导航，顶部为实验面包屑与工具栏，中间是各实验内容，右侧是训练参数与学习资源面板。切换工具时输入、参数和结果保留，后台训练不中断。
- **图表与可读性**：词向量关系图、二维投影、柱状图与折线图使用统一图表主题；关键操作与数值使用清晰的字号层级，提示信息放在操作区附近。
- **字体**：中文使用系统无衬线字体（`Microsoft YaHei` / `PingFang SC` 等），数字与公式使用等宽字体；不依赖外部字体或 CDN。
- **响应式**：1366×768 / 1920×1080 投屏优先；窄屏下侧栏与顶部工具栏会收起为抽屉或紧凑模式，Huffman 树保留横向滚动。
- **可访问性**：原生按钮/输入框、可见的 `:focus-visible` 焦点、`prefers-reduced-motion` 下关闭动画、错误信息均以文字说明原因。
- **数据安全**：不收集输入、不写入数据库；上传的 `.txt` 只在前端读取并截取前 4,000 字符，不落盘。

---

## 已知边界

- 预训练词向量只覆盖词频≥10 的 4,183 个词；出现未登录词时页面会说明，并跳过或提示换词，不会编造向量。
- LSA 词表是语料最高频的 100 个词，且 LSA 对一词多义只能给出同一个固定向量——这本身就是章节讲解的局限。
- BERT 预设的余弦相似度是相对指标，页面反复提示“不是同义概率”，需要结合同义对照句理解。
- 实时训练用的是小语料与小型网络，损失会明显下降，但近邻语义质量有限；页面已与右侧预训练模型明确区分。
- 删除 `web/dist/` 后需要重新执行 `npm run build`（`start.bat` 会自动尝试构建，需要本机有 Node.js 与网络安装依赖）。
