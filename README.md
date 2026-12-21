# 文本表示实验台

面向《自然语言处理》课程大作业「文本表示」的前后端互动实验网站。  
按顺序完成 6 个可以动手操作的实验：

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

## 页面结构（一级入口只有 4 个）

| 入口 | 内容 |
| --- | --- |
| **学习地图** `/` | 首页：输入一句话查看分词与窗口结果；6 个实验列表；实验完成进度；从第 1 步开始或进入自动讲解 |
| **互动课堂** `/labs/:chapter` | 六个章节：`preprocess` 语料与分词、`window` 滑动窗口、`lsa` LSA、`cbow` CBOW / Skip-Gram、`accel` 训练加速、`bert` BERT |
| **向量探索** `/explore` | CBOW / Skip-Gram / LSA 的二维语义地图（PCA / t-SNE / 潜在维度）、点词查近邻、跨模型词语相似度对比、模型档案 |
| **随堂自测** `/quiz` | 6 道概念题 + 2 道随机计算题（窗口样本数、负采样加速比），即时解析；只展示本轮结果，不保存历史成绩 |

右上角**演示模式**：9 个讲解点自动切页，底部深色控制条显示讲解提示；`←` / `→` 切换，`Esc` 退出，页面内的输入框和滑块仍可自由操作。

### 6 个实验的互动点

每个实验页顶部都有一条“怎么操作”提示，直接列出 3–4 步；右侧“原理说明”默认折叠，需要时再展开。实验内的结果区、词频图、探索页的对比与模型信息都支持折叠。

1. **语料与分词**：输入句子/段落、上传 `.txt`；开关“保留停用词 / 保留标点”；分句、分词、过滤后的词元与词频实时更新。
2. **滑动窗口**：点击词块换中心词、拖动 `w=1..6`、自动扫描整句、逐行扫描条；CBOW / Skip-Gram 两种样本并排展示，整句样本数实时对比；支持把首页输入的句子带进来。
3. **LSA**：西游记 80 片段×100 词矩阵或自定义文档（每行一篇，现场重建）；矩阵热力图（TF-IDF / 原始计数）；拖动 `k` 看奇异值、累计解释方差、重构误差；二维词图可点击；支持查词语和查句子。
4. **CBOW / Skip-Gram**：用预训练模型做预测对比（点任意词切换中心词，切换两种算法），展示网络流程、Top5 预测概率和未登录词提示；128 维词向量近邻查询；**实时训练实验室**：预置语料或粘贴自己的小语料，调整算法、维度、窗口、负样本数、轮数，通过 SSE 实时看损失曲线，训练完成后自动播放“向量演化”散点动画并给出近邻。
5. **训练加速**：拖动 `V`、`K` 对比朴素 Softmax、层次 Softmax（平衡树参考）、负采样；按真实词频构建 Huffman 演示树（可切换为自定义文本词频），点击叶子查看 0/1 路径，并对照 4,183 词全词表真实统计；负采样演示用预训练模型权重真实计算得分、sigmoid 与损失，可换负样本；查看 `f(w)^0.75` 抽样分布。
6. **BERT**：预置「苹果 / 阳光 / 花」三组多义词实验（含同义对照基线与逐层相似度曲线）；**实时输入两句话**，调用本地 `bert-base-chinese` 计算目标词的上下文余弦相似度、12 层逐层曲线、分词结果和前 24 维向量热力条。

---

## 数据、模型与“数字是真的”

所有结果都来自真实计算，或者明确标注为预计算产物。

- **语料**：Project Gutenberg 公版《西游记》繁体原文，经繁转简、清洗、jieba 分词后得到：
  - 31,705 句、267,350 个词元、48,446 个唯一词、词频 ≥10 的词 4,183 个；
  - 文件：`data/xiyouji_clean.txt`、`data/xiyouji_seg.txt`。
- **CBOW / Skip-Gram**：`scripts/prepare_artifacts.py` 用 PyTorch 手写训练（负采样），产物在 `app/artifacts/cbow.npz`、`sg.npz`：
  - 词表 4,183，128 维，窗口 3，负采样 5，Adam，学习率 0.003；
  - CBOW：batch 1024，25 轮，末轮损失 0.1371；
  - Skip-Gram：batch 4096，12 轮，末轮损失 0.2938；
  - 词频≥10 的 4,183 个词用于建模；更少见的词显示为未登录词（OOV），不伪造近邻。
  - 预测页面展示的是完整 softmax 的 Top5 分布；训练使用负采样近似，两者关系在页面中写明。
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
- **实时训练**：为了在浏览器里几十秒内看到过程，使用小语料（预置 100 句高频繁词句，约 780 词元），词表上限 300，学习率 0.01，CBOW batch 64 / Skip-Gram batch 256，5–80 轮可选。页面明确提示“重点看过程，近邻质量不等同于预训练模型”。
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
├─ web/                         # React + TypeScript + Vite + ECharts 前端
│  ├─ src/
│  │  ├─ pages/                 # 首页、6 个实验页、综合探索、自测
│  │  ├─ components/            # 布局、操作指引、原理说明栏、图表包装等
│  │  ├─ context/               # 演示模式
│  │  ├─ lib/                   # 章节信息、图表主题
│  │  ├─ hooks.ts, api.ts, types.ts, styles.css
│  │  └─ main.tsx, App.tsx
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
python -m pytest tests -q        # 14 项：算法性质、接口冒烟、产物一致性
cd web && npm run build          # TypeScript 严格检查 + 生产构建
```

开发过程中另外用 Playwright + Chrome 做过桌面和移动端的真实浏览器端到端验证（48 项检查全部通过）：首页探针、分词开关、窗口点击/拖动/扫描、LSA 调 k 与自定义文档、CBOW 预测与近邻、实时训练、Huffman 自定义树、负采样切换、BERT 预置配对与实时同义/歧义句对、地图与跨模型对比、8 题自测、演示模式切换实验，以及 8 个页面在 390px 宽度下无横向溢出；也验证了首页输入句子能带入实验 01 并显示“怎么操作”指引。

---

## 交互与设计说明

- **视觉**：冷灰绿纸面背景 `#F2F4F0`、纯白主工作区、浅灰绿功能区 `#EDF1EC`；单一主色深青绿 `#0D6B5F` 负责上下文、主要操作与图表主序列；琥珀色 `#B5792A` 只用于中心词、目标词和正样本；砖红色 `#A64B45` 只用于错误提示。**所有色块都是纯色，不使用渐变**；静态、负样本、次要信息通过主色深浅和中性灰区分。
- **层次与密度**：每个实验页只有一张白色主工作区，原先的多张卡片合并为用留白与细分隔线区分的连续段落；图表不再套 `.chart-card` 边框，章节切换为扁平标签，首页路线是一张内部分格的路线表。右侧原理说明默认收起；词频图、探索页的跨模型对比和模型信息默认折叠，按需展开；自测页不展示历史成绩或登录/本地存储提示。
- **降低模板感**：去掉大号衬线文学标题、口号式文案、站点式命名、装饰编号和品牌图形；全站统一使用系统中文无衬线字体，标题直接说明当前功能。首页从“输入一句话”或“从第 1 步开始”进入，每个实验工作区顶部固定显示“怎么操作”步骤，不再把说明只放在侧栏。
- **字体**：全站统一使用系统中文无衬线字体（`Microsoft YaHei` / `PingFang SC` 等），数字与公式使用等宽字体；不加载外部字体或 CDN。
- **响应式**：1366×768 / 1920×1080 投屏优先，桌面双栏（主工作区 + 文字说明栏），窄屏降级为单栏并允许横向滚动条查看 Huffman 树、章节条。
- **可访问性**：原生按钮/输入框、可见的 `:focus-visible` 焦点、`prefers-reduced-motion` 下关闭动画、错误信息均以文字说明原因。
- **数据安全**：不收集输入、不写入数据库；上传的 `.txt` 只在前端读取并截取前 4,000 字符，不落盘。

---

## 已知边界

- 预训练词向量只覆盖词频≥10 的 4,183 个词；出现未登录词时页面会说明，并跳过或提示换词，不会编造向量。
- LSA 词表是语料最高频的 100 个词，且 LSA 对一词多义只能给出同一个固定向量——这本身就是章节讲解的局限。
- BERT 预设的余弦相似度是相对指标，页面反复提示“不是同义概率”，需要结合同义对照句理解。
- 实时训练用的是小语料与小型网络，损失会明显下降，但近邻语义质量有限；页面已与右侧预训练模型明确区分。
- 删除 `web/dist/` 后需要重新执行 `npm run build`（`start.bat` 会自动尝试构建，需要本机有 Node.js 与网络安装依赖）。
