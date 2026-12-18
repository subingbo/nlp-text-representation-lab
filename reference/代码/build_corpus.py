# -*- coding: utf-8 -*-
"""
第 2 步：中文语料预处理（角色 A）
繁转简 → 去古腾堡版权页/制作人署名/章回标题 → 合并硬换行 → 按句切分 → jieba 分词去停用词

输入：  ../数据/原始/西游记_繁版_原文.txt     （Project Gutenberg 下载的繁体原文）
输出：  ../数据/xiyouji_clean.txt              清洗后的原始文本（一句一行，保留标点）
        ../数据/xiyouji_seg.txt                分词后的语料（一句一行，空格分隔，可喂给 CBOW/Skip-Gram）

运行：  python build_corpus.py
依赖：  jieba、opencc-python-reimplemented（pip install jieba opencc-python-reimplemented）
"""
import re
import pathlib
import opencc
import jieba

HERE = pathlib.Path(__file__).resolve().parent          # .../代码
BASE = HERE.parent                                       # .../自然语言处理大作业
RAW = BASE / "数据" / "原始" / "西游记_繁版_原文.txt"
OUT = BASE / "数据"
OUT.mkdir(exist_ok=True)

cc = opencc.OpenCC("t2s")                                # 繁体 → 简体

# 停用词：中文高频虚词。量小够用；想更彻底可换哈工大停用词表
STOP = set("""
的 了 是 在 我 你 他 她 它 我们 你们 他们 这 那 这个 那个 这些 那些 之 乎 者 也 矣 焉 哉
有 和 与 就 不 都 一个 上 下 来 去 说 道 只 又 还 而 且 把 被 给 从 到 对 为 以 于 因 其
一些 一样 一般 怎么 什么 这样 那样 所以 但是 如果 虽然 然后 于是 却 便 才 更 很 太
见 得 地 着 过 们 此 彼 何 吾 汝 众 等 每 各 诸 若 即 已 未 曾 著
""".split())

# 整行丢弃：版权页、制作人、章回标题、诗句提示语
DROP_LINE = re.compile(
    r"^(Produced by|Language:|Title:|Author:|Release Name:|Release Date:|Posting Date:|"
    r"Character set encoding:|Most recently updated:|Credits:|E-text prepared|"
    r"第[一二三四五六七八九十百零〇\d]{1,6}回|诗曰|词曰|有诗为证|正是|话说|"
    r"\*\*\*|={3,}|-{3,})",
    re.I,
)
PUNCT_MAP = str.maketrans({"﹔": "，", "﹕": "：", "﹑": "、", "\u3000": ""})


def clean(text: str) -> str:
    """只留正文，合并古腾堡的硬换行，输出一句一行的文本"""
    m = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    if m:
        text = text[:m.start()]

    text = cc.convert(text).translate(PUNCT_MAP)

    kept = [ln.strip() for ln in text.splitlines()
            if ln.strip() and not DROP_LINE.match(ln.strip())]

    # 古腾堡每 40 字左右硬换行：上一段没以句末标点结尾，就把下一行接上去
    merged, buf = [], ""
    for ln in kept:
        buf += ln
        if re.search(r"[。！？…”」』]$", buf):
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)

    sents = []
    for para in merged:
        for s in re.split(r"(?<=[。！？!?])", para):
            s = s.strip(" \t，,、「」『』“”" + '"')
            if len(s) >= 6 and re.search(r"[\u4e00-\u9fff]", s):
                sents.append(s)
    return "\n".join(sents)


def tokenize(sents):
    """jieba 分词 + 去标点 + 去停用词（单字内容词保留，稀有词交给训练阶段 min_count 过滤）"""
    out, total = [], 0
    for s in sents:
        ws = [w for w in jieba.lcut(s) if w not in STOP and re.fullmatch(r"[\u4e00-\u9fff]+", w)]
        if len(ws) >= 2:
            out.append(" ".join(ws))
            total += len(ws)
    return out, total


if __name__ == "__main__":
    body = clean(RAW.read_text(encoding="utf-8", errors="ignore"))
    sents = body.split("\n")
    (OUT / "xiyouji_clean.txt").write_text(body, encoding="utf-8")

    han = len(re.findall(r"[\u4e00-\u9fff]", body))
    print(f"[清洗] 体积 {len(body.encode('utf-8'))/1024/1024:.2f} MB ｜ 汉字 {han:,} 个 ｜ 句子 {len(sents):,} 句")

    seg, n_tok = tokenize(sents)
    (OUT / "xiyouji_seg.txt").write_text("\n".join(seg), encoding="utf-8")
    print(f"[分词] 有效句子 {len(seg):,} 句 ｜ 词元 {n_tok:,} 个 ｜ 平均句长 {n_tok/max(len(seg),1):.1f} 词")

    mid = len(sents) // 2
    print("\n【清洗后原文（中段 3 句）】")
    print("\n".join(sents[mid:mid + 3]))
    print("\n【同样这 3 句 → 分词去停用词后】")
    for s in sents[mid:mid + 3]:
        ws = [w for w in jieba.lcut(s) if w not in STOP and re.fullmatch(r"[\u4e00-\u9fff]+", w)]
        print(" ".join(ws))

    from collections import Counter
    c = Counter(w for line in seg for w in line.split())
    print(f"\n【词表】唯一词 {len(c):,} 个，出现≥10 次的 {sum(1 for v in c.values() if v >= 10):,} 个")
    print("【高频词 Top20】" + "、".join(f"{w}({n})" for w, n in c.most_common(20)))
