# -*- coding: utf-8 -*-
"""公共工具：路径、分词、清洗、Huffman 树、相似度计算。"""
from __future__ import annotations

import heapq
import json
import logging
import math
import pathlib
import re
from collections import Counter
from typing import Any, Iterable

import jieba
import numpy as np

jieba.setLogLevel(logging.ERROR)

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "app" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# 与原语料清洗脚本保持一致的停用词表
STOPWORDS = set(
    """
的 了 是 在 我 你 他 她 它 我们 你们 他们 这 那 这个 那个 这些 那些 之 乎 者 也 矣 焉 哉
有 和 与 就 不 都 一个 上 下 来 去 说 道 只 又 还 而 且 把 被 给 从 到 对 为 以 于 因 其
一些 一样 一般 怎么 什么 这样 那样 所以 但是 如果 虽然 然后 于是 却 便 才 更 很 太
见 得 地 着 过 们 此 彼 何 吾 汝 众 等 每 各 诸 若 即 已 未 曾 著
""".split()
)

_HAS_WORD = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_SENT_SPLIT = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")


def split_sentences(text: str) -> list[str]:
    """按句末标点/换行切句，保留句末标点。"""
    out: list[str] = []
    for m in _SENT_SPLIT.finditer(text or ""):
        s = m.group(0).strip()
        if s:
            out.append(s)
    return out


def tokenize_detail(text: str, keep_stopwords: bool = False, keep_punct: bool = False) -> dict[str, Any]:
    """实时预处理：返回句子、词元、被过滤项及统计。"""
    text = (text or "").strip()
    sentences = split_sentences(text)
    kept: list[str] = []
    sent_rows: list[dict[str, Any]] = []
    removed_map: dict[tuple[str, str], int] = Counter()

    for sent in sentences:
        tokens: list[str] = []
        for raw in jieba.lcut(sent):
            tok = raw.strip()
            if not tok:
                continue
            if not _HAS_WORD.search(tok):
                if keep_punct:
                    tokens.append(tok)
                    kept.append(tok)
                else:
                    removed_map[(tok, "标点与空白")] += 1
                continue
            if tok in STOPWORDS and not keep_stopwords:
                removed_map[(tok, "停用词")] += 1
                continue
            tokens.append(tok)
            kept.append(tok)
        sent_rows.append({"text": sent, "tokens": tokens})

    removed = [
        {"token": tok, "reason": reason, "count": count}
        for (tok, reason), count in sorted(removed_map.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    counts = Counter(kept)
    return {
        "text": text,
        "sentences": sent_rows,
        "tokens": kept,
        "removed": removed,
        "stats": {
            "chars": len(text),
            "sentences": len(sentences),
            "raw_tokens": sum(len(jieba.lcut(s)) for s in sentences),
            "kept_tokens": len(kept),
            "unique": len(counts),
            "removed_tokens": sum(removed_map.values()),
        },
        "top_words": [{"word": w, "count": c} for w, c in counts.most_common(10)],
    }


def clean_tokens_line(line: str) -> list[str]:
    """训练/建矩阵用：保留有意义的词，去掉标点与停用词。"""
    out = []
    for raw in jieba.lcut(line or ""):
        tok = raw.strip()
        if not tok or not _HAS_WORD.search(tok) or tok in STOPWORDS:
            continue
        out.append(tok)
    return out


def tokenize_free_text(text: str) -> list[str]:
    """对一句/一段自由文本做轻量分词（用于 LSA 查询、BERT 对比的前置检查等）。"""
    text = (text or "").strip()
    if not text:
        return []
    return clean_tokens_line(text.replace("\n", "。"))


def read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: pathlib.Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim == 1:
        norm = np.linalg.norm(mat)
        return mat / norm if norm > 1e-12 else mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def build_huffman(freq: dict[str, int]) -> dict[str, Any]:
    """按词频构建 Huffman 树；左分支 0、右分支 1。"""
    items = [(int(f), w) for w, f in freq.items() if int(f) > 0]
    if not items:
        raise ValueError("词频为空，无法构建 Huffman 树")
    if len(items) == 1:
        w, f = items[0][1], items[0][0]
        root = {"id": 0, "freq": f, "word": w}
        return {
            "root": root,
            "codes": {w: {"code": "0", "depth": 1}},
            "paths": {w: [0]},
            "avg_depth": 1.0,
            "max_depth": 1,
            "total_freq": f,
        }

    counter = 0
    heap: list[tuple[int, int, dict[str, Any]]] = []
    next_id = len(items)
    for idx, (f, w) in enumerate(sorted(items, key=lambda x: (x[0], x[1]))):
        heapq.heappush(heap, (f, counter, {"id": idx, "freq": f, "word": w}))
        counter += 1

    while len(heap) > 1:
        f1, _, left = heapq.heappop(heap)
        f2, _, right = heapq.heappop(heap)
        parent = {"id": next_id, "freq": f1 + f2, "word": None, "left": left, "right": right}
        next_id += 1
        heapq.heappush(heap, (parent["freq"], counter, parent))
        counter += 1

    root = heap[0][2]
    codes: dict[str, dict[str, Any]] = {}
    paths: dict[str, list[int]] = {}

    def walk(node: dict[str, Any], code: str, path: list[int]) -> None:
        path = path + [node["id"]]
        if node.get("word") is not None:
            codes[node["word"]] = {"code": code or "0", "depth": max(1, len(code))}
            paths[node["word"]] = path
            return
        walk(node["left"], code + "0", path)
        walk(node["right"], code + "1", path)

    walk(root, "", [])
    total = sum(f for f, _ in items)
    avg_depth = sum((freq[w] / total) * codes[w]["depth"] for w in freq if w in codes)
    max_depth = max(c["depth"] for c in codes.values())
    return {
        "root": root,
        "codes": codes,
        "paths": paths,
        "avg_depth": float(avg_depth),
        "max_depth": int(max_depth),
        "total_freq": int(total),
    }


def sample_negative_table(freq: dict[str, int], top_n: int = 6, bottom_n: int = 3, power: float = 0.75) -> list[dict[str, Any]]:
    """返回高频头部词和低频尾部词的原始占比与 0.75 次方抽样占比。"""
    if not freq:
        return []
    total = sum(freq.values())
    pow_total = sum(f ** power for f in freq.values() if f > 0)
    ordered = sorted(((w, f) for w, f in freq.items() if f > 0), key=lambda x: (-x[1], x[0]))
    head = ordered[:top_n]
    tail = ordered[-bottom_n:] if len(ordered) > top_n + bottom_n else ordered[top_n:]
    picked: list[tuple[str, int]] = []
    seen = set()
    for w, f in head + tail:
        if w not in seen:
            seen.add(w)
            picked.append((w, f))
    return [
        {
            "word": w,
            "freq": int(f),
            "raw_prob": float(f / total),
            "pow_prob": float((f ** power) / pow_total),
        }
        for w, f in picked
    ]
