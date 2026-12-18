# -*- coding: utf-8 -*-
"""训练加速实验：计算量对比、Huffman 树、负采样演示。"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

import numpy as np

from .common import ARTIFACTS_DIR, build_huffman, clean_tokens_line, read_json, sample_negative_table, split_sentences
from .corpus import corpus_store
from .embeddings import registry


def _load_accel_artifact() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "accel.json"
    if path.exists():
        return read_json(path)
    # 兜底：没有产物时现场计算（仅用于开发环境）
    freq = {w: int(c) for w, c in corpus_store.counts.items() if c >= 10}
    V = len(freq)
    huff = build_huffman(freq)
    return {
        "V": V,
        "K_default": 5,
        "demo_words": ["行者", "八戒", "师父", "三藏", "大圣", "唐僧", "菩萨", "沙僧"],
        "log2_v": round(math.log2(V), 4),
        "full_huffman": {
            "avg_depth": huff["avg_depth"],
            "max_depth": huff["max_depth"],
            "entropy": 0.0,
            "total_freq": huff["total_freq"],
            "top_words": [],
        },
        "ns_table": sample_negative_table(freq, top_n=6, bottom_n=3),
    }


def accel_overview() -> dict[str, Any]:
    data = _load_accel_artifact()
    return {
        "V": data["V"],
        "K_default": data["K_default"],
        "log2_v": data["log2_v"],
        "full_huffman": {
            k: v for k, v in data["full_huffman"].items() if k != "top_words"
        },
        "ns_table": data["ns_table"],
        "default_cost": compute_cost(data["V"], data["K_default"]),
    }


def compute_cost(V: int, K: int) -> dict[str, Any]:
    V = int(V)
    K = int(K)
    naive = V
    huffman_ref = int(math.ceil(math.log2(max(V, 2))))
    neg = K + 1
    return {
        "V": V,
        "K": K,
        "ops": {
            "naive": naive,
            "huffman": huffman_ref,
            "negative": neg,
        },
        "speedup": {
            "huffman": round(naive / huffman_ref, 2),
            "negative": round(naive / neg, 2),
        },
        "labels": {
            "naive": f"朴素 Softmax · {naive:,} 次",
            "huffman": f"层次 Softmax（平衡树参考）· 约 {huffman_ref} 次",
            "negative": f"负采样 · {neg} 次二分类（1 正 + {K} 负）",
        },
        "conclusion": (
            f"词表 V={V:,} 时，朴素 Softmax 每条样本要处理 {naive:,} 个词表分数；"
            f"层次 Softmax 的平衡树参考路径约 {huffman_ref} 步，负采样只做 {neg} 次二分类。"
            f"相对朴素 Softmax，计算量分别约降到 1/{round(naive / huffman_ref, 1)} 和 1/{round(naive / neg, 1)}。"
        ),
    }


def _tree_payload(huff: dict[str, Any], selected: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    if selected not in huff["codes"]:
        selected = next(iter(huff["codes"].keys()))
    return {
        "root": huff["root"],
        "codes": huff["codes"],
        "selected": selected,
        "selected_code": huff["codes"][selected]["code"],
        "selected_depth": huff["codes"][selected]["depth"],
        "selected_path_ids": huff["paths"][selected],
        "avg_depth": round(float(huff["avg_depth"]), 4),
        "max_depth": int(huff["max_depth"]),
        "total_freq": int(huff["total_freq"]),
        **(extra or {}),
    }


def huffman_for_builtin(word: str | None) -> dict[str, Any]:
    data = _load_accel_artifact()
    demo_words = [w for w in data.get("demo_words", []) if w in corpus_store.counts]
    if len(demo_words) < 4:
        raise ValueError("预置演示词不足，无法构建 Huffman 树")
    freq = {w: int(corpus_store.counts[w]) for w in demo_words}
    huff = build_huffman(freq)
    selected = (word or "").strip()
    if selected not in freq:
        selected = freq and sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    full = data["full_huffman"]
    full_row = next((x for x in full.get("top_words", []) if x["word"] == selected), None)
    full_view = {
        "avg_depth": full["avg_depth"],
        "max_depth": full["max_depth"],
        "entropy": full.get("entropy"),
        "total_freq": full["total_freq"],
        "V": data["V"],
        "log2_v": data["log2_v"],
        "selected_word": full_row,
    }
    payload = _tree_payload(
        huff,
        selected,
        {
            "source": "builtin",
            "title": "用《西游记》词频搭一棵演示树",
            "note": (
                "为了看清结构，演示树只取 16 个高频/低频词现场建树；下方“全词表统计”则是用 4,183 个词的真实词频"
                "完整构建 Huffman 树后的结果。演示树的编码只属于这 16 个词，不等同于全词表编码。"
            ),
            "words": demo_words,
            "full_huffman": full_view,
            "demo_note": "16 个演示词：取语料中的高频人物/动作词与少量低频词，词频均为真实统计。",
        },
    )
    payload["freqs"] = {w: int(c) for w, c in freq.items()}
    return payload


def huffman_for_custom(corpus: str, word: str | None) -> dict[str, Any]:
    text = (corpus or "").strip()
    if len(text) < 2:
        raise ValueError("请输入一句话或一小段文本，用来统计词频并建树")
    tokens: list[str] = []
    for sent in split_sentences(text):
        tokens.extend(clean_tokens_line(sent))
    if not tokens:
        raise ValueError("输入里没有有效的实词（标点和停用词会被过滤）")
    counts = Counter(tokens)
    if len(counts) < 4:
        raise ValueError("至少需要 4 个不同的实词才能建一棵有意义的 Huffman 树")
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
    freq = {w: int(c) for w, c in ordered}
    huff = build_huffman(freq)
    selected = (word or "").strip()
    if selected not in freq:
        selected = ordered[0][0]
    payload = _tree_payload(
        huff,
        selected,
        {
            "source": "custom",
            "title": "用你输入的文本词频搭树",
            "note": f"取本次输入中出现次数最多的 {len(ordered)} 个实词建树；词频来自你刚输入的内容。",
            "words": [w for w, _ in ordered],
            "full_huffman": None,
            "demo_note": f"本次输入共 {len(tokens)} 个有效词、{len(counts)} 个不同词，取 Top {len(ordered)} 建树。",
        },
    )
    payload["freqs"] = {w: int(c) for w, c in freq.items()}
    return payload


def _stable_sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softplus_neg(x: float) -> float:
    # -log(sigmoid(-x))? 这里要算 -log(1 - sigmoid(x)) = log(1 + exp(-x))
    if x >= 0:
        return math.log1p(math.exp(-x))
    return -x + math.log1p(math.exp(x))


def _pos_loss(x: float) -> float:
    # -log(sigmoid(x))
    if x >= 0:
        return math.log1p(math.exp(-x))
    return -x + math.log1p(math.exp(x))


def run_negative_demo(
    model_name: str,
    center: str | None,
    context: list[str] | None,
    positive: str,
    k: int,
    seed: int | None,
) -> dict[str, Any]:
    model = registry.get(model_name)
    if not model.loaded:
        raise RuntimeError(model.error or "模型尚未加载")
    if not model.has(positive):
        raise KeyError(positive)

    if model_name == "sg":
        c = (center or "").strip()
        if not c:
            raise ValueError("Skip-Gram 负采样演示需要一个中心词")
        if not model.has(c):
            raise KeyError(c)
        emb = model.w_in[model.index[c]].astype(np.float64)
        side_info = {"center": c}
    else:
        tokens = [t for t in (context or []) if t and t.strip()]
        if not tokens:
            raise ValueError("CBOW 负采样演示需要至少一个上下文词")
        unknown = [t for t in tokens if not model.has(t)]
        used = [t for t in tokens if model.has(t)]
        if not used:
            raise KeyError(tokens[0])
        emb = model.w_in[[model.index[t] for t in used]].mean(axis=0).astype(np.float64)
        side_info = {"context_used": used, "context_unknown": unknown}

    pos_idx = model.index[positive]
    V = model.vocab_size
    kk = max(1, min(int(k), V - 1, 20))
    weights = model.freq.astype(np.float64) ** 0.75
    weights[pos_idx] = 0.0
    probs = weights / weights.sum()
    rng = np.random.default_rng(seed if seed is not None else random.SystemRandom().randint(0, 2**31 - 1))
    neg_ids = rng.choice(V, size=kk, replace=False, p=probs)

    def card(idx: int, positive_flag: bool) -> dict[str, Any]:
        score = float(np.dot(emb, model.w_out[idx].astype(np.float64)))
        sig = _stable_sigmoid(score)
        loss = _pos_loss(score) if positive_flag else _softplus_neg(score)
        return {
            "word": model.vocab[idx],
            "freq": int(model.freq[idx]),
            "score": round(score, 4),
            "sigmoid": round(sig, 4),
            "loss": round(loss, 4),
            "is_positive": positive_flag,
        }

    positive_card = card(pos_idx, True)
    neg_cards = [card(int(i), False) for i in neg_ids]
    total_loss = positive_card["loss"] + sum(x["loss"] for x in neg_cards)
    return {
        "model": model_name,
        **side_info,
        "positive": positive_card,
        "negatives": neg_cards,
        "K": kk,
        "total_loss": round(total_loss, 4),
        "loss_formula": "-log σ(v·w_pos) - Σ log σ(-v·w_neg)",
        "note": (
            "得分来自当前预训练模型的输入/输出向量点积；训练时正样本标签为 1，负样本标签为 0。"
            "sigmoid 只是模型给出的未校准得分，不是语义概率；换一组种子会抽到不同的负样本。"
        ),
    }
