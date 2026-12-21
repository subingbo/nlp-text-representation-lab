# -*- coding: utf-8 -*-
"""文镜查重：TF-IDF、Word2Vec 与 BERT 三套文本表示相似度参考。"""
from __future__ import annotations

import math
import threading
from collections import Counter
from typing import Any

import numpy as np

from .bert_service import bert_service
from .common import clean_tokens_line, l2_normalize
from .corpus import corpus_store
from .embeddings import registry

MAX_TEXT_CHARS = 1200


def _tfidf_cosine(tokens_a: list[str], tokens_b: list[str], df: Counter[str], n_docs: int) -> tuple[float, list[str]]:
    def vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        out: dict[str, float] = {}
        for word, count in counts.items():
            idf = math.log((1 + n_docs) / (1 + df.get(word, 0))) + 1.0
            out[word] = (1.0 + math.log(count)) * idf
        return out

    va, vb = vector(tokens_a), vector(tokens_b)
    if not va or not vb:
        return 0.0, []
    dot = sum(va.get(word, 0.0) * vb.get(word, 0.0) for word in set(va) | set(vb))
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0, []
    shared = [w for w in dict.fromkeys(tokens_a) if w in vb]
    return float(dot / (na * nb)), shared


class TextCheckService:
    def __init__(self) -> None:
        self._df: Counter[str] | None = None
        self._n_docs = 0
        self._lock = threading.Lock()

    def _ensure_idf(self) -> tuple[Counter[str], int]:
        if self._df is not None:
            return self._df, self._n_docs
        with self._lock:
            if self._df is None:
                df: Counter[str] = Counter()
                lines = corpus_store.seg_lines
                for line in lines:
                    df.update(set(line))
                self._df = df
                self._n_docs = len(lines)
        return self._df, self._n_docs

    def _word2vec_one(self, model_name: str, tokens_a: list[str], tokens_b: list[str]) -> dict[str, Any]:
        model = registry.get(model_name)
        total_a, total_b = len(tokens_a), len(tokens_b)
        if not model.loaded:
            return {
                "score": None,
                "covered_a": 0,
                "covered_b": 0,
                "total_a": total_a,
                "total_b": total_b,
                "coverage": 0.0,
                "error": model.error or "词向量模型未加载",
            }
        ids_a = [model.index[w] for w in tokens_a if model.has(w)]
        ids_b = [model.index[w] for w in tokens_b if model.has(w)]
        total = len(ids_a) + len(ids_b)
        coverage = total / max(1, total_a + total_b)
        if not ids_a or not ids_b:
            return {
                "score": None,
                "covered_a": len(ids_a),
                "covered_b": len(ids_b),
                "total_a": total_a,
                "total_b": total_b,
                "coverage": round(coverage, 4),
                "error": "至少有一段文本没有词落在词表内，无法计算词向量平均",
            }
        va = l2_normalize(model.w_in[ids_a].mean(axis=0))
        vb = l2_normalize(model.w_in[ids_b].mean(axis=0))
        return {
            "score": round(float(np.dot(va, vb)), 4),
            "covered_a": len(ids_a),
            "covered_b": len(ids_b),
            "total_a": total_a,
            "total_b": total_b,
            "coverage": round(coverage, 4),
        }

    @staticmethod
    def _verdict(
        tfidf_score: float,
        w2v_score: float | None,
        bert_score: float | None,
        coverage: float,
    ) -> str:
        if tfidf_score >= 0.68:
            return "字面重合较高：两段文本共享较多相同词语，可能直接复用了大量原词。词袋不区分词序，角色互换或颠倒语序时也可能偏高，仍需对照原文。"
        if coverage < 0.6:
            return "词向量词表覆盖率偏低，词向量分数只作参考；请结合 TF-IDF 与 BERT 分数，并对照原文人工判断。"
        if (
            bert_score is not None
            and w2v_score is not None
            and tfidf_score <= 0.45
            and w2v_score >= 0.55
            and bert_score >= 0.78
        ):
            return "字面重合较低，但词向量与 BERT 相似度都较高：更像是换词或同义改写。"
        if tfidf_score <= 0.15 and w2v_score is not None and w2v_score < 0.35:
            if bert_score is not None:
                return f"字面几乎没有重合，词向量分数也偏低：更像是不同内容。BERT 对任意两句话都可能给出较高分（本例 {bert_score:.4f}），不能只凭它判断相似。"
            return "字面几乎没有重合，词向量分数也偏低：更像是不同内容。"
        known_scores = [s for s in (tfidf_score, w2v_score, bert_score) if s is not None]
        if known_scores and max(known_scores) < 0.45:
            return "三套引擎的分数都偏低：两段文本整体语义关联较弱。"
        if bert_score is not None and bert_score >= 0.8 and tfidf_score < 0.5:
            return "字面重合一般，但 BERT 认为整体句意较近：可能是换了说法的改写。基础 BERT 的分数通常偏高，建议结合原文核对。"
        return "三套引擎的信号不完全一致：建议结合关键词、词表覆盖率与原文人工判断。"

    def compare(self, text_a: str, text_b: str) -> dict[str, Any]:
        a = (text_a or "").strip()
        b = (text_b or "").strip()
        if not a or not b:
            raise ValueError("请填写两段文本后再体检")
        if len(a) > MAX_TEXT_CHARS or len(b) > MAX_TEXT_CHARS:
            raise ValueError(f"每段文字最多 {MAX_TEXT_CHARS} 个字符，请缩短后再试")

        tokens_a = clean_tokens_line(a)
        tokens_b = clean_tokens_line(b)
        df, n_docs = self._ensure_idf()
        tfidf_score, shared = _tfidf_cosine(tokens_a, tokens_b, df, n_docs)

        sg = self._word2vec_one("sg", tokens_a, tokens_b)
        cbow = self._word2vec_one("cbow", tokens_a, tokens_b)
        available_scores = [x["score"] for x in (sg, cbow) if x["score"] is not None]
        w2v_score = round(float(sum(available_scores) / len(available_scores)), 4) if available_scores else None
        denom = max(1, len(tokens_a) + len(tokens_b))
        coverage = round(((sg["covered_a"] + sg["covered_b"] + cbow["covered_a"] + cbow["covered_b"]) / 2) / denom, 4)

        sg_model = registry.get("sg")
        union_terms = list(dict.fromkeys(tokens_a + tokens_b))
        known = [w for w in union_terms if sg_model.has(w)]
        unknown = [w for w in union_terms if not sg_model.has(w)]

        bert: dict[str, Any]
        try:
            bert = bert_service.sentence_similarity(a, b)
        except Exception as exc:  # noqa: BLE001 - 某套引擎失败时仍返回另外两套结果
            bert = {
                "score": None,
                "model": "bert-base-chinese",
                "layers_used": "最后 4 层（第 9–12 层）均值池化",
                "error": str(exc),
            }
        bert_score = bert.get("score")

        return {
            "tfidf": {
                "score": round(tfidf_score, 4),
                "tokens_a": len(tokens_a),
                "tokens_b": len(tokens_b),
                "shared_terms": shared[:20],
                "note": "子线性词频 × 《西游记》语料 IDF，词袋余弦；不区分词序，也不认识同义词。",
            },
            "word2vec": {
                "score": w2v_score,
                "coverage": coverage,
                "low_coverage": coverage < 0.6,
                "sg": sg,
                "cbow": cbow,
                "note": "分别把词向量取平均并归一化后算余弦，再取 Skip-Gram / CBOW 的平均；只在 4,183 词的静态词表内计算。",
            },
            "bert": {
                **bert,
                "note": "bert-base-chinese 最后 4 层隐藏状态做均值池化后算余弦；本地推理，不联网。",
            },
            "keywords": {
                "known": known[:40],
                "unknown": unknown[:30],
            },
            "shared_terms": shared[:20],
            "verdict": self._verdict(tfidf_score, w2v_score, bert_score, coverage),
            "disclaimer": "结果只用于观察文本表示之间的差异，不是查重率或抄袭概率，也不构成抄袭判定。",
            "model": {
                "embedding": "Skip-Gram + CBOW 128 维",
                "vocab_size": sg_model.vocab_size,
                "bert": "bert-base-chinese · 最后 4 层均值",
                "max_chars": MAX_TEXT_CHARS,
            },
        }


check_service = TextCheckService()
