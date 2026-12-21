# -*- coding: utf-8 -*-
"""静态词向量模型：加载预训练 CBOW / Skip-Gram，提供近邻、相似度和预测。"""
from __future__ import annotations

from typing import Any

import numpy as np

from .common import ARTIFACTS_DIR, cosine, l2_normalize, read_json, softmax


class StaticEmbeddingModel:
    def __init__(self, name: str) -> None:
        self.name = name
        self.loaded = False
        self.error: str | None = None
        self.w_in = np.zeros((0, 0), dtype=np.float32)
        self.w_out = np.zeros((0, 0), dtype=np.float32)
        self.vocab: list[str] = []
        self.index: dict[str, int] = {}
        self.freq: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.normed: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.meta: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        path = ARTIFACTS_DIR / f"{self.name}.npz"
        meta_path = ARTIFACTS_DIR / "models.json"
        if not path.exists():
            self.error = "模型产物尚未生成，请先运行 scripts/prepare_artifacts.py"
            return
        data = np.load(path, allow_pickle=False)
        self.w_in = data["w_in"].astype(np.float32)
        self.w_out = data["w_out"].astype(np.float32)
        self.vocab = [str(x) for x in data["vocab"].tolist()]
        self.freq = data["freq"].astype(np.int64)
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.normed = l2_normalize(self.w_in).astype(np.float32)
        if meta_path.exists():
            metas = read_json(meta_path)
            self.meta = metas.get(self.name, {})
        self.loaded = True

    @property
    def dim(self) -> int:
        return int(self.w_in.shape[1]) if self.loaded else 0

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def has(self, word: str) -> bool:
        return word in self.index

    def vector(self, word: str) -> np.ndarray | None:
        idx = self.index.get(word)
        return None if idx is None else self.w_in[idx]

    def similarity(self, a: str, b: str) -> float | None:
        if not (self.has(a) and self.has(b)):
            return None
        return float(np.dot(self.normed[self.index[a]], self.normed[self.index[b]]))

    def neighbors(self, word: str, top_k: int = 8) -> list[dict[str, Any]]:
        if not self.has(word):
            raise KeyError(word)
        idx = self.index[word]
        scores = self.normed @ self.normed[idx]
        order = np.argsort(-scores)
        out: list[dict[str, Any]] = []
        for j in order:
            j = int(j)
            if j == idx:
                continue
            out.append({"word": self.vocab[j], "score": float(scores[j]), "freq": int(self.freq[j])})
            if len(out) >= top_k:
                break
        return out

    def _top_predictions(self, emb: np.ndarray, top_k: int = 5, exclude_idx: int | None = None) -> list[dict[str, Any]]:
        scores = self.w_out @ emb.astype(np.float64)
        if exclude_idx is not None:
            scores[exclude_idx] = -np.inf
        probs = softmax(scores)
        top = np.argsort(-probs)[:top_k]
        return [
            {"word": self.vocab[int(i)], "prob": float(probs[int(i)]), "score": float(scores[int(i)])}
            for i in top
        ]

    def predict_cbow(self, context_tokens: list[str], top_k: int = 5) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError(self.error or "模型未加载")
        used = [t for t in context_tokens if self.has(t)]
        unknown = [t for t in context_tokens if not self.has(t)]
        if not used:
            raise ValueError("上下文词都不在词表中，无法用 CBOW 预测。可以点击下方推荐词或降低停用词过滤强度。")
        ids = [self.index[t] for t in used]
        emb = self.w_in[ids].mean(axis=0)
        return {
            "model": "cbow",
            "input": context_tokens,
            "used_context": used,
            "unknown_context": unknown,
            "predictions": self._top_predictions(emb, top_k),
            "note": f"预置模型使用完整 Softmax 训练；概率是对全部 {self.vocab_size:,} 个词归一化后的结果。",
        }

    def predict_sg(self, center: str, top_k: int = 5) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError(self.error or "模型未加载")
        if not self.has(center):
            raise ValueError(f"「{center}」不在 Skip-Gram 词表中，换一个词试试。")
        center_idx = self.index[center]
        emb = self.w_in[center_idx]
        return {
            "model": "sg",
            "input": center,
            "used_context": [center],
            "unknown_context": [],
            "predictions": self._top_predictions(emb, top_k, exclude_idx=center_idx),
            "note": f"已排除中心词本身；概率是完整 Softmax 在其余 {self.vocab_size - 1:,} 个词上归一化后的结果。",
        }


class EmbeddingRegistry:
    def __init__(self) -> None:
        self.models: dict[str, StaticEmbeddingModel] = {
            "cbow": StaticEmbeddingModel("cbow"),
            "sg": StaticEmbeddingModel("sg"),
        }
        self._projections: dict[str, Any] | None = None

    @property
    def projections(self) -> dict[str, Any]:
        if self._projections is None:
            path = ARTIFACTS_DIR / "projections.json"
            self._projections = read_json(path) if path.exists() else {}
        return self._projections

    def get(self, name: str) -> StaticEmbeddingModel:
        if name not in self.models:
            raise KeyError(name)
        return self.models[name]

    def status(self) -> dict[str, Any]:
        return {
            name: {
                "loaded": m.loaded,
                "error": m.error,
                "vocab_size": m.vocab_size,
                "dim": m.dim,
                "meta": m.meta,
            }
            for name, m in self.models.items()
        }


registry = EmbeddingRegistry()
