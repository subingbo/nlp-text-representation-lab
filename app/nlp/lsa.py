# -*- coding: utf-8 -*-
"""LSA 潜在语义分析：词-文档矩阵、TF-IDF、SVD 降维、查询。"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from .common import ARTIFACTS_DIR, clean_tokens_line, l2_normalize, read_json, write_json


@dataclass
class LSAModel:
    terms: list[str]
    U: np.ndarray           # [T, r]
    S: np.ndarray           # [r]
    Vt: np.ndarray          # [r, D]
    A: np.ndarray           # [T, D] TF-IDF 矩阵（列 L2 归一化）
    raw: np.ndarray         # [T, D] 原始计数
    idf: np.ndarray         # [T]
    docs: list[dict[str, Any]]
    source: str = "builtin"
    note: str = ""

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    @property
    def n_docs(self) -> int:
        return len(self.docs)

    @property
    def rank(self) -> int:
        return int(len(self.S))

    @property
    def k_max(self) -> int:
        return max(1, min(self.rank, 30 if self.source == "builtin" else 12))

    @property
    def default_k(self) -> int:
        return min(12, self.k_max)

    def _clamp_k(self, k: int | None) -> int:
        try:
            k = int(k or self.default_k)
        except Exception:
            k = self.default_k
        return max(1, min(self.k_max, k))

    def payload(self, k: int | None = None) -> dict[str, Any]:
        k = self._clamp_k(k)
        energy = self.S.astype(np.float64) ** 2
        total_energy = float(energy.sum())
        explained = energy[: self.k_max] / total_energy
        cum = np.cumsum(energy) / total_energy
        recon_error = float(math.sqrt(max(float(energy[k:].sum()), 0.0) / total_energy))

        terms_order = np.arange(self.n_terms)
        sx = self.S[0] if self.rank >= 1 else 0.0
        sy = self.S[1] if self.rank >= 2 else 0.0
        k_eff = max(k, 2) if self.rank >= 2 else self.rank
        # 坐标用前两个潜在维度；k=1 时把第二维压扁，说明当前只有一维可用
        coords = []
        for i in terms_order:
            x = float(self.U[i, 0] * sx) if self.rank >= 1 else 0.0
            y = float(self.U[i, 1] * sy) if self.rank >= 2 and k >= 2 else 0.0
            coords.append({"word": self.terms[int(i)], "x": round(x, 5), "y": round(y, 5)})
        doc_coords = []
        for j, doc in enumerate(self.docs):
            x = float(self.Vt[0, j] * sx) if self.rank >= 1 else 0.0
            y = float(self.Vt[1, j] * sy) if self.rank >= 2 and k >= 2 else 0.0
            doc_coords.append(
                {"index": j, "title": doc.get("title", f"文档 {j + 1}"), "x": round(x, 5), "y": round(y, 5)}
            )

        m_terms = min(8, self.n_terms)
        m_cols = min(8, self.n_docs)
        doc_indices = list(range(m_cols)) if self.n_docs <= 8 else sorted({int(round(i)) for i in np.linspace(0, self.n_docs - 1, 8)})
        raw_mat = [[int(self.raw[i, j]) for j in doc_indices] for i in range(m_terms)]
        tfidf_mat = [[round(float(self.A[i, j]), 4) for j in doc_indices] for i in range(m_terms)]

        return {
            "source": self.source,
            "note": self.note,
            "terms": self.terms,
            "docs": self.docs,
            "k": k,
            "k_max": self.k_max,
            "default_k": self.default_k,
            "rank": self.rank,
            "n_terms": self.n_terms,
            "n_docs": self.n_docs,
            "total_tokens": int(self.raw.sum()),
            "singular_values": [round(float(v), 5) for v in self.S[: self.k_max]],
            "explained": [round(float(v), 5) for v in explained],
            "cumulative_explained": [round(float(v), 5) for v in cum[: self.k_max]],
            "explained_total": round(float(cum[k - 1]), 5),
            "reconstruction_error": round(recon_error, 5),
            "coords": coords,
            "doc_coords": doc_coords,
            "matrix": {
                "terms": self.terms[:m_terms],
                "doc_indices": doc_indices,
                "doc_titles": [self.docs[j].get("title", f"文档 {j + 1}") for j in doc_indices],
                "raw": raw_mat,
                "tfidf": tfidf_mat,
            },
            "doc_word_counts": [int(v) for v in self.raw.sum(axis=0)],
        }

    def query_term(self, word: str, k: int | None = None, top_k: int = 8) -> dict[str, Any]:
        k = self._clamp_k(k)
        word = (word or "").strip()
        if word not in self.terms:
            raise ValueError(f"「{word}」不在当前 LSA 词表中。试试：{'、'.join(self.terms[:6])}")
        i = self.terms.index(word)
        mat = self.U[:, :k]
        norms = np.linalg.norm(mat, axis=1)
        norms = np.where(norms > 1e-12, norms, 1.0)
        q = mat[i] / norms[i]
        sims = (mat / norms[:, None]) @ q
        order = np.argsort(-sims)
        results = []
        for j in order:
            j = int(j)
            if j == i:
                continue
            results.append({"word": self.terms[j], "score": round(float(sims[j]), 4), "rank": j})
            if len(results) >= top_k:
                break
        return {"query": word, "query_type": "term", "k": k, "results": results}

    def query_text(self, text: str, k: int | None = None, top_k: int = 5) -> dict[str, Any]:
        k = self._clamp_k(k)
        raw_tokens = clean_tokens_line((text or "").strip())
        if not raw_tokens:
            raise ValueError("请输入一个词语或一句中文文本")
        term_index = {w: i for i, w in enumerate(self.terms)}
        matched = [t for t in raw_tokens if t in term_index]
        unknown = [t for t in raw_tokens if t not in term_index]
        if not matched:
            raise ValueError(f"这句话里的词都不在当前 LSA 词表中。可以试试包含：{'、'.join(self.terms[:8])} 等词")
        counts = Counter(matched)
        q = np.zeros(self.n_terms, dtype=np.float64)
        for w, c in counts.items():
            q[term_index[w]] = (1.0 + math.log(c)) * self.idf[term_index[w]]
        qnorm = np.linalg.norm(q)
        if qnorm <= 1e-12:
            raise ValueError("输入词语的权重为 0，换一句试试")
        q = q / qnorm
        folded = q @ self.U[:, :k]
        folded = folded / np.maximum(self.S[:k], 1e-12)
        doc_vecs = self.Vt[:k, :].T  # [D, k]
        sims = doc_vecs @ folded
        order = np.argsort(-sims)
        results = []
        for j in order[:top_k]:
            j = int(j)
            doc = self.docs[j]
            results.append(
                {
                    "index": j,
                    "title": doc.get("title", f"文档 {j + 1}"),
                    "preview": doc.get("preview", ""),
                    "score": round(float(sims[j]), 4),
                    "tokens": doc.get("tokens"),
                }
            )
        return {
            "query": text,
            "query_type": "text",
            "k": k,
            "matched_tokens": matched,
            "unknown_tokens": unknown,
            "results": results,
        }


def _svd_from_raw(raw: np.ndarray, idf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tf = np.zeros_like(raw, dtype=np.float64)
    mask = raw > 0
    tf[mask] = 1.0 + np.log(raw[mask].astype(np.float64))
    A = tf * idf[:, None]
    # 每篇文档（列）L2 归一化
    col_norm = np.linalg.norm(A, axis=0, keepdims=True)
    col_norm = np.where(col_norm > 1e-12, col_norm, 1.0)
    A = A / col_norm
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return A, U.astype(np.float64), S.astype(np.float64), Vt.astype(np.float64)


def build_lsa_from_token_docs(
    doc_tokens: list[list[str]],
    max_terms: int = 100,
    source: str = "custom",
    titles: list[str] | None = None,
    note: str = "",
) -> LSAModel:
    doc_tokens = [tokens for tokens in doc_tokens if tokens]
    if len(doc_tokens) < 2:
        raise ValueError("至少需要 2 篇包含有效词语的文档")
    D = len(doc_tokens)
    counters = [Counter(tokens) for tokens in doc_tokens]
    total_counts: Counter[str] = Counter()
    df_counts: Counter[str] = Counter()
    for c in counters:
        total_counts.update(c)
        df_counts.update(c.keys())
    ordered = sorted(total_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_terms]
    terms = [w for w, _ in ordered]
    if len(terms) < 2:
        raise ValueError("有效词表太小，无法构建矩阵。请多输入一些文本。")
    term_idx = {w: i for i, w in enumerate(terms)}
    raw = np.zeros((len(terms), D), dtype=np.int64)
    for j, c in enumerate(counters):
        for w, n in c.items():
            i = term_idx.get(w)
            if i is not None:
                raw[i, j] = n
    df = (raw > 0).sum(axis=1).astype(np.float64)
    idf = np.log((1.0 + D) / (1.0 + df)) + 1.0
    A, U, S, Vt = _svd_from_raw(raw, idf)
    docs = []
    for j, tokens in enumerate(doc_tokens):
        title = titles[j] if titles is not None else f"文档 {j + 1}"
        preview = " ".join(tokens[:28]) + (" …" if len(tokens) > 28 else "")
        docs.append({"index": j, "title": title, "preview": preview, "tokens": len(tokens)})
    return LSAModel(terms=terms, U=U, S=S, Vt=Vt, A=A, raw=raw, idf=idf, docs=docs, source=source, note=note)


def build_custom_lsa_from_lines(lines: list[str], max_terms: int = 48) -> LSAModel:
    cleaned_lines = [ln.strip() for ln in lines if ln and ln.strip()]
    if len(cleaned_lines) < 3:
        raise ValueError("请至少输入 3 行文档（每行算一篇文档），才能做有意义的潜在语义分解")
    if len(cleaned_lines) > 30:
        raise ValueError("最多支持 30 行文档，请合并一些内容后再试")
    doc_tokens: list[list[str]] = []
    titles: list[str] = []
    for i, line in enumerate(cleaned_lines):
        toks = clean_tokens_line(line)
        if toks:
            doc_tokens.append(toks)
            titles.append(f"文档 {len(doc_tokens)}")
    if len(doc_tokens) < 3:
        raise ValueError("至少有 3 行需要包含有效的实词，请补充每篇文档的内容")
    total = sum(len(x) for x in doc_tokens)
    if total < 15:
        raise ValueError("有效词太少（不足 15 个），请每行多写几个词")
    if len(set(w for toks in doc_tokens for w in toks)) < 4:
        raise ValueError("词表太小，至少需要 4 个不同的词")
    model = build_lsa_from_token_docs(
        doc_tokens,
        max_terms=max_terms,
        source="custom",
        titles=titles,
        note="每行 = 一篇文档；词表取输入中出现过的词，TF-IDF 与 SVD 现场计算。",
    )
    return model


def build_builtin_lsa(seg_lines: list[list[str]], n_docs: int = 80, max_terms: int = 100) -> LSAModel:
    if not seg_lines:
        raise ValueError("分词语料为空")
    groups = np.array_split(np.arange(len(seg_lines)), n_docs)
    doc_tokens: list[list[str]] = []
    titles: list[str] = []
    for i, idxs in enumerate(groups):
        toks: list[str] = []
        for idx in idxs:
            toks.extend(seg_lines[int(idx)])
        doc_tokens.append(toks)
        titles.append(f"片段 {i + 1:02d}")
    model = build_lsa_from_token_docs(
        doc_tokens,
        max_terms=max_terms,
        source="builtin",
        titles=titles,
        note="文档 = 按顺序每 396 句左右组成的一个片段；词表 = 全语料最高频的 100 个实词。",
    )
    return model


def save_builtin_lsa(model: LSAModel) -> None:
    np.savez_compressed(
        ARTIFACTS_DIR / "lsa.npz",
        terms=np.array(model.terms, dtype=object),
        U=model.U.astype(np.float32),
        S=model.S.astype(np.float32),
        Vt=model.Vt.astype(np.float32),
        A=model.A.astype(np.float32),
        raw=model.raw.astype(np.int32),
        idf=model.idf.astype(np.float32),
    )
    write_json(
        ARTIFACTS_DIR / "lsa_meta.json",
        {"docs": model.docs, "source": model.source, "note": model.note},
    )


def load_builtin_lsa() -> LSAModel | None:
    path = ARTIFACTS_DIR / "lsa.npz"
    meta_path = ARTIFACTS_DIR / "lsa_meta.json"
    if not path.exists() or not meta_path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    meta = read_json(meta_path)
    model = LSAModel(
        terms=[str(x) for x in data["terms"].tolist()],
        U=data["U"].astype(np.float64),
        S=data["S"].astype(np.float64),
        Vt=data["Vt"].astype(np.float64),
        A=data["A"].astype(np.float64),
        raw=data["raw"].astype(np.int64),
        idf=data["idf"].astype(np.float64),
        docs=meta.get("docs", []),
        source="builtin",
        note=meta.get("note", ""),
    )
    return model
