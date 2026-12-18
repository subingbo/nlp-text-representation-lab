# -*- coding: utf-8 -*-
"""《西游记》分词语料的只读访问层。"""
from __future__ import annotations

from collections import Counter
from functools import cached_property
from typing import Any

from .common import ARTIFACTS_DIR, DATA_DIR, read_json


class CorpusStore:
    def __init__(self) -> None:
        self._stats: dict[str, Any] | None = None

    @cached_property
    def seg_lines(self) -> list[list[str]]:
        path = DATA_DIR / "xiyouji_seg.txt"
        return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @cached_property
    def counts(self) -> Counter[str]:
        return Counter(w for line in self.seg_lines for w in line)

    @property
    def stats(self) -> dict[str, Any]:
        if self._stats is None:
            meta_path = ARTIFACTS_DIR / "corpus_stats.json"
            if meta_path.exists():
                self._stats = read_json(meta_path)
            else:
                counts = self.counts
                tokens = sum(counts.values())
                self._stats = {
                    "sentences": len(self.seg_lines),
                    "tokens": tokens,
                    "unique": len(counts),
                    "vocab_ge_10": sum(1 for v in counts.values() if v >= 10),
                    "top_words": [{"word": w, "count": c} for w, c in counts.most_common(12)],
                    "samples": [],
                }
        return self._stats

    @property
    def samples(self) -> list[dict[str, Any]]:
        samples = self.stats.get("samples") or []
        if samples:
            return samples
        # 兜底：从语料里挑 3 条长度适中的句子
        out = []
        for line in self.seg_lines:
            if 9 <= len(line) <= 12:
                out.append({"tokens": line, "source": "xiyouji"})
            if len(out) >= 3:
                break
        return out


corpus_store = CorpusStore()
