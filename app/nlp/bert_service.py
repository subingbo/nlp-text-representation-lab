# -*- coding: utf-8 -*-
"""BERT 动态词向量：按需加载 bert-base-chinese，取最后 4 层均值计算上下文相似度。"""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import torch

MODEL_NAME = "bert-base-chinese"
LAYER_NOTE = "最后 4 层隐藏状态取均值（第 9–12 层）"


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1), dim=1).item())


class BertService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cpu")
        self._preload_started = False

    @property
    def available(self) -> bool:
        return self.state == "ready" and self.model is not None

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "ready": self.available,
            "model": MODEL_NAME,
            "device": str(self.device),
            "layer_note": LAYER_NOTE,
            "error": self.error,
        }

    def preload_async(self) -> None:
        if self._preload_started:
            return
        self._preload_started = True
        thread = threading.Thread(target=self._safe_load, daemon=True, name="bert-preload")
        thread.start()

    def _safe_load(self) -> None:
        try:
            self.ensure_loaded()
        except Exception:  # noqa: BLE001
            pass

    def ensure_loaded(self) -> None:
        if self.available:
            return
        with self._lock:
            if self.available:
                return
            self.state = "loading"
            self.error = None
            try:
                from transformers import AutoModel, AutoTokenizer

                t0 = time.time()
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
                self.model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True)
                self.model.to(self.device)
                self.model.eval()
                self.state = "ready"
                self.error = None
                _ = time.time() - t0
            except Exception as exc:  # noqa: BLE001
                self.state = "error"
                self.error = f"无法加载 {MODEL_NAME}：{exc}"
                self.model = None
                raise RuntimeError(self.error) from exc

    def sentence_similarity(self, text_a: str, text_b: str) -> dict[str, Any]:
        """文镜查重用：最后 4 层隐藏状态做均值池化，返回两段文本的句向量余弦。"""
        a = (text_a or "").strip()
        b = (text_b or "").strip()
        if not a or not b:
            raise ValueError("请填写两段文本")
        self.ensure_loaded()
        assert self.tokenizer is not None and self.model is not None
        enc = self.tokenizer(
            [a, b],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        token_counts = enc["attention_mask"].sum(dim=1).tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
            hidden_states = out.hidden_states
            if hidden_states is None or len(hidden_states) < 4:
                raise RuntimeError("模型没有返回足够的隐藏层状态")
            last4 = torch.stack(hidden_states[-4:], dim=0).mean(dim=0)  # [B, L, H]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (last4 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            score = float((normed[0] * normed[1]).sum().item())
        return {
            "score": round(score, 4),
            "model": MODEL_NAME,
            "layers_used": "最后 4 层（第 9–12 层）均值池化",
            "dim": int(pooled.shape[-1]),
            "device": str(self.device),
            "token_counts": [int(x) for x in token_counts],
            "truncated": any(int(x) >= 256 for x in token_counts),
        }

    def analyze(self, sentence_a: str, sentence_b: str, target: str) -> dict[str, Any]:
        a = (sentence_a or "").strip()
        b = (sentence_b or "").strip()
        w = (target or "").strip()
        if not a or not b:
            raise ValueError("请填写两个句子")
        if not w:
            raise ValueError("请填写目标词")
        if len(a) > 220 or len(b) > 220:
            raise ValueError("单句最多 220 个字符，请缩短句子后再试")
        if len(w) > 24:
            raise ValueError("目标词最多 24 个字符")
        if w not in a:
            raise ValueError(f"目标词「{w}」没有出现在句子 A 中，请检查输入")
        if w not in b:
            raise ValueError(f"目标词「{w}」没有出现在句子 B 中，请检查输入")

        self.ensure_loaded()
        assert self.tokenizer is not None and self.model is not None

        tok = self.tokenizer
        enc = tok(
            [a, b],
            return_tensors="pt",
            return_offsets_mapping=True,
            padding=True,
            truncation=True,
            max_length=256,
        )
        offsets = enc.pop("offset_mapping").tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
        hidden_states = out.hidden_states  # tuple: embedding + 12 layers
        if hidden_states is None or len(hidden_states) < 5:
            raise RuntimeError("模型没有返回足够的隐藏层状态")

        ids = enc["input_ids"].detach().cpu().tolist()
        targets = [(a.index(w), a.index(w) + len(w)), (b.index(w), b.index(w) + len(w))]
        token_rows: list[list[dict[str, Any]]] = []
        index_rows: list[list[int]] = []
        for si in range(2):
            rows = []
            idxs = []
            start, end = targets[si]
            raw_tokens = tok.convert_ids_to_tokens(ids[si])
            for ti, (ts, te) in enumerate(offsets[si]):
                overlaps = te > ts and ts < end and te > start
                if overlaps:
                    idxs.append(ti)
                tok_text = raw_tokens[ti]
                rows.append(
                    {
                        "token": tok_text,
                        "position": ti,
                        "is_target": bool(overlaps),
                    }
                )
            if not idxs:
                raise ValueError(f"目标词「{w}」在句子 {'AB'[si]} 中无法对齐到 BERT 的词片，请换一个词试试")
            token_rows.append(rows)
            index_rows.append(idxs)

        # 最后 4 层均值
        last4 = torch.stack(hidden_states[-4:], dim=0).mean(dim=0)  # [B, L, H]
        final_vecs = []
        for si in range(2):
            idx = torch.tensor(index_rows[si], dtype=torch.long, device=self.device)
            final_vecs.append(last4[si, idx, :].mean(dim=0))
        cos_final = _cos(final_vecs[0], final_vecs[1])

        layer_cosine = []
        for li, h in enumerate(hidden_states[1:], start=1):
            vs = []
            for si in range(2):
                idx = torch.tensor(index_rows[si], dtype=torch.long, device=self.device)
                vs.append(h[si, idx, :].mean(dim=0))
            layer_cosine.append({"layer": li, "cosine": round(_cos(vs[0], vs[1]), 4)})

        def preview(v: torch.Tensor) -> list[float]:
            arr = v.detach().cpu().numpy().reshape(-1)
            return [round(float(x), 4) for x in arr[:24]]

        def target_token_texts(si: int) -> list[str]:
            return [token_rows[si][i]["token"] for i in index_rows[si]]

        return {
            "sentence_a": a,
            "sentence_b": b,
            "target": w,
            "cosine": round(cos_final, 4),
            "static_cosine": 1.0,
            "gap": round(1.0 - cos_final, 4),
            "layer_cosine": layer_cosine,
            "layers_used": LAYER_NOTE,
            "model": MODEL_NAME,
            "dim": int(final_vecs[0].numel()),
            "tokens_a": token_rows[0],
            "tokens_b": token_rows[1],
            "target_tokens_a": target_token_texts(0),
            "target_tokens_b": target_token_texts(1),
            "vector_preview_a": preview(final_vecs[0]),
            "vector_preview_b": preview(final_vecs[1]),
            "norm_a": round(float(torch.linalg.vector_norm(final_vecs[0]).item()), 4),
            "norm_b": round(float(torch.linalg.vector_norm(final_vecs[1]).item()), 4),
            "device": str(self.device),
        }


bert_service = BertService()
