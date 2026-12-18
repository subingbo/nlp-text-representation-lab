# -*- coding: utf-8 -*-
"""实时训练任务：后台线程训练小语料 CBOW / Skip-Gram，通过事件流回传进度。"""
from __future__ import annotations

import threading
import time
import uuid
from collections import Counter
from typing import Any

import numpy as np

from .common import l2_normalize, split_sentences
from .word2vec import pick_device, train_word2vec

# 复用 common.clean_tokens_line，但避免模块循环依赖，这里直接导入
from .common import clean_tokens_line

MAX_VOCAB = 300
MAX_TOKENS = 12000
DISPLAY_WORDS = 36
MAX_CORPUS_CHARS = 6000


class TrainingJob:
    def __init__(self, job_id: str, config: dict[str, Any]) -> None:
        self.id = job_id
        self.config = config
        self.events: list[dict[str, Any]] = []
        self.done = False
        self.cancel_event = threading.Event()
        self.created_at = time.time()
        self.lock = threading.Lock()

    def emit(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events.append(event)

    def finish(self) -> None:
        with self.lock:
            self.done = True

    def snapshot_events(self, cursor: int) -> tuple[list[dict[str, Any]], bool]:
        with self.lock:
            return self.events[cursor:], self.done


class TrainingManager:
    def __init__(self) -> None:
        self.jobs: dict[str, TrainingJob] = {}
        self._lock = threading.Lock()

    def start(self, config: dict[str, Any]) -> TrainingJob:
        job_id = uuid.uuid4().hex[:12]
        job = TrainingJob(job_id, config)
        with self._lock:
            # 清理超过 1 小时的旧任务，避免内存累积
            now = time.time()
            for k in list(self.jobs.keys()):
                if now - self.jobs[k].created_at > 3600:
                    self.jobs.pop(k, None)
            self.jobs[job_id] = job
        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True, name=f"train-{job_id}")
        thread.start()
        return job

    def get(self, job_id: str) -> TrainingJob | None:
        return self.jobs.get(job_id)

    def _run_job(self, job: TrainingJob) -> None:
        cfg = job.config
        try:
            corpus = str(cfg.get("corpus", ""))
            raw_sentences = split_sentences(corpus)
            seqs_tokens: list[list[str]] = []
            for sent in raw_sentences:
                toks = clean_tokens_line(sent)
                if len(toks) >= 1:
                    seqs_tokens.append(toks)
            total_tokens = sum(len(s) for s in seqs_tokens)
            if total_tokens < 24 or len(seqs_tokens) < 2:
                raise ValueError("语料太短了：至少需要 2 句、约 24 个有效词。可以多粘贴几句再试。")
            if total_tokens > MAX_TOKENS:
                raise ValueError(f"语料超过 {MAX_TOKENS} 个有效词，请缩减后再训练。")

            counts = Counter(t for s in seqs_tokens for t in s)
            if len(counts) < 4:
                raise ValueError("不同词语少于 4 个，模型学不到有用的关系。请换一段更丰富的语料。")
            ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_VOCAB]
            vocab = [w for w, _ in ordered]
            index = {w: i for i, w in enumerate(vocab)}
            freq = np.asarray([c for _, c in ordered], dtype=np.int64)
            id_seqs: list[list[int]] = []
            for s in seqs_tokens:
                ids = [index[w] for w in s if w in index]
                if len(ids) >= 2:
                    id_seqs.append(ids)
            if not id_seqs:
                raise ValueError("过滤后没有长度 ≥2 的句子，无法按窗口取上下文。")
            kept_tokens = sum(len(s) for s in id_seqs)
            V = len(vocab)
            dim = int(cfg.get("dim", 32))
            window = int(cfg.get("window", 2))
            negatives = int(cfg.get("negatives", 5))
            epochs = int(cfg.get("epochs", 30))
            lr = float(cfg.get("lr", 0.01))
            display_words = vocab[: min(DISPLAY_WORDS, V)]
            display_ids = list(range(len(display_words)))
            snapshot_every = max(1, epochs // 12)

            job.emit(
                {
                    "type": "start",
                    "job_id": job.id,
                    "config": {**cfg, "epochs": epochs, "dim": dim, "window": window, "negatives": negatives},
                    "vocab_size": V,
                    "tokens": kept_tokens,
                    "sentences": len(id_seqs),
                    "display_words": display_words,
                    "epochs": epochs,
                }
            )

            def on_epoch(epoch: int, loss: float) -> None:
                job.emit({"type": "epoch", "epoch": epoch, "epochs": epochs, "loss": round(float(loss), 6)})

            algorithm = str(cfg.get("algorithm", "cbow"))
            # 小语料上 CBOW 用较小 batch 的随机更新可以避免所有词向量挤到同一个方向；
            # Skip-Gram 样本对多，batch 256 足够稳定。
            default_batch = 64 if algorithm == "cbow" else 256
            result = train_word2vec(
                algorithm=algorithm,
                id_seqs=id_seqs,
                vocab_size=V,
                dim=dim,
                window=window,
                negatives=negatives,
                epochs=epochs,
                lr=lr,
                batch_size=int(cfg.get("batch_size", default_batch)),
                device=pick_device(),
                seed=int(cfg.get("seed", 42)),
                on_epoch=on_epoch,
                should_cancel=job.cancel_event.is_set,
                snapshot_ids=display_ids,
                snapshot_every=snapshot_every,
            )

            if job.cancel_event.is_set():
                raise InterruptedError("训练已取消")

            # 先发一个“正在整理结果”的小状态并非必需；结果整理很快
            snapshots = result["snapshots"]
            final_vecs = snapshots[-1]["vectors"].astype(np.float64)
            mean_final = final_vecs.mean(axis=0)
            _, S, Vt = np.linalg.svd(final_vecs - mean_final, full_matrices=False)
            basis = Vt[:2, :] if Vt.shape[0] >= 2 else np.vstack([Vt, np.zeros((1, Vt.shape[1]))])[:2, :]
            snapshot_payload = []
            for snap in snapshots:
                vecs = snap["vectors"].astype(np.float64)
                centered = vecs - vecs.mean(axis=0, keepdims=True)
                xy = centered @ basis.T
                snapshot_payload.append(
                    {
                        "epoch": int(snap["epoch"]),
                        "points": [[round(float(x), 5), round(float(y), 5)] for x, y in xy],
                    }
                )

            final_normed = l2_normalize(result["w_in"]).astype(np.float32)
            neighbor_rows = []
            for word in vocab[: min(10, V)]:
                i = index[word]
                scores = final_normed @ final_normed[i]
                order = np.argsort(-scores)
                neigh = []
                for j in order:
                    j = int(j)
                    if j == i:
                        continue
                    neigh.append({"word": vocab[j], "score": round(float(scores[j]), 4)})
                    if len(neigh) >= 5:
                        break
                neighbor_rows.append({"word": word, "freq": int(freq[i]), "neighbors": neigh})

            final_points = snapshot_payload[-1]["points"] if snapshot_payload else []
            done_payload = {
                "type": "done",
                "result": {
                    "job_id": job.id,
                    "algorithm": cfg.get("algorithm", "cbow"),
                    "config": {
                        "dim": dim,
                        "window": window,
                        "negatives": negatives,
                        "epochs": epochs,
                        "lr": lr,
                    },
                    "vocab_size": V,
                    "tokens": kept_tokens,
                    "sentences": len(id_seqs),
                    "pairs_per_epoch": int(result["pairs"]),
                    "loss_history": [round(float(x), 6) for x in result["loss_history"]],
                    "final_loss": round(float(result["loss_history"][-1]), 6),
                    "first_loss": round(float(result["loss_history"][0]), 6),
                    "display_words": display_words[: len(final_points)],
                    "snapshots": snapshot_payload,
                    "final_points": [
                        {"word": w, "x": p[0], "y": p[1]} for w, p in zip(display_words, final_points)
                    ],
                    "neighbors": neighbor_rows,
                    "freq": [int(x) for x in freq[: len(display_words)]],
                    "projection_note": "二维坐标由最终一轮向量做 PCA 得到；每一轮的向量都投影到同一组主轴上，因此点的移动反映了训练带来的向量变化。",
                    "device": result.get("device", "cpu"),
                    "elapsed_note": "小语料实验重点在于观察过程，近邻质量不等同于右侧的预训练模型。",
                },
            }
            job.emit(done_payload)
        except InterruptedError:
            job.emit({"type": "cancelled", "message": "训练已取消，可以调整参数后重新开始。"})
        except Exception as exc:  # noqa: BLE001
            job.emit({"type": "error", "message": f"训练失败：{exc}"})
        finally:
            job.finish()


training_manager = TrainingManager()
