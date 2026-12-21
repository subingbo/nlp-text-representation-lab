# -*- coding: utf-8 -*-
"""手写 PyTorch CBOW / Skip-Gram（负采样），用于预训练产物和实时训练实验。"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F


def pick_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_cbow_arrays(seqs: list[list[int]], window: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 centers[M], contexts[M, 2*window]（不足用 -1 补齐）。"""
    centers: list[int] = []
    contexts: list[list[int]] = []
    width = 2 * window
    for seq in seqs:
        n = len(seq)
        if n < 2:
            continue
        for i, center in enumerate(seq):
            lo = max(0, i - window)
            hi = min(n, i + window + 1)
            ctx = [seq[j] for j in range(lo, hi) if j != i]
            if not ctx:
                continue
            row = ctx + [-1] * (width - len(ctx))
            centers.append(center)
            contexts.append(row)
    if not centers:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, width), dtype=np.int64)
    return np.asarray(centers, dtype=np.int64), np.asarray(contexts, dtype=np.int64)


def build_sg_arrays(seqs: list[list[int]], window: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 centers[M], positives[M]。"""
    centers: list[int] = []
    positives: list[int] = []
    for seq in seqs:
        n = len(seq)
        for i, center in enumerate(seq):
            for j in range(max(0, i - window), min(n, i + window + 1)):
                if j != i:
                    centers.append(center)
                    positives.append(seq[j])
    return np.asarray(centers, dtype=np.int64), np.asarray(positives, dtype=np.int64)


def train_word2vec(
    algorithm: str,
    id_seqs: list[list[int]],
    vocab_size: int,
    dim: int = 128,
    window: int = 3,
    negatives: int = 5,
    epochs: int = 12,
    lr: float = 0.003,
    batch_size: int = 1024,
    device: torch.device | str | None = None,
    seed: int = 42,
    on_epoch: Callable[[int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    snapshot_ids: np.ndarray | list[int] | None = None,
    snapshot_epochs: set[int] | None = None,
    snapshot_every: int = 1,
) -> dict[str, Any]:
    """训练 CBOW 或 Skip-Gram（负采样）。

    返回：
      w_in: [V, dim] float32, w_out: [V, dim] float32
      loss_history: list[float] 每个 epoch 的平均损失（每个正样本对的损失）
      snapshots: list[{epoch, vectors}]（仅当传入 snapshot_ids）
      pairs: 每轮正样本对数
    """
    if algorithm not in {"cbow", "sg"}:
        raise ValueError("algorithm 必须是 cbow 或 sg")
    dev = torch.device(device) if device is not None else pick_device()
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = np.bincount(np.asarray([i for seq in id_seqs for i in seq], dtype=np.int64), minlength=vocab_size).astype(np.float64)
    counts = np.maximum(counts, 1e-9)
    pow_probs = counts ** 0.75
    pow_probs = pow_probs / pow_probs.sum()
    neg_probs_t = torch.tensor(pow_probs, dtype=torch.float32, device=dev)

    if algorithm == "cbow":
        centers_np, contexts_np = build_cbow_arrays(id_seqs, window)
        if len(centers_np) == 0:
            raise ValueError("没有可用的训练样本，请提供更长的语料")
        pairs_per_epoch = int(len(centers_np))
    else:
        centers_np, contexts_np = build_sg_arrays(id_seqs, window)
        if len(centers_np) == 0:
            raise ValueError("没有可用的训练样本，请提供更长的语料")
        pairs_per_epoch = int(len(centers_np))

    centers_t = torch.tensor(centers_np, dtype=torch.long, device=dev)
    contexts_t = torch.tensor(contexts_np, dtype=torch.long, device=dev)

    bound = 0.5 / max(dim, 1)
    w_in = (torch.rand(vocab_size, dim, device=dev) * 2 - 1) * bound
    w_out = torch.zeros(vocab_size, dim, device=dev)
    w_in.requires_grad_(True)
    w_out.requires_grad_(True)
    optimizer = torch.optim.Adam([w_in, w_out], lr=lr)

    snap_ids_t: torch.Tensor | None = None
    want_snapshots = snapshot_ids is not None and len(list(snapshot_ids)) > 0
    if want_snapshots:
        snap_ids_t = torch.tensor(list(snapshot_ids), dtype=torch.long, device=dev)

    def snapshot() -> np.ndarray:
        assert snap_ids_t is not None
        return w_in[snap_ids_t].detach().cpu().numpy().astype(np.float32).copy()

    snapshots: list[dict[str, Any]] = []
    if want_snapshots:
        snapshots.append({"epoch": 0, "vectors": snapshot()})

    loss_history: list[float] = []
    n_total = len(centers_np)
    eps = 1e-7
    ctx_width = 2 * window

    for epoch in range(1, epochs + 1):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("训练已取消")
        perm = torch.randperm(n_total, device=dev)
        total_loss = 0.0
        total_rows = 0

        for start in range(0, n_total, batch_size):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("训练已取消")
            idx = perm[start : start + batch_size]
            bsz = int(idx.numel())
            neg = torch.multinomial(neg_probs_t, num_samples=bsz * negatives, replacement=True).view(bsz, negatives)
            optimizer.zero_grad(set_to_none=True)

            if algorithm == "cbow":
                ctx = contexts_t[idx]  # [B, 2w]
                mask = (ctx >= 0).float()
                ctx_safe = ctx.clamp(min=0)
                ctx_vec = w_in[ctx_safe]  # [B, 2w, d]
                emb = (ctx_vec * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                pos_id = centers_t[idx]
            else:
                emb = w_in[centers_t[idx]]
                pos_id = contexts_t[idx]

            pos_score = (emb * w_out[pos_id]).sum(dim=1)  # [B]
            neg_vec = w_out[neg]  # [B, K, d]
            neg_score = torch.einsum("bd,bkd->bk", emb, neg_vec)
            pos_loss = F.logsigmoid(pos_score)
            neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
            loss = -(pos_loss + neg_loss).mean() / (negatives + 1)
            # 注意：负样本项在公式中是求和，这里除以 (K+1) 仅为了日志数值更容易比较
            # 梯度缩放是常数，不改变最优方向；报告统一使用该口径。
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu().item()) * bsz
            total_rows += bsz

        avg_loss = total_loss / max(total_rows, 1)
        loss_history.append(round(float(avg_loss), 6))
        if want_snapshots and (
            epoch == epochs
            or epoch == 1
            or epoch in (snapshot_epochs or set())
            or (snapshot_every > 0 and epoch % snapshot_every == 0)
        ):
            snapshots.append({"epoch": epoch, "vectors": snapshot()})
        if on_epoch is not None:
            on_epoch(epoch, avg_loss)

    if want_snapshots and snapshots[-1]["epoch"] != epochs:
        snapshots.append({"epoch": epochs, "vectors": snapshot()})

    return {
        "w_in": w_in.detach().cpu().numpy().astype(np.float32),
        "w_out": w_out.detach().cpu().numpy().astype(np.float32),
        "loss_history": loss_history,
        "snapshots": snapshots,
        "pairs": pairs_per_epoch,
        "device": str(dev),
    }


def train_word2vec_softmax(
    algorithm: str,
    id_seqs: list[list[int]],
    vocab_size: int,
    dim: int = 128,
    window: int = 3,
    epochs: int = 20,
    lr: float = 0.003,
    batch_size: int = 512,
    device: torch.device | str | None = None,
    seed: int = 42,
    on_epoch: Callable[[int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """完整 Softmax 版本：对全部 V 个词做归一化交叉熵。

    预训练模型使用这个版本，预测时输出的概率是经过全词表归一化的真实概率；
    实时训练实验室使用负采样近似，便于快速看到训练过程。
    """
    if algorithm not in {"cbow", "sg"}:
        raise ValueError("algorithm 必须是 cbow 或 sg")
    dev = torch.device(device) if device is not None else pick_device()
    torch.manual_seed(seed)
    np.random.seed(seed)

    if algorithm == "cbow":
        centers_np, ctx_np = build_cbow_arrays(id_seqs, window)
        if len(centers_np) == 0:
            raise ValueError("没有可用的训练样本，请提供更长的语料")
    else:
        centers_np, ctx_np = build_sg_arrays(id_seqs, window)
        if len(centers_np) == 0:
            raise ValueError("没有可用的训练样本，请提供更长的语料")

    centers_t = torch.tensor(centers_np, dtype=torch.long, device=dev)
    targets_t = torch.tensor(ctx_np, dtype=torch.long, device=dev)
    n_total = int(len(centers_np))

    bound = 0.5 / max(dim, 1)
    w_in = ((torch.rand(vocab_size, dim, device=dev) * 2 - 1) * bound).requires_grad_(True)
    w_out = torch.zeros(vocab_size, dim, device=dev, requires_grad=True)
    optimizer = torch.optim.Adam([w_in, w_out], lr=lr)

    loss_history: list[float] = []
    for epoch in range(1, epochs + 1):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("训练已取消")
        perm = torch.randperm(n_total, device=dev)
        total_loss = 0.0
        for start in range(0, n_total, batch_size):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("训练已取消")
            idx = perm[start : start + batch_size]
            bsz = int(idx.numel())
            if algorithm == "cbow":
                ctx = targets_t[idx]
                mask = (ctx >= 0).float()
                ctx_vec = w_in[ctx.clamp(min=0)]
                emb = (ctx_vec * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                tgt = centers_t[idx]
            else:
                emb = w_in[centers_t[idx]]
                tgt = targets_t[idx]
            logits = emb @ w_out.t()
            loss = F.cross_entropy(logits, tgt)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * bsz
        avg_loss = total_loss / max(n_total, 1)
        loss_history.append(round(float(avg_loss), 6))
        if on_epoch is not None:
            on_epoch(epoch, avg_loss)

    return {
        "w_in": w_in.detach().cpu().numpy().astype(np.float32),
        "w_out": w_out.detach().cpu().numpy().astype(np.float32),
        "loss_history": loss_history,
        "pairs": n_total,
        "device": str(dev),
    }
