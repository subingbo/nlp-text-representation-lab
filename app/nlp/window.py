# -*- coding: utf-8 -*-
"""滑动窗口与 CBOW / Skip-Gram 样本生成。"""
from __future__ import annotations

from typing import Any


def analyze_window(tokens: list[str], window: int, center: int | None = None) -> dict[str, Any]:
    cleaned = [str(t) for t in tokens if str(t).strip()]
    n = len(cleaned)
    if n == 0:
        raise ValueError("请先输入包含有效词语的句子")
    if n > 80:
        raise ValueError("句子太长，最多支持 80 个词，请截短后再观察窗口")
    if window < 1 or window > 6:
        raise ValueError("窗口大小 w 需要在 1 到 6 之间")
    if center is None:
        c = min(2, n - 1)
    else:
        c = max(0, min(n - 1, int(center)))
    w = int(window)

    items = []
    for i, tok in enumerate(cleaned):
        d = i - c
        if d == 0:
            role = "center"
        elif abs(d) <= w:
            role = "context"
        else:
            role = "outside"
        items.append({"index": i, "token": tok, "distance": d, "role": role})

    lo = max(0, c - w)
    hi = min(n - 1, c + w)

    def context_of(i: int) -> list[dict[str, Any]]:
        ctx = []
        for j in range(max(0, i - w), min(n, i + w + 1)):
            if j == i:
                continue
            ctx.append(
                {
                    "index": j,
                    "token": cleaned[j],
                    "side": "left" if j < i else "right",
                    "distance": abs(j - i),
                }
            )
        return ctx

    ctx_now = context_of(c)
    windows = []
    sg_total = 0
    cbow_total = 0
    for i, tok in enumerate(cleaned):
        l = max(0, i - w)
        r = min(n - 1, i + w)
        cnt = r - l  # 窗口内除中心词外的词数
        if cnt > 0:
            cbow_total += 1
        sg_total += cnt
        windows.append(
            {
                "index": i,
                "token": tok,
                "lo": l,
                "hi": r,
                "left_pct": round(l / n * 100, 3),
                "width_pct": round((r - l + 1) / n * 100, 3),
                "context_indices": [j for j in range(l, r + 1) if j != i],
                "context_count": cnt,
            }
        )

    current_cbow = (
        {"context": ctx_now, "target": {"index": c, "token": cleaned[c]}} if ctx_now else None
    )
    current_sg = [
        {
            "center": {"index": c, "token": cleaned[c]},
            "target": {"index": x["index"], "token": x["token"]},
            "side": x["side"],
            "distance": x["distance"],
        }
        for x in ctx_now
    ]

    return {
        "tokens": cleaned,
        "window": w,
        "center": c,
        "center_word": cleaned[c],
        "lo": lo,
        "hi": hi,
        "items": items,
        "context": ctx_now,
        "context_count": len(ctx_now),
        "current_cbow": current_cbow,
        "current_sg": current_sg,
        "windows": windows,
        "counts": {
            "cbow": cbow_total,
            "sg": sg_total,
            "ratio": round(sg_total / cbow_total, 2) if cbow_total else 0.0,
            "tokens": n,
        },
        "formula": "CBOW：每个中心词 1 条样本；Skip-Gram：每个中心词对每个上下文词各产生 1 条样本（边界自动截断）。",
        "conclusion": (
            f"窗口 w={w} 时，中心词「{cleaned[c]}」左右各看 {w} 个词，实际框入 {len(ctx_now)} 个上下文词"
            f"（句子边界会截断）。整句 CBOW 产生 {cbow_total} 条样本，Skip-Gram 产生 {sg_total} 条样本。"
        ),
    }
