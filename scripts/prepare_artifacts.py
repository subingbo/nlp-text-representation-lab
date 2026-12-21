# -*- coding: utf-8 -*-
"""生成网站所需的真实产物：语料统计、CBOW/Skip-Gram 模型、LSA、Huffman、投影坐标、BERT 预设。

用法（在项目根目录执行）：
    python scripts/prepare_artifacts.py
    python scripts/prepare_artifacts.py --skip-bert   # 不计算 BERT 预设的逐层结果
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from app.nlp.common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    build_huffman,
    l2_normalize,
    read_json,
    sample_negative_table,
    write_json,
)
from app.nlp.corpus import corpus_store
from app.nlp.lsa import build_builtin_lsa, save_builtin_lsa
from app.nlp.word2vec import pick_device, train_word2vec_softmax

CURATED_SAMPLES = [
    ["那唐僧", "睡不著", "正", "沙僧", "讲", "行者", "哄", "八戒", "久", "回之事"],
    ["口中", "骂", "那泼物", "快", "送", "唐僧", "师父", "八戒", "师兄", "出来"],
    ["行者", "闻言", "吩咐", "沙僧", "八戒", "保护", "师父", "教", "土地", "陪伴", "勿", "回"],
]

DEMO_HUFF_WORDS = [
    "行者", "八戒", "师父", "三藏", "大圣", "唐僧", "菩萨", "沙僧",
    "和尚", "妖精", "金箍棒", "芭蕉扇", "牛魔王", "人参果", "火焰山", "红孩儿",
]

# 预训练模型使用完整 Softmax（全词表交叉熵）训练，预测页输出的 Top5 是归一化后的真实概率。
# 负采样只用于实时训练实验室与第 05 个实验的加速演示。
CBOW_CFG = dict(epochs=30, lr=0.003, window=3, dim=128, batch_size=512)
SG_CFG = dict(epochs=15, lr=0.003, window=3, dim=128, batch_size=1024)


def step(title: str) -> None:
    print(f"\n===== {title} =====", flush=True)


def make_corpus_stats() -> None:
    step("1/6 语料统计")
    seg_lines = corpus_store.seg_lines
    counts = corpus_store.counts
    clean_text = (DATA_DIR / "xiyouji_clean.txt").read_text(encoding="utf-8")
    stats = {
        "sentences": len(seg_lines),
        "tokens": int(sum(counts.values())),
        "unique": len(counts),
        "vocab_ge_10": int(sum(1 for v in counts.values() if v >= 10)),
        "clean_sentences": len([x for x in clean_text.splitlines() if x.strip()]),
        "clean_mb": round(len(clean_text.encode("utf-8")) / 1024 / 1024, 2),
        "top_words": [{"word": w, "count": int(c)} for w, c in counts.most_common(12)],
        "samples": [{"tokens": toks, "source": "xiyouji"} for toks in CURATED_SAMPLES],
        "corpus_name": "《西游记》公版文本（Project Gutenberg）",
    }
    for toks in CURATED_SAMPLES:
        missing = [t for t in toks if t not in counts]
        if missing:
            print(f"  [warn] 自选例句含未在分词语料中的词：{missing}")
    write_json(ARTIFACTS_DIR / "corpus_stats.json", stats)
    print(f"句子 {stats['sentences']:,} ｜ 词元 {stats['tokens']:,} ｜ 唯一词 {stats['unique']:,} ｜ ≥10 次 {stats['vocab_ge_10']:,}")


def train_static_models() -> None:
    step("2/6 训练 CBOW / Skip-Gram（完整 Softmax）")
    counts = corpus_store.counts
    vocab = [w for w, _ in sorted(((w, c) for w, c in counts.items() if c >= 10), key=lambda x: (-x[1], x[0]))]
    index = {w: i for i, w in enumerate(vocab)}
    freq = np.asarray([counts[w] for w in vocab], dtype=np.int64)
    id_seqs: list[list[int]] = []
    for line in corpus_store.seg_lines:
        ids = [index[w] for w in line if w in index]
        if len(ids) >= 2:
            id_seqs.append(ids)
    V = len(vocab)
    device = pick_device()
    print(f"词表 V={V:,}，有效句子 {len(id_seqs):,}，device={device}", flush=True)

    metas: dict[str, dict] = {}
    for name, algorithm, cfg in (("cbow", "cbow", CBOW_CFG), ("sg", "sg", SG_CFG)):
        t0 = time.time()
        print(f"\n训练 {name.upper()}：{cfg}", flush=True)

        def on_epoch(epoch: int, loss: float) -> None:
            if epoch == 1 or epoch % max(1, cfg["epochs"] // 5) == 0 or epoch == cfg["epochs"]:
                print(f"  {name} epoch {epoch:02d}/{cfg['epochs']}  loss={loss:.5f}  ({time.time() - t0:.1f}s)", flush=True)

        result = train_word2vec_softmax(
            algorithm=algorithm,
            id_seqs=id_seqs,
            vocab_size=V,
            device=device,
            seed=42,
            on_epoch=on_epoch,
            **cfg,
        )
        np.savez_compressed(
            ARTIFACTS_DIR / f"{name}.npz",
            w_in=result["w_in"].astype(np.float32),
            w_out=result["w_out"].astype(np.float32),
            vocab=np.array(vocab),
            freq=freq.astype(np.int32),
        )
        metas[name] = {
            "name": name.upper() if name == "cbow" else "Skip-Gram",
            "algorithm": name,
            "corpus": "《西游记》分词语料（xiyouji_seg.txt）",
            "vocab_rule": "词频 ≥ 10",
            "vocab_size": V,
            "dim": cfg["dim"],
            "window": cfg["window"],
            "objective": "完整 Softmax（全词表交叉熵）",
            "epochs": cfg["epochs"],
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "optimizer": "Adam",
            "pairs_per_epoch": result["pairs"],
            "loss_history": result["loss_history"],
            "final_loss": result["loss_history"][-1],
            "loss_note": "每个训练位置上的全词表交叉熵（自然对数）",
            "trained_with": "PyTorch 手写实现（scripts/prepare_artifacts.py）",
            "device": result["device"],
        }
        # 训练后快速自检
        normed = l2_normalize(result["w_in"]).astype(np.float32)
        for w in ["行者", "八戒", "师父"]:
            i = index[w]
            order = np.argsort(-(normed @ normed[i]))
            neigh = [vocab[int(j)] for j in order if int(j) != i][:5]
            print(f"  {name} 近邻[{w}]：{'、'.join(neigh)}", flush=True)
        print(f"  {name} 完成，用时 {time.time() - t0:.1f}s，最终 loss={result['loss_history'][-1]:.5f}", flush=True)

    write_json(ARTIFACTS_DIR / "models.json", metas)


def build_projection_json() -> None:
    step("3/6 计算二维投影（PCA / t-SNE）")
    projections: dict[str, dict] = {}
    n_points = 600
    for name in ("cbow", "sg"):
        data = np.load(ARTIFACTS_DIR / f"{name}.npz", allow_pickle=False)
        w_in = data["w_in"].astype(np.float64)
        vocab = [str(x) for x in data["vocab"].tolist()]
        freq = data["freq"].astype(np.int64)
        idx = np.argsort(-freq, kind="stable")[:n_points]
        X = w_in[idx]
        words = [vocab[int(i)] for i in idx]
        f = [int(freq[int(i)]) for i in idx]
        t0 = time.time()
        pca_xy = PCA(n_components=2, random_state=42).fit_transform(X)
        import inspect

        # 使用 exact 方法：不依赖 Barnes-Hut 的 threadpoolctl（部分 Windows 环境会报错）
        tsne_kwargs = dict(
            n_components=2,
            perplexity=25,
            init="pca",
            learning_rate="auto",
            method="exact",
            random_state=42,
        )
        if "max_iter" in inspect.signature(TSNE).parameters:
            tsne_kwargs["max_iter"] = 500
        else:
            tsne_kwargs["n_iter"] = 500
        tsne_xy = TSNE(**tsne_kwargs).fit_transform(X)
        projections[name] = {
            "pca": {
                "words": words,
                "x": [round(float(v), 5) for v in pca_xy[:, 0]],
                "y": [round(float(v), 5) for v in pca_xy[:, 1]],
                "freq": f,
            },
            "tsne": {
                "words": words,
                "x": [round(float(v), 5) for v in tsne_xy[:, 0]],
                "y": [round(float(v), 5) for v in tsne_xy[:, 1]],
                "freq": f,
            },
        }
        print(f"  {name}: {len(words)} 个词，PCA + t-SNE 用时 {time.time() - t0:.1f}s", flush=True)
    write_json(ARTIFACTS_DIR / "projections.json", projections)


def build_lsa_artifact() -> None:
    step("4/6 构建 LSA 模型")
    t0 = time.time()
    model = build_builtin_lsa(corpus_store.seg_lines, n_docs=80, max_terms=100)
    save_builtin_lsa(model)
    print(f"  {model.n_terms} 词 × {model.n_docs} 文档，rank={model.rank}，explained(k=12)={model.payload(12)['explained_total']:.3f}，用时 {time.time() - t0:.1f}s")
    print(f"  词表前 12：{'、'.join(model.terms[:12])}")
    for k in (4, 12, 24):
        q = model.query_term("行者", k=k)
        neigh_text = "、".join(f"{x['word']}({x['score']:.2f})" for x in q["results"][:5])
        print(f"  k={k} 行者近邻：{neigh_text}")


def build_accel_artifact() -> None:
    step("5/6 构建 Huffman / 负采样统计")
    counts = corpus_store.counts
    vocab = [w for w, _ in sorted(((w, c) for w, c in counts.items() if c >= 10), key=lambda x: (-x[1], x[0]))]
    freq = {w: int(counts[w]) for w in vocab}
    huff = build_huffman(freq)
    V = len(vocab)
    H = 0.0
    total = sum(freq.values())
    for w, f in freq.items():
        p = f / total
        H -= p * math.log2(p)
    demo_words = [w for w in DEMO_HUFF_WORDS if w in freq]
    accel = {
        "V": V,
        "K_default": 5,
        "demo_words": demo_words,
        "log2_v": round(math.log2(V), 4),
        "full_huffman": {
            "avg_depth": round(huff["avg_depth"], 4),
            "max_depth": huff["max_depth"],
            "entropy": round(H, 4),
            "total_freq": huff["total_freq"],
            "top_words": [
                {
                    "word": w,
                    "freq": int(freq[w]),
                    "code": huff["codes"][w]["code"],
                    "depth": huff["codes"][w]["depth"],
                }
                for w in demo_words
            ],
        },
        "ns_table": sample_negative_table(freq, top_n=6, bottom_n=3),
    }
    write_json(ARTIFACTS_DIR / "accel.json", accel)
    print(f"  V={V}，log2V={accel['log2_v']}，全词表 Huffman 平均路径 {accel['full_huffman']['avg_depth']}，最大深度 {accel['full_huffman']['max_depth']}，熵 {accel['full_huffman']['entropy']}")
    for row in accel["full_huffman"]["top_words"]:
        print(f"    {row['word']}: freq={row['freq']} depth={row['depth']} code={row['code']}")


def build_bert_presets(skip_bert: bool) -> None:
    step("6/6 BERT 预设结果")
    base = read_json(DATA_DIR / "bert_result.json")
    out_path = ARTIFACTS_DIR / "bert_presets.json"
    if skip_bert:
        existing = read_json(out_path) if out_path.exists() else None
        has_live = bool(existing and all(c.get("live_amb") and c.get("live_same") for c in existing.get("cases", [])))
        if has_live:
            print("  已跳过实时 BERT，保留现有含逐层曲线的预置结果")
        else:
            write_json(out_path, base)
            print("  [warn] 已跳过实时 BERT，且没有现成的逐层结果，只能写入原始 bert_result.json")
        return
    try:
        from app.nlp.bert_service import bert_service

        t0 = time.time()
        enriched = {**base, "cases": []}
        for case in base["cases"]:
            live_amb = bert_service.analyze(case["sentA"], case["sentB"], case["word"])
            # “同义对照句”与哪一句配对取决于义项分布：
            # 苹果/花：sentA 与 sentA2 同义；阳光：sentB（太阳光）与 sentA2（太阳光）同义。
            candidates = {
                "sentA": bert_service.analyze(case["sentA"], case["sentA2"], case["word"]),
                "sentB": bert_service.analyze(case["sentB"], case["sentA2"], case["word"]),
            }
            baseline_with = min(candidates, key=lambda k: abs(candidates[k]["cosine"] - case["cos_same"]))
            live_same = candidates[baseline_with]
            row = {
                **case,
                "baseline_with": baseline_with,
                "live_amb": live_amb,
                "live_same": live_same,
            }
            enriched["cases"].append(row)
            print(
                f"  {case['word']}: 预存 amb={case['cos_amb']:.4f}/same={case['cos_same']:.4f} ｜ "
                f"实时 amb={live_amb['cosine']:.4f}，同义基线 [{baseline_with}]={live_same['cosine']:.4f}",
                flush=True,
            )
        write_json(out_path, enriched)
        print(f"  BERT 预设完成，用时 {time.time() - t0:.1f}s，device={bert_service.device}")
    except Exception as exc:  # noqa: BLE001
        write_json(out_path, base)
        print(f"  [warn] BERT 实时计算失败，已退回原始数值：{exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bert", action="store_true")
    parser.add_argument("--skip-train", action="store_true", help="跳过 CBOW/SG 训练（复用已有 npz）")
    parser.add_argument("--skip-projections", action="store_true")
    parser.add_argument("--skip-lsa", action="store_true")
    parser.add_argument("--skip-accel", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    make_corpus_stats()
    if not args.skip_train:
        train_static_models()
    if not args.skip_projections:
        build_projection_json()
    if not args.skip_lsa:
        build_lsa_artifact()
    if not args.skip_accel:
        build_accel_artifact()
    build_bert_presets(args.skip_bert)
    print(f"\n全部产物已写入 {ARTIFACTS_DIR}，总用时 {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
