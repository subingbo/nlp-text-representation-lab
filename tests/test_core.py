# -*- coding: utf-8 -*-
"""核心算法单元测试：不依赖前端，不调用 BERT 推理。"""
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from app.nlp.accel_service import compute_cost, huffman_for_builtin, run_negative_demo
from app.nlp.common import ARTIFACTS_DIR, build_huffman, read_json, tokenize_detail
from app.nlp.embeddings import registry
from app.nlp.lsa import build_custom_lsa_from_lines
from app.nlp.window import analyze_window


def test_preprocess_steps_and_switches():
    text = "行者抡起金箍棒，八戒在旁大声喝彩。"
    out = tokenize_detail(text)
    assert out["tokens"] == ["行者", "抡", "起", "金箍棒", "八戒", "旁", "大声", "喝彩"]
    reasons = {r["token"]: r["reason"] for r in out["removed"]}
    assert reasons["，"] == "标点与空白"
    assert reasons["在"] == "停用词"
    kept_stop = tokenize_detail(text, keep_stopwords=True)
    assert "在" in kept_stop["tokens"]
    assert kept_stop["stats"]["kept_tokens"] == out["stats"]["kept_tokens"] + 1
    kept_punct = tokenize_detail(text, keep_punct=True)
    assert "，" in kept_punct["tokens"] and "。" in kept_punct["tokens"]


def test_window_roles_and_sample_counts():
    tokens = ["那唐僧", "睡不著", "正", "沙僧", "讲", "行者", "哄", "八戒", "久", "回之事"]
    res = analyze_window(tokens, window=2, center=5)
    assert res["center_word"] == "行者"
    assert res["lo"] == 3 and res["hi"] == 7
    assert [c["token"] for c in res["context"]] == ["沙僧", "讲", "哄", "八戒"]
    assert len(res["current_sg"]) == 4
    assert res["counts"]["cbow"] == 10
    assert res["counts"]["sg"] == 34
    # 一般公式：SG = 2wN - w(w+1)
    for n in (6, 10, 15):
        for w in (1, 2, 3):
            r = analyze_window([f"w{i}" for i in range(n)], window=w, center=n // 2)
            assert r["counts"]["sg"] == 2 * w * n - w * (w + 1)
            assert r["context_count"] == min(w, n // 2) + min(w, n - 1 - n // 2)

    boundary = analyze_window(tokens, window=4, center=0)
    assert boundary["context_count"] == 4  # 句首没有左侧邻居，只能截断


def test_huffman_properties():
    freq = {"行者": 4046, "八戒": 1661, "师父": 1598, "三藏": 1307, "大圣": 882, "红孩儿": 14}
    huff = build_huffman(freq)
    kraft = sum(2 ** (-c["depth"]) for c in huff["codes"].values())
    assert abs(kraft - 1.0) < 1e-9
    assert huff["codes"]["行者"]["depth"] <= huff["codes"]["红孩儿"]["depth"]
    assert huff["codes"]["红孩儿"]["depth"] == max(c["depth"] for c in huff["codes"].values())
    assert huff["max_depth"] == huff["codes"]["红孩儿"]["depth"]
    # 每个词都在父路径里
    for word, path in huff["paths"].items():
        assert len(path) == huff["codes"][word]["depth"] + 1


def test_lsa_custom_docs_and_k_tradeoff():
    docs = [
        "钱塘江大潮每年吸引很多游客观看。",
        "潮水从远处奔来，声音像雷鸣一样响亮。",
        "游客站在岸边看潮水，纷纷拍照留念。",
        "春天的西湖桃红柳绿，游客划船游湖。",
        "湖边的柳树发芽了，桃花开得正好。",
        "春天的西湖吸引了许多游客拍照。",
    ]
    model = build_custom_lsa_from_lines(docs)
    assert model.n_docs == 6 and model.n_terms >= 10
    p1, p4 = model.payload(1), model.payload(4)
    assert p4["explained_total"] > p1["explained_total"]
    assert p4["reconstruction_error"] < p1["reconstruction_error"]
    assert p4["k"] == 4 and p4["k_max"] == model.rank
    q = model.query_term("游客", k=4)
    assert len(q["results"]) >= 3 and all("word" in r for r in q["results"])
    text_q = model.query_text("潮水和游客", k=4)
    assert "潮水" in text_q["matched_tokens"] and len(text_q["results"]) >= 1
    with pytest.raises(ValueError):
        model.query_term("一个根本不存在的词")


def test_static_embeddings_and_predictions():
    cbow, sg = registry.get("cbow"), registry.get("sg")
    assert cbow.loaded and sg.loaded
    assert cbow.vocab_size == sg.vocab_size == 4183
    nb = cbow.neighbors("行者", top_k=5)
    assert len(nb) == 5
    assert all(nb[i]["score"] >= nb[i + 1]["score"] for i in range(4))
    with pytest.raises(KeyError):
        cbow.neighbors("一个不在词表里的词")

    p = cbow.predict_cbow(["沙僧", "讲", "哄", "八戒"], top_k=5)
    assert len(p["predictions"]) == 5
    top5_mass = sum(x["prob"] for x in p["predictions"])
    assert 0 < top5_mass <= 1.0  # 只展示完整 softmax 的 Top5，其余概率质量在其他词上
    assert p["unknown_context"] == []
    p_unknown = cbow.predict_cbow(["沙僧", "一个不存在的词"], top_k=3)
    assert p_unknown["used_context"] == ["沙僧"]
    assert p_unknown["unknown_context"] == ["一个不存在的词"]
    with pytest.raises(ValueError):
        cbow.predict_cbow(["一个不存在的词"])
    with pytest.raises(ValueError):
        sg.predict_sg("一个不存在的词")
    assert len(sg.predict_sg("行者", top_k=5)["predictions"]) == 5


def test_full_softmax_predictions_are_calibrated():
    cbow, sg = registry.get("cbow"), registry.get("sg")
    for model in (cbow, sg):
        assert model.meta.get("objective", "").startswith("完整 Softmax")
        assert "negatives" not in model.meta

    # 之前用负采样权重直接做全词表 softmax，会出现“讲→讲 63%”的未校准结果；完整 Softmax 模型不应再出现
    sg_jiang = sg.predict_sg("讲", top_k=5)
    words = [p["word"] for p in sg_jiang["predictions"]]
    assert "讲" not in words, "Skip-Gram 候选应排除中心词本身"
    assert 0 < sum(p["prob"] for p in sg_jiang["predictions"]) <= 1.0
    assert sg_jiang["predictions"][0]["prob"] < 0.5, "Top1 概率不应异常集中"

    # 预置例句 3 中，以“沙僧”为中心、左右窗口 2 的 CBOW 上下文
    res = cbow.predict_cbow(["闻言", "吩咐", "八戒", "保护"], top_k=5)
    assert res["predictions"][0]["word"] == "沙僧"
    assert res["predictions"][0]["prob"] > 0.2
    assert 0 < sum(p["prob"] for p in res["predictions"]) <= 1.0


def test_accel_cost_huffman_and_negative_demo():
    c = compute_cost(4183, 5)
    assert c["ops"] == {"naive": 4183, "huffman": 13, "negative": 6}
    assert abs(c["speedup"]["huffman"] - 321.77) < 0.01
    h = huffman_for_builtin("红孩儿")
    assert h["selected"] == "红孩儿"
    assert h["selected_depth"] == 9
    assert h["full_huffman"]["selected_word"]["depth"] == 14
    assert h["full_huffman"]["V"] == 4183
    assert h["avg_depth"] < h["full_huffman"]["avg_depth"]
    n = run_negative_demo("sg", "行者", None, "师父", 5, seed=7)
    assert len(n["negatives"]) == 5
    assert n["positive"]["is_positive"] is True
    total = n["positive"]["loss"] + sum(x["loss"] for x in n["negatives"])
    assert abs(total - n["total_loss"]) < 1e-3
    with pytest.raises(KeyError):
        run_negative_demo("sg", "行者", None, "一个不存在的词", 3, seed=1)


def test_bert_presets_artifact_has_live_layer_curves():
    path = ARTIFACTS_DIR / "bert_presets.json"
    assert path.exists(), "请先运行 scripts/prepare_artifacts.py"
    presets = read_json(path)
    assert len(presets["cases"]) == 3
    for case in presets["cases"]:
        assert case["baseline_with"] in ("sentA", "sentB")
        assert len(case["live_amb"]["layer_cosine"]) == 12
        assert case["cos_amb"] == case["live_amb"]["cosine"]
        assert abs(case["cos_same"] - case["live_same"]["cosine"]) < 1e-3
        assert case["cos_same"] > case["cos_amb"]


def test_corpus_stats_match_source_material():
    stats = read_json(ARTIFACTS_DIR / "corpus_stats.json")
    assert stats["sentences"] == 31705
    assert stats["tokens"] == 267350
    assert stats["unique"] == 48446
    assert stats["vocab_ge_10"] == 4183
    assert math.isclose(stats["clean_mb"], 2.03, abs_tol=0.02)
