# -*- coding: utf-8 -*-
"""接口冒烟测试（跳过 BERT 预加载；需要时由本地 bert-base-chinese 完成推理）。"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["NLP_PRELOAD_BERT"] = "0"

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.nlp.game_service import ALL_TARGETS, CLOZE_QUESTIONS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_meta_and_health(client):
    assert client.get("/api/health").json()["ok"] is True
    meta = client.get("/api/meta").json()
    assert meta["corpus"]["tokens"] == 267350
    assert meta["models"]["cbow"]["loaded"] and meta["models"]["sg"]["loaded"]
    assert len(meta["samples"]) == 3
    assert meta["lsa"]["n_terms"] == 100 and meta["lsa"]["n_docs"] == 80


def test_preprocess_and_window_api(client):
    r = client.post("/api/preprocess", json={"text": "行者抡起金箍棒，八戒在旁大声喝彩。"})
    assert r.status_code == 200
    data = r.json()
    assert "金箍棒" in data["tokens"] and data["stats"]["removed_tokens"] == 3
    tokens = client.get("/api/meta").json()["samples"][0]["tokens"]
    w = client.post("/api/window", json={"tokens": tokens, "window": 2, "center": 5}).json()
    assert w["counts"] == {"cbow": 10, "sg": 34, "ratio": 3.4, "tokens": 10}
    assert client.post("/api/window", json={"tokens": [], "window": 2}).status_code == 422


def test_lsa_api(client):
    ov = client.post("/api/lsa/overview", json={"k": 12}).json()
    assert ov["k"] == 12 and ov["explained_total"] > 0.9
    q = client.post("/api/lsa/query", json={"k": 12, "query_type": "term", "query": "行者"}).json()
    assert q["results"][0]["word"] == "唐僧"
    bad_docs = client.post("/api/lsa/overview", json={"k": 4, "docs": ["", "  "]}).status_code
    assert bad_docs == 422  # 自定义文档为空时不能悄悄退回内置模型
    good_docs = [
        "钱塘江大潮吸引游客。", "潮水像雷鸣一样响亮。", "游客在岸边看潮水拍照。",
        "春天西湖桃红柳绿。", "湖边柳树发芽桃花开。", "游客春天划船游西湖。",
    ]
    custom = client.post("/api/lsa/overview", json={"k": 4, "docs": good_docs}).json()
    assert custom["source"] == "custom" and custom["n_docs"] == 6


def test_embedding_api(client):
    nb = client.post("/api/embedding/neighbors", json={"model": "sg", "word": "行者", "top_k": 5}).json()
    assert len(nb["neighbors"]) == 5
    assert client.post("/api/embedding/neighbors", json={"model": "sg", "word": "量子纠缠", "top_k": 5}).status_code == 404
    pred = client.post("/api/embedding/predict", json={"model": "cbow", "context": ["沙僧", "讲", "哄", "八戒"]}).json()
    assert len(pred["predictions"]) == 5
    sg = client.post("/api/embedding/predict", json={"model": "sg", "center": "行者"}).json()
    assert len(sg["predictions"]) == 5
    err = client.post("/api/embedding/predict", json={"model": "sg", "center": "睡不著"})
    assert err.status_code == 422 and "词表" in err.json()["detail"]


def test_accel_huffman_negative_api(client):
    cost = client.post("/api/accel/cost", json={"V": 20000, "K": 5}).json()
    assert cost["ops"]["naive"] == 20000 and cost["ops"]["negative"] == 6
    huff = client.post("/api/accel/huffman", json={"source": "builtin", "word": "红孩儿"}).json()
    assert huff["selected_depth"] == 9 and huff["full_huffman"]["selected_word"]["depth"] == 14
    custom = client.post(
        "/api/accel/huffman",
        json={"source": "custom", "corpus": "行者笑，八戒叫，师父点头，行者大笑，八戒拍手，师父赶路。"},
    )
    assert custom.status_code == 200 and custom.json()["full_huffman"] is None
    assert client.post("/api/accel/huffman", json={"source": "custom", "corpus": "太短"}).status_code == 422
    neg = client.post("/api/accel/negative", json={"model": "sg", "center": "行者", "positive": "师父", "k": 4, "seed": 7}).json()
    assert len(neg["negatives"]) == 4
    assert client.post("/api/accel/negative", json={"model": "sg", "center": "行者", "positive": "量子", "k": 4}).status_code == 404


def test_explore_and_spa(client):
    for model, method in (("cbow", "pca"), ("cbow", "tsne"), ("sg", "pca"), ("lsa", "pca")):
        sp = client.get(f"/api/explore/space?model={model}&method={method}").json()
        assert len(sp["words"]) == len(sp["x"]) == len(sp["y"]) >= 100
    cmp = client.post("/api/explore/compare", json={"word_a": "三藏", "word_b": "沙僧", "lsa_k": 12}).json()
    for m in ("cbow", "sg", "lsa"):
        assert cmp["models"][m]["available"] is True
        assert isinstance(cmp["models"][m]["similarity"], float)
        assert len(cmp["models"][m]["neighbors_a"]) == 5
    cmp_oov = client.post("/api/explore/compare", json={"word_a": "行者", "word_b": "量子纠缠", "lsa_k": 12}).json()
    assert cmp_oov["models"]["cbow"]["available"] is False
    presets = client.get("/api/train/presets").json()["presets"]
    assert len(presets) == 2 and presets[0]["tokens"] > 500
    index = client.get("/")
    assert index.status_code == 200 and "NLP 实验工作台" in index.text
    assert client.get("/api/does-not-exist").status_code == 404


def test_game_guess_api(client):
    r = client.post("/api/game/round").json()
    assert r["session_id"] and r["vocab_size"] == 4183 and r["word_length"] >= 2
    assert "answer" not in r and "target" not in r

    oov = client.post("/api/game/guess", json={"session_id": r["session_id"], "word": "量子纠缠"}).json()
    assert oov["in_vocab"] is False and oov["rank"] is None and "词表" in oov["message"]

    first = client.post("/api/game/guess", json={"session_id": r["session_id"], "word": "行者"}).json()
    assert first["in_vocab"] is True and first["guess_count"] == 1
    again = client.post("/api/game/guess", json={"session_id": r["session_id"], "word": "行者"}).json()
    assert again["duplicate"] is True and again["guess_count"] == 1

    r2 = client.post("/api/game/round").json()
    for word in ALL_TARGETS:
        g = client.post("/api/game/guess", json={"session_id": r2["session_id"], "word": word}).json()
        if g["correct"]:
            assert g["answer"] == word and g["solved"] is True and g["rank"] == 1
            assert len(g["neighbors"]) == 5 and g["neighbors"][0]["word"] != word
            break
    else:
        raise AssertionError("没有猜中任何预设目标词")

    assert client.post("/api/game/guess", json={"session_id": "missing-session", "word": "行者"}).status_code == 404


def test_cloze_api(client):
    all_ids = [q["id"] for q in CLOZE_QUESTIONS]
    exclude_q1 = ",".join(i for i in all_ids if i != "q1")
    q = client.get("/api/game/cloze", params={"exclude": exclude_q1}).json()
    assert q["id"] == "q1" and q["tokens"][q["blank_index"]] is None
    assert set(q["options"]) == {"土地", "菩萨", "行者", "龙王"}
    assert not ({"answer", "cbow", "correct"} & set(q))

    a = client.post("/api/game/cloze/answer", json={"question_id": "q1", "choice": "土地"}).json()
    assert a["correct"] is True and a["answer"] == "土地"
    assert a["cbow"]["hit"] is True and a["cbow"]["answer_in_top5"] is True
    assert a["cbow"]["answer_rank"] == 1 and a["cbow"]["answer_prob"] > 0.99
    assert len(a["cbow"]["predictions"]) == 5

    # 玩家选错但 CBOW 答对的题
    exclude_q2 = ",".join(i for i in all_ids if i != "q2")
    assert client.get("/api/game/cloze", params={"exclude": exclude_q2}).json()["id"] == "q2"
    wrong = client.post("/api/game/cloze/answer", json={"question_id": "q2", "choice": "玉帝"}).json()
    assert wrong["correct"] is False and wrong["answer"] == "如来" and wrong["cbow"]["hit"] is True

    # 玩家答对但 CBOW 没进 Top5 的题
    exclude_q7 = ",".join(i for i in all_ids if i != "q7")
    assert client.get("/api/game/cloze", params={"exclude": exclude_q7}).json()["id"] == "q7"
    beat = client.post("/api/game/cloze/answer", json={"question_id": "q7", "choice": "行者"}).json()
    assert beat["correct"] is True and beat["answer"] == "行者"
    assert beat["cbow"]["hit"] is False and beat["cbow"]["answer_in_top5"] is False
    assert beat["cbow"]["answer_rank"] > 5

    assert client.post("/api/game/cloze/answer", json={"question_id": "q1", "choice": "不存在"}).status_code == 422
    assert client.post("/api/game/cloze/answer", json={"question_id": "q99", "choice": "土地"}).status_code == 404


def test_mirror_check_api(client):
    rewrite = client.post(
        "/api/check/compare",
        json={
            "text_a": "行者抡起金箍棒，把妖怪打跑了。",
            "text_b": "孙悟空举起如意金箍棒，将妖精赶走了。",
        },
    )
    assert rewrite.status_code == 200
    data = rewrite.json()
    assert data["tfidf"]["score"] < 0.45
    assert data["word2vec"]["score"] is not None and data["word2vec"]["score"] > 0.5
    assert data["bert"]["score"] is not None and data["bert"]["score"] > 0.8
    assert data["word2vec"]["low_coverage"] is False
    assert "金箍棒" in data["keywords"]["known"]
    assert "不是查重率" in data["disclaimer"]

    apple = client.post(
        "/api/check/compare",
        json={
            "text_a": "我今天在超市买了一个很甜的苹果。",
            "text_b": "这个苹果是红富士，吃起来特别脆。",
        },
    ).json()
    assert apple["word2vec"]["low_coverage"] is True
    assert "苹果" in apple["keywords"]["unknown"] and "超市" in apple["keywords"]["unknown"]
    assert apple["bert"]["score"] is not None

    bad = client.post("/api/check/compare", json={"text_a": "   ", "text_b": "有内容"})
    assert bad.status_code == 422
    too_long = client.post("/api/check/compare", json={"text_a": "字" * 1201, "text_b": "内容"})
    assert too_long.status_code == 422
