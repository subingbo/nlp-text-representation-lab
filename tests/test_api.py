# -*- coding: utf-8 -*-
"""接口冒烟测试（跳过 BERT 预加载与实际推理；BERT 由前端端到端测试覆盖）。"""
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
