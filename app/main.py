# -*- coding: utf-8 -*-
"""FastAPI 后端入口：文本表示互动实验室。"""
from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .nlp.accel_service import accel_overview, compute_cost, huffman_for_custom, huffman_for_builtin, run_negative_demo
from .nlp.bert_service import bert_service
from .nlp.check_service import MAX_TEXT_CHARS, check_service
from .nlp.common import ARTIFACTS_DIR, ROOT, read_json
from .nlp.corpus import corpus_store
from .nlp.embeddings import registry
from .nlp.game_service import game_service
from .nlp.lsa import LSAModel, build_custom_lsa_from_lines, load_builtin_lsa
from .nlp.train_service import MAX_CORPUS_CHARS, training_manager
from .nlp.window import analyze_window
from .nlp.common import tokenize_detail

WEB_DIST = ROOT / "web" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.environ.get("NLP_PRELOAD_BERT", "1") != "0":
        bert_service.preload_async()
    yield


app = FastAPI(title="词间 · 文本表示互动实验室", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

lsa_model: LSAModel | None = load_builtin_lsa()


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------
class PreprocessReq(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    keep_stopwords: bool = False
    keep_punct: bool = False


class WindowReq(BaseModel):
    tokens: list[str] = Field(min_length=1, max_length=80)
    window: int = Field(default=2, ge=1, le=6)
    center: int | None = None


class LsaReq(BaseModel):
    k: int = 12
    docs: list[str] | None = None


class LsaQueryReq(BaseModel):
    k: int = 12
    query_type: Literal["term", "text"] = "term"
    query: str = Field(min_length=1, max_length=500)
    docs: list[str] | None = None


class NeighborReq(BaseModel):
    model: Literal["cbow", "sg"]
    word: str = Field(min_length=1, max_length=20)
    top_k: int = Field(default=8, ge=1, le=20)


class PredictReq(BaseModel):
    model: Literal["cbow", "sg"]
    context: list[str] | None = None
    center: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class TrainReq(BaseModel):
    algorithm: Literal["cbow", "sg"]
    corpus: str = Field(min_length=1, max_length=MAX_CORPUS_CHARS)
    dim: int = Field(default=32, ge=8, le=64)
    window: int = Field(default=2, ge=1, le=4)
    negatives: int = Field(default=5, ge=1, le=8)
    epochs: int = Field(default=30, ge=5, le=80)
    lr: float = Field(default=0.01, gt=0, le=0.1)


class CostReq(BaseModel):
    V: int = Field(default=4183, ge=100, le=100000)
    K: int = Field(default=5, ge=1, le=20)


class HuffmanReq(BaseModel):
    source: Literal["builtin", "custom"] = "builtin"
    word: str | None = None
    corpus: str | None = Field(default=None, max_length=3000)


class NegativeReq(BaseModel):
    model: Literal["sg", "cbow"] = "sg"
    center: str | None = None
    context: list[str] | None = None
    positive: str = Field(min_length=1, max_length=20)
    k: int = Field(default=5, ge=1, le=10)
    seed: int | None = None


class BertAnalyzeReq(BaseModel):
    sentence_a: str = Field(min_length=1, max_length=440)
    sentence_b: str = Field(min_length=1, max_length=440)
    target: str = Field(min_length=1, max_length=48)


class ExploreCompareReq(BaseModel):
    word_a: str = Field(min_length=1, max_length=20)
    word_b: str = Field(min_length=1, max_length=20)
    lsa_k: int = 12


class GameGuessReq(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    word: str = Field(min_length=1, max_length=20)


class ClozeAnswerReq(BaseModel):
    question_id: str = Field(min_length=1, max_length=32)
    choice: str = Field(min_length=1, max_length=20)


class TextCheckReq(BaseModel):
    text_a: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    text_b: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


# ---------------------------------------------------------------------------
# 基础接口
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "time": time.time()}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    stats = corpus_store.stats
    return {
        "project": {"name": "词间", "subtitle": "文本表示互动实验室"},
        "corpus": {k: v for k, v in stats.items() if k != "samples"},
        "samples": corpus_store.samples,
        "models": registry.status(),
        "lsa": {
            "ready": lsa_model is not None,
            "n_terms": lsa_model.n_terms if lsa_model else 0,
            "n_docs": lsa_model.n_docs if lsa_model else 0,
            "default_k": lsa_model.default_k if lsa_model else 12,
            "terms_sample": lsa_model.terms[:10] if lsa_model else [],
            "note": lsa_model.note if lsa_model else "",
        },
        "bert": bert_service.status(),
        "accel": accel_overview(),
    }


@app.post("/api/preprocess")
def preprocess(req: PreprocessReq) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="请输入要处理的中文文本")
    return tokenize_detail(req.text, keep_stopwords=req.keep_stopwords, keep_punct=req.keep_punct)


@app.post("/api/window")
def window_analysis(req: WindowReq) -> dict[str, Any]:
    try:
        return analyze_window(req.tokens, req.window, req.center)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# LSA
# ---------------------------------------------------------------------------
def _lsa_for(docs: list[str] | None) -> LSAModel:
    # docs 为 None 表示用内置《西游记》模型；传入列表（哪怕为空）都表示自定义文档，不能悄悄退回内置模型
    if docs is not None:
        try:
            return build_custom_lsa_from_lines(docs)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if lsa_model is None:
        raise HTTPException(status_code=503, detail="LSA 模型产物尚未生成，请先运行 scripts/prepare_artifacts.py")
    return lsa_model


@app.post("/api/lsa/overview")
def lsa_overview(req: LsaReq) -> dict[str, Any]:
    model = _lsa_for(req.docs)
    return model.payload(req.k)


@app.post("/api/lsa/query")
def lsa_query(req: LsaQueryReq) -> dict[str, Any]:
    model = _lsa_for(req.docs)
    try:
        if req.query_type == "term":
            return model.query_term(req.query.strip(), req.k)
        return model.query_text(req.query, req.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# 静态词向量
# ---------------------------------------------------------------------------
@app.post("/api/embedding/neighbors")
def embedding_neighbors(req: NeighborReq) -> dict[str, Any]:
    model = registry.get(req.model)
    if not model.loaded:
        raise HTTPException(status_code=503, detail=model.error or "模型尚未加载")
    word = req.word.strip()
    if not model.has(word):
        raise HTTPException(status_code=404, detail=f"「{word}」不在 {model.name.upper()} 词表中（未登录词）")
    return {"model": req.model, "word": word, "neighbors": model.neighbors(word, req.top_k)}


@app.post("/api/embedding/predict")
def embedding_predict(req: PredictReq) -> dict[str, Any]:
    model = registry.get(req.model)
    if not model.loaded:
        raise HTTPException(status_code=503, detail=model.error or "模型尚未加载")
    try:
        if req.model == "cbow":
            if not req.context:
                raise ValueError("CBOW 需要提供上下文词")
            return model.predict_cbow(req.context, req.top_k)
        if not req.center or not req.center.strip():
            raise ValueError("Skip-Gram 需要提供中心词")
        return model.predict_sg(req.center.strip(), req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# 训练加速
# ---------------------------------------------------------------------------
@app.post("/api/accel/cost")
def accel_cost(req: CostReq) -> dict[str, Any]:
    return compute_cost(req.V, req.K)


@app.post("/api/accel/huffman")
def accel_huffman(req: HuffmanReq) -> dict[str, Any]:
    try:
        if req.source == "custom":
            return huffman_for_custom(req.corpus or "", req.word)
        return huffman_for_builtin(req.word)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/accel/negative")
def accel_negative(req: NegativeReq) -> dict[str, Any]:
    try:
        return run_negative_demo(
            model_name=req.model,
            center=req.center,
            context=req.context,
            positive=req.positive.strip(),
            k=req.k,
            seed=req.seed,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"「{exc.args[0]}」不在词表中（未登录词），换一个词试试") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# 实时训练
# ---------------------------------------------------------------------------
def _build_train_presets() -> list[dict[str, Any]]:
    """小语料训练预置：只取高频词占绝大多数的句子，减少未登录词，让 30 轮内就能看出变化。"""
    top_words = {w for w, _ in corpus_store.counts.most_common(700)}

    def pick(predicate, count: int = 100) -> tuple[str, int]:
        pool = [
            line
            for line in corpus_store.seg_lines
            if 7 <= len(line) <= 13
            and predicate(line)
            and sum(1 for w in line if w in top_words) >= len(line) - 1
        ]
        if not pool:
            return "", 0
        positions = np.linspace(0, len(pool) - 1, min(count, len(pool))).astype(int)
        chosen = [pool[int(i)] for i in positions]
        corpus = "\n".join(" ".join(line) for line in chosen)
        return corpus, int(sum(len(line) for line in chosen))

    main_chars = {"行者", "八戒", "师父", "大圣", "唐僧", "沙僧", "悟空", "三藏"}
    corpus_a, tokens_a = pick(lambda line: True)
    corpus_b, tokens_b = pick(lambda line: any(w in line for w in main_chars))
    n_a = corpus_a.count("\n") + 1 if corpus_a else 0
    n_b = corpus_b.count("\n") + 1 if corpus_b else 0
    return [
        {
            "id": "xiyouji",
            "name": "西游记选段",
            "description": f"从分词语料中均匀抽取 {n_a} 句高频词为主的句子，约 {tokens_a} 个词元，人物、动作和场景词较均衡。",
            "corpus": corpus_a,
            "tokens": tokens_a,
            "sentences": n_a,
        },
        {
            "id": "characters",
            "name": "师徒四人",
            "description": f"抽取包含行者、八戒、师父等人物词的 {n_b} 句，约 {tokens_b} 个词元，人物词反复出现，适合观察近邻变化。",
            "corpus": corpus_b,
            "tokens": tokens_b,
            "sentences": n_b,
        },
    ]


@app.get("/api/train/presets")
def train_presets() -> dict[str, Any]:
    return {"presets": _build_train_presets()}


@app.post("/api/train")
def start_training(req: TrainReq) -> dict[str, Any]:
    if not req.corpus.strip():
        raise HTTPException(status_code=422, detail="请提供用于训练的语料")
    job = training_manager.start(req.model_dump())
    return {"job_id": job.id}


@app.post("/api/train/{job_id}/cancel")
def cancel_training(job_id: str) -> dict[str, Any]:
    job = training_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在或已过期")
    job.cancel_event.set()
    return {"ok": True, "job_id": job_id}


@app.get("/api/train/{job_id}/events")
async def training_events(job_id: str) -> StreamingResponse:
    job = training_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在或已过期")

    async def gen():
        cursor = 0
        while True:
            events, done = job.snapshot_events(cursor)
            for event in events:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            cursor += len(events)
            if done and cursor >= len(job.events):
                break
            await asyncio.sleep(0.08)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# ---------------------------------------------------------------------------
# BERT
# ---------------------------------------------------------------------------
@app.get("/api/bert/status")
def bert_status() -> dict[str, Any]:
    return bert_service.status()


@app.get("/api/bert/presets")
def bert_presets() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "bert_presets.json"
    if path.exists():
        return read_json(path)
    base = read_json(ROOT / "data" / "bert_result.json")
    return base


@app.post("/api/bert/analyze")
async def bert_analyze(req: BertAnalyzeReq) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(bert_service.analyze, req.sentence_a, req.sentence_b, req.target.strip())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# 向量探索
# ---------------------------------------------------------------------------
@app.get("/api/explore/space")
def explore_space(model: Literal["cbow", "sg", "lsa"] = "cbow", method: Literal["pca", "tsne"] = "pca") -> dict[str, Any]:
    if model == "lsa":
        if lsa_model is None:
            raise HTTPException(status_code=503, detail="LSA 模型产物尚未生成")
        coords = lsa_model.payload(lsa_model.default_k)["coords"]
        freq = [int(lsa_model.raw[i].sum()) for i in range(lsa_model.n_terms)]
        return {
            "model": "lsa",
            "method": "latent",
            "words": [c["word"] for c in coords],
            "x": [c["x"] for c in coords],
            "y": [c["y"] for c in coords],
            "freq": freq,
            "note": "LSA 的二维平面就是前两个潜在语义维度（U·Σ）。",
        }
    projections = registry.projections
    data = (projections.get(model) or {}).get(method)
    if not data:
        raise HTTPException(status_code=503, detail="投影产物尚未生成，请先运行 scripts/prepare_artifacts.py")
    return {"model": model, "method": method, **data}


@app.post("/api/explore/compare")
def explore_compare(req: ExploreCompareReq) -> dict[str, Any]:
    a, b = req.word_a.strip(), req.word_b.strip()
    if not a or not b:
        raise HTTPException(status_code=422, detail="请输入两个词语")
    out: dict[str, Any] = {"word_a": a, "word_b": b, "models": {}}
    for name in ("cbow", "sg"):
        model = registry.get(name)
        if not model.loaded:
            out["models"][name] = {"available": False, "reason": model.error or "模型未加载", "similarity": None, "neighbors_a": [], "neighbors_b": []}
            continue
        missing = [w for w in (a, b) if not model.has(w)]
        entry: dict[str, Any] = {
            "available": not missing,
            "similarity": None,
            "neighbors_a": model.neighbors(a, 5) if model.has(a) else [],
            "neighbors_b": model.neighbors(b, 5) if model.has(b) else [],
            "missing": missing,
        }
        if not missing:
            entry["similarity"] = round(float(model.similarity(a, b) or 0.0), 4)
        else:
            entry["reason"] = f"「{'」「'.join(missing)}」不在词表中（未登录词）"
        out["models"][name] = entry

    if lsa_model is None:
        out["models"]["lsa"] = {"available": False, "reason": "LSA 模型未生成", "similarity": None, "neighbors_a": [], "neighbors_b": []}
    else:
        k = max(1, min(lsa_model.k_max, int(req.lsa_k or 12)))
        miss = [w for w in (a, b) if w not in lsa_model.terms]
        entry = {"available": not miss, "similarity": None, "neighbors_a": [], "neighbors_b": [], "k": k, "missing": miss}
        entry["neighbors_a"] = lsa_model.query_term(a, k=k, top_k=5)["results"] if a in lsa_model.terms else []
        entry["neighbors_b"] = lsa_model.query_term(b, k=k, top_k=5)["results"] if b in lsa_model.terms else []
        if not miss:
            mat = lsa_model.U[:, :k]
            norms = np.linalg.norm(mat, axis=1)
            norms = np.where(norms > 1e-12, norms, 1.0)
            normed = mat / norms[:, None]
            i, j = lsa_model.terms.index(a), lsa_model.terms.index(b)
            entry["similarity"] = round(float(normed[i] @ normed[j]), 4)
        else:
            entry["reason"] = f"「{'」「'.join(miss)}」不在 LSA 词表中"
        out["models"]["lsa"] = entry
    return out


# ---------------------------------------------------------------------------
# 词海寻踪
# ---------------------------------------------------------------------------
@app.post("/api/game/round")
def game_round() -> dict[str, Any]:
    try:
        return game_service.new_round()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/game/guess")
def game_guess(req: GameGuessReq) -> dict[str, Any]:
    try:
        return game_service.guess(req.session_id, req.word)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="这一局已经过期，请点“换一局”重新开始") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/game/cloze")
def game_cloze(exclude: str | None = Query(default=None, max_length=200)) -> dict[str, Any]:
    ids = [x.strip() for x in (exclude or "").split(",") if x.strip()]
    return game_service.get_cloze(ids)


@app.post("/api/game/cloze/answer")
def game_cloze_answer(req: ClozeAnswerReq) -> dict[str, Any]:
    try:
        return game_service.answer_cloze(req.question_id, req.choice)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="题目不存在，请换一题") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# 文镜查重
# ---------------------------------------------------------------------------
@app.post("/api/check/compare")
def check_compare(req: TextCheckReq) -> dict[str, Any]:
    try:
        return check_service.compare(req.text_a, req.text_b)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# 前端静态文件托管（构建后单进程运行）
# ---------------------------------------------------------------------------
@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="接口不存在")
    if WEB_DIST.exists():
        candidate = (WEB_DIST / full_path).resolve()
        try:
            candidate.relative_to(WEB_DIST.resolve())
        except ValueError:
            raise HTTPException(status_code=404, detail="Not found")
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        index = WEB_DIST / "index.html"
        if index.exists():
            return FileResponse(index)
    return {
        "message": "前端尚未构建。请在 web/ 目录执行 npm install && npm run build，或使用 npm run dev 开发。",
        "docs": "/docs",
    }
