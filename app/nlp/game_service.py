# -*- coding: utf-8 -*-
"""词海寻踪：语义猜词会话、古籍完形题库与 CBOW 对照。"""
from __future__ import annotations

import random
import threading
import uuid
from typing import Any

import numpy as np

from .common import softmax
from .embeddings import registry

# 目标词全部来自预置 Skip-Gram 词表（4,183 个词）。
TARGETS: dict[str, list[str]] = {
    "人物": [
        "行者",
        "八戒",
        "师父",
        "唐僧",
        "孙悟空",
        "大圣",
        "沙僧",
        "菩萨",
        "妖怪",
        "妖精",
        "玉帝",
        "如来",
        "观音",
        "观音菩萨",
        "龙王",
        "国王",
        "公主",
        "和尚",
        "土地",
        "牛魔王",
        "红孩儿",
        "太上老君",
        "玉兔",
        "猪八戒",
        "孙行者",
        "齐天大圣",
    ],
    "地点": ["花果山", "火焰山", "灵山", "南海", "天宫", "水晶宫"],
    "法宝与仙物": ["金箍棒", "芭蕉扇", "人参果", "蟠桃"],
}

CATEGORY_HINTS = {
    "人物": "取经团队、神佛或妖魔中的角色",
    "地点": "取经路上的山、洞、国或天界场所",
    "法宝与仙物": "法宝、器物或仙果",
}

ALL_TARGETS = [word for words in TARGETS.values() for word in words]

# （排名上限, 温度文案, 前端色调节奏）
TEMPERATURE_BANDS = [
    (1, "命中", "hit"),
    (10, "滚烫", "hot"),
    (30, "很热", "warm"),
    (100, "温暖", "mild"),
    (500, "微凉", "cool"),
    (1500, "寒冷", "cold"),
    (10**9, "冰冷", "freezing"),
]


def _temperature(rank: int) -> tuple[str, str]:
    for limit, label, tone in TEMPERATURE_BANDS:
        if rank <= limit:
            return label, tone
    return "冰冷", "freezing"


# 古文完形题库：全部取自分词语料，且所有词与选项都在 CBOW 词表中。
# 题目在 GET 时不会返回答案、CBOW 预测或正确选项标记。
CLOZE_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1",
        "tokens": ["行者", "喝退", "山神", "土地", "吩咐", "揭谛", "功", "曹", "请", "师父", "上马"],
        "blank_index": 3,
        "answer": "土地",
        "options": ["土地", "菩萨", "行者", "龙王"],
        "source": "《西游记》选段 · 山神土地",
    },
    {
        "id": "q2",
        "tokens": ["菩萨", "闻言", "合掌", "皈依", "向", "佛前", "问", "曰", "如来", "三藏", "真经"],
        "blank_index": 8,
        "answer": "如来",
        "options": ["如来", "玉帝", "观音", "大唐"],
        "source": "《西游记》选段 · 佛前问经",
    },
    {
        "id": "q3",
        "tokens": ["猪八戒", "认得", "木叉", "行者", "引", "师父", "上前", "迎接"],
        "blank_index": 3,
        "answer": "行者",
        "options": ["行者", "沙僧", "菩萨", "妖怪"],
        "source": "《西游记》选段 · 木叉迎接",
    },
    {
        "id": "q4",
        "tokens": ["原来", "八戒", "沙僧", "怪", "半空", "里", "厮杀", "哩"],
        "blank_index": 1,
        "answer": "八戒",
        "options": ["八戒", "行者", "师父", "菩萨"],
        "source": "《西游记》选段 · 半空厮杀",
    },
    {
        "id": "q5",
        "tokens": ["当日", "悟空", "喜", "喜欢", "欢", "三星", "仙洞", "之前", "盼望", "天色", "急", "不能", "晚"],
        "blank_index": 1,
        "answer": "悟空",
        "options": ["悟空", "师徒", "天晚", "对众"],
        "source": "《西游记》选段 · 悟空学道",
    },
    {
        "id": "q6",
        "tokens": ["三藏", "果", "策马", "而行", "径奔", "人家", "庄院", "前", "下马"],
        "blank_index": 0,
        "answer": "三藏",
        "options": ["三藏", "长老", "行者", "八戒"],
        "source": "《西游记》选段 · 策马前行",
    },
    {
        "id": "q7",
        "tokens": ["原来", "行者", "力量", "大", "不容", "一把", "拉", "天井", "里", "站"],
        "blank_index": 1,
        "answer": "行者",
        "options": ["行者", "八戒", "沙僧", "师父"],
        "source": "《西游记》选段 · 行者神力",
    },
    {
        "id": "q8",
        "tokens": ["沙僧", "埋怨", "呆子", "化斋", "必有", "妖精", "拿", "师父"],
        "blank_index": 0,
        "answer": "沙僧",
        "options": ["沙僧", "八戒", "行者", "菩萨"],
        "source": "《西游记》选段 · 化斋遇险",
    },
]

_QUESTION_BY_ID = {q["id"]: q for q in CLOZE_QUESTIONS}


def _blank_context(tokens: list[str], blank_index: int, window: int = 2) -> list[str]:
    lo = max(0, blank_index - window)
    hi = min(len(tokens), blank_index + window + 1)
    return [tokens[i] for i in range(lo, hi) if i != blank_index]


class GameService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rng = random.Random()
        self._sessions: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 语义猜词
    # ------------------------------------------------------------------
    def _cleanup(self) -> None:
        # 内存会话只用于一局游戏，超过上限时丢弃最早的会话。
        while len(self._sessions) > 800:
            oldest = next(iter(self._sessions))
            self._sessions.pop(oldest, None)

    def new_round(self) -> dict[str, Any]:
        model = registry.get("sg")
        if not model.loaded:
            raise RuntimeError(model.error or "Skip-Gram 模型尚未加载")
        category = self._rng.choice(list(TARGETS.keys()))
        target = self._rng.choice(TARGETS[category])
        sid = uuid.uuid4().hex
        with self._lock:
            self._sessions[sid] = {
                "target": target,
                "category": category,
                "guesses": [],
                "guessed": {},
                "solved": False,
            }
            self._cleanup()
        return {
            "session_id": sid,
            "category": category,
            "category_hint": CATEGORY_HINTS[category],
            "word_length": len(target),
            "vocab_size": model.vocab_size,
            "guess_count": 0,
            "solved": False,
        }

    def guess(self, session_id: str, word: str) -> dict[str, Any]:
        cleaned = (word or "").strip()
        if not cleaned:
            raise ValueError("请输入一个要猜的词")
        if len(cleaned) > 20:
            raise ValueError("一次只猜一个词，最多 20 个字符")
        model = registry.get("sg")
        if not model.loaded:
            raise RuntimeError(model.error or "Skip-Gram 模型尚未加载")

        with self._lock:
            game = self._sessions.get(session_id)
            if game is None:
                raise KeyError(session_id)
            target = game["target"]
            target_idx = model.index[target]
            scores_to_target = model.normed @ model.normed[target_idx]

            if not model.has(cleaned):
                return {
                    "session_id": session_id,
                    "word": cleaned,
                    "in_vocab": False,
                    "rank": None,
                    "rank_total": model.vocab_size,
                    "similarity": None,
                    "temperature": "不在词表",
                    "tone": "unknown",
                    "correct": False,
                    "solved": game["solved"],
                    "guess_count": len(game["guesses"]),
                    "answer": target if game["solved"] else None,
                    "neighbors": model.neighbors(target, 5) if game["solved"] else [],
                    "duplicate": False,
                    "message": f"「{cleaned}」不在《西游记》词表（{model.vocab_size:,} 个词）里，换一个常见词试试。",
                }

            if cleaned in game["guessed"]:
                record = dict(game["guessed"][cleaned])
                return self._guess_payload(session_id, game, record, model, duplicate=True, message="这个词已经猜过了，排名不会变化。")

            if game["solved"]:
                raise ValueError("本局已经猜中，请点“换一局”继续")

            idx = model.index[cleaned]
            similarity = float(scores_to_target[idx])
            rank = int(np.sum(scores_to_target > similarity) + 1)
            temperature, tone = _temperature(rank)
            correct = cleaned == target
            record = {
                "word": cleaned,
                "rank": rank,
                "rank_total": model.vocab_size,
                "similarity": round(similarity, 4),
                "temperature": temperature,
                "tone": tone,
                "correct": correct,
            }
            game["guesses"].append(record)
            game["guessed"][cleaned] = record
            if correct:
                game["solved"] = True
            message = "猜中了！" if correct else f"第 {rank} 名 · {temperature}"
            return self._guess_payload(session_id, game, record, model, duplicate=False, message=message)

    def _guess_payload(
        self,
        session_id: str,
        game: dict[str, Any],
        record: dict[str, Any],
        model: Any,
        *,
        duplicate: bool,
        message: str,
    ) -> dict[str, Any]:
        solved = bool(game["solved"])
        target = game["target"]
        return {
            "session_id": session_id,
            "in_vocab": True,
            **record,
            "solved": solved,
            "guess_count": len(game["guesses"]),
            "answer": target if (solved and record.get("correct")) else None,
            "neighbors": model.neighbors(target, 5) if (solved and record.get("correct")) else [],
            "duplicate": duplicate,
            "message": message,
        }

    # ------------------------------------------------------------------
    # 古文完形
    # ------------------------------------------------------------------
    def get_cloze(self, exclude: list[str] | None = None) -> dict[str, Any]:
        excluded = set(exclude or [])
        pool = [q for q in CLOZE_QUESTIONS if q["id"] not in excluded] or list(CLOZE_QUESTIONS)
        q = self._rng.choice(pool)
        tokens: list[str | None] = list(q["tokens"])
        tokens[q["blank_index"]] = None
        options = list(q["options"])
        self._rng.shuffle(options)
        return {
            "id": q["id"],
            "tokens": tokens,
            "blank_index": q["blank_index"],
            "options": options,
            "source": q["source"],
            "total_questions": len(CLOZE_QUESTIONS),
        }

    def answer_cloze(self, question_id: str, choice: str) -> dict[str, Any]:
        q = _QUESTION_BY_ID.get(question_id)
        if q is None:
            raise KeyError(question_id)
        picked = (choice or "").strip()
        if picked not in q["options"]:
            raise ValueError("所选答案不在本题选项中")
        model = registry.get("cbow")
        if not model.loaded:
            raise RuntimeError(model.error or "CBOW 模型尚未加载")

        tokens: list[str] = q["tokens"]
        blank_index: int = q["blank_index"]
        answer: str = q["answer"]
        context = _blank_context(tokens, blank_index, window=2)
        pred = model.predict_cbow(context, 5)
        predictions = pred["predictions"]

        used = [t for t in context if model.has(t)]
        if used:
            emb = model.w_in[[model.index[t] for t in used]].mean(axis=0)
            scores = model.w_out @ emb.astype(np.float64)
            probs = softmax(scores)
            order = np.argsort(-probs)
            answer_idx = model.index[answer]
            answer_rank = int(np.where(order == answer_idx)[0][0]) + 1
            answer_prob = float(probs[answer_idx])
        else:
            answer_rank = model.vocab_size
            answer_prob = 0.0
        top1 = predictions[0]["word"] if predictions else ""
        hit = top1 == answer
        in_top5 = any(p["word"] == answer for p in predictions)
        correct = picked == answer

        return {
            "question_id": question_id,
            "choice": picked,
            "correct": correct,
            "answer": answer,
            "tokens": tokens,
            "blank_index": blank_index,
            "cbow": {
                "context": context,
                "predictions": predictions,
                "top1": top1,
                "hit": hit,
                "answer_in_top5": in_top5,
                "answer_rank": answer_rank,
                "answer_prob": round(answer_prob, 6),
                "window": 2,
                "note": (
                    f"CBOW 用空格左右各 2 个词（实际使用 {len(pred['used_context'])} 个上下文词）"
                    "做完整 Softmax 预测；未登录词会被跳过。"
                ),
            },
        }


game_service = GameService()
