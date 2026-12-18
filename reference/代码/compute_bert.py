# -*- coding: utf-8 -*-
"""
第 5 步：BERT 动态词向量实验（角色 A）
用 bert-base-chinese 提取同一个词在不同语境下的上下文向量，算余弦相似度；
同时给每组配一句"同义对照句"（同一义项的另一个句子）作为基线，
证明歧义句对的相似度明显更低，而下降低不是因为"BERT 每句都不一样"。

输出：  bert_result.json（同目录），内容已内联进 ../词向量交互演示.html 的第 ④ 页

运行：  python compute_bert.py
依赖：  torch、transformers（首次运行会从 HuggingFace 下载 bert-base-chinese，约 400 MB）
"""
import json
import pathlib
import torch
from transformers import AutoTokenizer, AutoModel

HERE = pathlib.Path(__file__).resolve().parent
MODEL = "bert-base-chinese"

tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModel.from_pretrained(MODEL, output_hidden_states=True).eval()


def word_vector(sent: str, word: str):
    """取该词所在 token 的最后 4 层隐藏状态（取均值），是 BERT-as-vector 的常规做法"""
    enc = tok(sent, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        out = mdl(**enc)
    hidden = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)[0]   # [seq, dim]

    start = sent.index(word)
    end = start + len(word)
    idx = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start] or [1]
    return hidden[idx].mean(dim=0)


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


CASES = [
    {
        "word": "苹果", "senseA": "水果", "senseB": "手机品牌",
        "amb": [("我今天在超市买了一个很甜的苹果。", "水果义"),
                ("我刚买了一部新款苹果手机。", "品牌义")],
        "same": [("我今天在超市买了一个很甜的苹果。", "水果义"),
                 ("这个苹果是红富士，吃起来特别脆。", "水果义")],
    },
    {
        "word": "阳光", "senseA": "性格开朗", "senseB": "太阳光",
        "amb": [("他是个很阳光的男孩，谁见了都喜欢。", "性格义"),
                ("今天的阳光非常刺眼，我睁不开眼。", "光线义")],
        "same": [("今天的阳光非常刺眼，我睁不开眼。", "光线义"),
                 ("正午的阳光晒得地面发烫。", "光线义")],
    },
    {
        "word": "花", "senseA": "花朵", "senseB": "花钱",
        "amb": [("公园里的花开了，特别香。", "花朵义"),
                ("他昨天花了两千块买球鞋。", "花费义")],
        "same": [("公园里的花开了，特别香。", "花朵义"),
                 ("阳台上那盆花开得正好。", "花朵义")],
    },
]

if __name__ == "__main__":
    result = {"model": MODEL, "layers": "最后4层隐藏状态取均值", "cases": []}
    for c in CASES:
        w = c["word"]
        va = [word_vector(s, w) for s, _ in c["amb"]]
        vc = [word_vector(s, w) for s, _ in c["same"]]
        sim_amb, sim_same = cos(va[0], va[1]), cos(vc[0], vc[1])
        result["cases"].append({
            "word": w, "senseA": c["senseA"], "senseB": c["senseB"],
            "sentA": c["amb"][0][0], "sentB": c["amb"][1][0], "sentA2": c["same"][1][0],
            "cos_amb": round(sim_amb, 4), "cos_same": round(sim_same, 4),
            "gap": round(sim_same - sim_amb, 4),
        })
        print(f"{w}: 歧义句对 cos={sim_amb:.4f} ｜ 同义句对 cos={sim_same:.4f} ｜ 差值 {sim_same-sim_amb:.4f}")

    (HERE / "bert_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已保存:", HERE / "bert_result.json")
