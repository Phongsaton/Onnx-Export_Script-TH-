#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Patched search_cli.py
- Reads index path from config.yaml (index.corpus_pkl)
- Supports reranker (BAAI/bge-reranker-v2-m3)
- Adds hybrid scoring = alpha * cosine + (1 - alpha) * keyword_boost
- Safer module filtering with fallback
- Softer default thresholds for small datasets
"""

import argparse
import os
import pickle
from typing import List, Tuple
import yaml
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------- Reranker ----------------------
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

_RERANK_TOK = None
_RERANK_MDL = None

def load_reranker(model_name: str = "BAAI/bge-reranker-v2-m3"):
    global _RERANK_TOK, _RERANK_MDL
    if _RERANK_TOK is None or _RERANK_MDL is None:
        print(f"[info] loading reranker: {model_name}")
        _RERANK_TOK = AutoTokenizer.from_pretrained(model_name)
        _RERANK_MDL = AutoModelForSequenceClassification.from_pretrained(model_name)
        _RERANK_MDL.eval()
    return _RERANK_TOK, _RERANK_MDL

@torch.inference_mode()
def rerank(query: str, candidates: List[str]) -> List[int]:
    tok, mdl = load_reranker()
    batch = tok([query]*len(candidates), candidates, padding=True, truncation=True, return_tensors="pt")
    logits = mdl(**batch).logits.view(-1)  # higher = better
    order = torch.argsort(logits, descending=True)
    return order.tolist()
# -----------------------------------------------------

def jaccard_similarity(a: str, b: str, ngram: int = 3) -> float:
    if a is None or b is None:
        return 0.0
    a = str(a)
    b = str(b)
    if len(a) < ngram or len(b) < ngram:
        return 0.0
    a_set = set([a[i:i+ngram] for i in range(len(a)-ngram+1)])
    b_set = set([b[i:i+ngram] for i in range(len(b)-ngram+1)])
    if not a_set or not b_set:
        return 0.0
    return len(a_set & b_set) / max(1, len(a_set | b_set))

def keyword_boost(q: str, text: str) -> float:
    q_tokens = [t for t in str(q).lower().split() if len(t) >= 3]
    txt = str(text).lower()
    if not q_tokens:
        return 0.0
    hit = sum(1 for t in q_tokens if t in txt)
    return hit / len(q_tokens)

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--q", type=str, required=True, help="คำถามที่ต้องการค้นหา")
    ap.add_argument("--module", type=str, default=None, help="จำกัดในโมดูล")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--min_score", type=float, default=0.25)
    ap.add_argument("--min_margin", type=float, default=0.03)
    ap.add_argument("--min_jaccard", type=float, default=0.00)
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--reranker", action="store_true", help="เปิด cross-encoder reranking")
    ap.add_argument("--rerank_k", type=int, default=10, help="จำนวน top-k ที่จะ rerank")
    ap.add_argument("--hybrid", action="store_true", help="ใช้ hybrid score = alpha*cos + (1-alpha)*keyword_boost")
    ap.add_argument("--alpha", type=float, default=0.90, help="น้ำหนัก cosine ใน hybrid")
    args = ap.parse_args()

    cfg = load_config(args.config)

    idx_pkl = (cfg.get("index") or {}).get("corpus_pkl", "outputs/corpus_embeds.pkl")
    model_dir = None
    if "model" in cfg:
        model_dir = cfg["model"].get("output_dir") or cfg["model"].get("base_name")
    if not model_dir:
        model_dir = "intfloat/multilingual-e5-small"

    if not os.path.exists(idx_pkl):
        raise FileNotFoundError(f"index not found: {idx_pkl}. สร้างด้วย: python -m src.build_corpus_index {args.config}")
    with open(idx_pkl, "rb") as f:
        blob = pickle.load(f)
    embeds = np.asarray(blob["embeddings"]).astype("float32")
    answers = blob["answers"]
    questions = blob.get("questions", [""]*len(answers))
    modules = blob.get("modules", [""]*len(answers))

    model = SentenceTransformer(model_dir)
    q_emb = model.encode([args.q], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")

    sims = np.dot(embeds, q_emb)
    idxs = np.argsort(-sims).tolist()

    if args.module:
        filt = [i for i in idxs if str(modules[i]).strip() == args.module]
        if filt:
            idxs = filt
        else:
            print("[warn] ไม่มีผลลัพธ์ใน module → fallback global")

    if args.reranker and len(idxs) > 1:
        k = min(args.rerank_k, len(idxs))
        cand_idxs = idxs[:k]
        cand_texts = [answers[i] for i in cand_idxs]
        try:
            order_local = rerank(args.q, cand_texts)
            idxs = [cand_idxs[i] for i in order_local] + idxs[k:]
        except Exception as e:
            print(f"[warn] reranker failed: {e}")

    results = []
    for i in idxs[:args.topk]:
        cos = float(sims[i])
        jac = jaccard_similarity(args.q, questions[i], args.ngram)
        if cos >= args.min_score and jac >= args.min_jaccard:
            if args.hybrid:
                kbo = keyword_boost(args.q, f"{questions[i]} {answers[i]}")
                hyb = args.alpha * cos + (1.0 - args.alpha) * kbo
                results.append((hyb, cos, kbo, answers[i], questions[i], modules[i]))
            else:
                results.append((cos, cos, 0.0, answers[i], questions[i], modules[i]))

    results.sort(key=lambda x: x[0], reverse=True)

    print("\n=== Results ===")
    if not results:
        print("ไม่พบคำตอบ")
    else:
        for score, cos, kbo, a, q, m in results:
            if args.hybrid:
                print(f"[{m}] hybrid={score:.3f} cos={cos:.3f} kboost={kbo:.2f}")
            else:
                print(f"[{m}] score={cos:.3f}")
            print(f"Q: {q}")
            print(f"A: {a}\n")

if __name__ == "__main__":
    main()
