# src/onnx_encode_and_eval.py
# -*- coding: utf-8 -*-
import argparse, os, json, numpy as np, pandas as pd
from pathlib import Path
from .utils import load_config
from .onnx_infer import OnnxEncoder

def recall_at_k(ranks, k, gold_idx):
    hits = sum(1 for i, r in enumerate(ranks) if gold_idx[i] in r[:k])
    return hits / len(ranks) if len(ranks) else 0.0

def mrr(ranks, gold_idx):
    total = 0.0
    for i, r in enumerate(ranks):
        idx = np.where(r == gold_idx[i])[0]
        if len(idx) > 0:
            total += 1.0 / (idx[0] + 1)
    return total / len(ranks) if len(ranks) else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--onnx_dir", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    q_col = cfg["columns"]["question"]
    a_col = cfg["columns"]["answer"]

    processed = pd.read_csv(cfg["data"]["processed_path"], dtype=str, keep_default_na=False)
    dev = pd.read_csv(cfg["data"]["dev_path"], dtype=str, keep_default_na=False)

    answers = processed[a_col].astype(str).tolist()
    dev_q = dev[q_col].astype(str).tolist()
    dev_a = dev[a_col].astype(str).tolist()

    enc = OnnxEncoder(args.onnx_dir, intra_threads=os.cpu_count())
    A = enc.encode_passages(answers, max_len=256, batch_size=64)
    Q = enc.encode_queries(dev_q, max_len=256, batch_size=32)

    S = Q @ A.T
    ranks = np.argsort(-S, axis=1)

    text_to_idx = {t: i for i, t in enumerate(answers)}
    gold_idx = [text_to_idx.get(a, -1) for a in dev_a]
    # กรอง samples ที่ gold ไม่อยู่ในคลัง
    ok = [i for i,g in enumerate(gold_idx) if g >= 0]
    if len(ok) != len(gold_idx):
        S = S[ok]; ranks = ranks[ok]; gold_idx = [gold_idx[i] for i in ok]

    print("=== Retrieval Metrics (ONNX) ===")
    for k in cfg["eval"]["top_k"]:
        print(f"Recall@{k}: {recall_at_k(ranks, int(k), gold_idx):.3f}")
    print(f"MRR: {mrr(ranks, gold_idx):.3f}")

if __name__ == "__main__":
    main()
