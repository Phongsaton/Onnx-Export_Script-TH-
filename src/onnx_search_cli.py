# src/onnx_search_cli.py
# -*- coding: utf-8 -*-
import os, re, json, argparse, numpy as np, pandas as pd
from pathlib import Path
from .utils import load_config
from .onnx_infer import OnnxEncoder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--onnx_dir", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--module", default=None)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--min_score", type=float, default=0.35)
    args = ap.parse_args()

    cfg = load_config(args.config)
    index_root = Path(cfg["index"]["dir"])
    enc = OnnxEncoder(args.onnx_dir)

    def load_index(dir_path: Path):
        ans = json.load(open(dir_path / "answers_meta.json", encoding="utf-8"))["answers"]
        emb = np.load(dir_path / "answers.npy")
        return ans, emb

    if args.module:
        d = index_root / "by_module" / args.module
        if not d.exists():
            print("ไม่พบโมดูล:", d); return
        answers, A = load_index(d)
    else:
        answers, A = load_index(index_root)

    q = args.q.strip()
    qv = enc.encode_queries([q], max_len=256, batch_size=32)[0]
    sims = A @ qv
    idxs = np.argsort(-sims)[:args.topk]
    if len(idxs):
        top = float(sims[idxs[0]])
        if top < args.min_score:
            print(f"(low confidence: top1={top:.3f} < {args.min_score})")
        for i, j in enumerate(idxs, 1):
            print(f"[{i}] {float(sims[j]):.3f}  {answers[j][:300]}")

if __name__ == "__main__":
    main()
