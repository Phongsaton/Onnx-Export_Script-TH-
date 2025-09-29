# src/build_onnx_index.py
# -*- coding: utf-8 -*-
import os, json, argparse, numpy as np, pandas as pd
from pathlib import Path
from .utils import load_config
from .onnx_infer import OnnxEncoder

def save_index(out_dir: Path, answers: list[str], emb: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "answers.npy", emb)
    with open(out_dir / "answers_meta.json", "w", encoding="utf-8") as f:
        json.dump({"answers": answers}, f, ensure_ascii=False, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--onnx_dir", required=True)
    ap.add_argument("--by_module", action="store_true", help="สร้างดัชนีแยกตามคอลัมน์โมดูล (ถ้ามี)")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    cfg = load_config(args.config)
    a_col = cfg["columns"]["answer"]
    m_col = cfg["columns"].get("module", None)
    df = pd.read_csv(cfg["data"]["processed_path"], dtype=str, keep_default_na=False)

    enc = OnnxEncoder(args.onnx_dir, intra_threads=os.cpu_count())

    index_root = Path(cfg["index"]["dir"])
    # Global
    answers = df[a_col].astype(str).tolist()
    A = enc.encode_passages(answers, max_len=args.max_len, batch_size=args.bs)
    save_index(index_root, answers, A)

    # by-module
    if args.by_module and m_col and (m_col in df.columns):
        root = index_root / "by_module"
        for mod, sub in df.groupby(m_col):
            mod = str(mod).strip()
            if not mod: 
                continue
            a = sub[a_col].astype(str).tolist()
            E = enc.encode_passages(a, max_len=args.max_len, batch_size=args.bs)
            save_index(root / mod, a, E)

    print("[build] done.")

if __name__ == "__main__":
    main()
