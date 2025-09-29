#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Patched build_corpus_index.py
- Reads all paths/columns from config.yaml
- Optionally concatenates question + answer into the indexed passage
- Cleans Thai CSV encoding robustly
"""

import os, sys, yaml, pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

def read_csv_robust(path, columns):
    last_exc = None
    for enc in ("utf-8-sig", "utf-8", "tis-620", "cp874"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except Exception as e:
            last_exc = e
            df = None
    if df is None:
        raise RuntimeError(f"อ่าน CSV ไม่สำเร็จ: {path} ({last_exc})")

    df.rename(columns=lambda x: str(x).strip(), inplace=True)

    q_col = str(columns.get("question", "คำถาม")).strip()
    a_col = str(columns.get("answer", "คำตอบ")).strip()
    m_col = str(columns.get("module", "Module")).strip()

    for need in (q_col, a_col):
        if need not in df.columns:
            raise KeyError(f"ไม่พบคอลัมน์ '{need}' (columns={list(df.columns)})")

    if m_col not in df.columns:
        df[m_col] = ""

    def clean(s):
        s = str(s) if not pd.isna(s) else ""
        return " ".join(s.strip().split())
    df[q_col] = df[q_col].map(clean)
    df[a_col] = df[a_col].map(clean)
    df[m_col] = df[m_col].fillna("").map(clean)

    df = df[(df[q_col] != "") & (df[a_col] != "")].reset_index(drop=True)
    return df, q_col, a_col, m_col

def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    data_path = (cfg.get("data") or {}).get("path", "data/QA.csv")
    columns = (cfg.get("columns") or {"question": "คำถาม", "answer": "คำตอบ", "module": "Module"})
    model_dir = None
    if "model" in cfg:
        model_dir = cfg["model"].get("output_dir") or cfg["model"].get("base_name")
    if not model_dir:
        model_dir = "intfloat/multilingual-e5-small"

    index_section = cfg.get("index") or {}
    out_pkl = index_section.get("corpus_pkl", "outputs/corpus_embeds.pkl")
    concat_qa = index_section.get("concat_q_and_a", True)

    os.makedirs(os.path.dirname(out_pkl), exist_ok=True)

    print(f"[info] CSV: {data_path}")
    print(f"[info] model: {model_dir}")
    print(f"[info] save to: {out_pkl}")
    print(f"[info] concat_q_and_a: {concat_qa}")

    df, q_col, a_col, m_col = read_csv_robust(data_path, columns)
    model = SentenceTransformer(model_dir)

    if concat_qa:
        passages = (df[q_col] + " || " + df[a_col]).tolist()
    else:
        passages = df[a_col].tolist()

    questions = df[q_col].tolist()
    answers = df[a_col].tolist()
    modules = df[m_col].tolist()

    print(f"[encode] {len(passages)} passages ...")
    embeds = model.encode(passages, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
    embeds = embeds.astype("float32")

    with open(out_pkl, "wb") as f:
        pickle.dump(
            {
                "embeddings": embeds,
                "answers": answers,
                "questions": questions,
                "modules": modules,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[done] wrote: {out_pkl} (shape={embeds.shape})")

if __name__ == "__main__":
    main()
