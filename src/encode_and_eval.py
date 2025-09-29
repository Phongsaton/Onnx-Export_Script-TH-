# -*- coding: utf-8 -*-
import argparse, os, json
import unicodedata as ud
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from .utils import load_config, pick_device

def norm(s: str) -> str:
    # ปรับฟอร์แมตให้เทียบเท่ากัน (กันช่องว่าง/รูปแบบตัวอักษร)
    return ud.normalize("NFKC", str(s)).strip().lower()

def recall_at_k(ranks, k, gold_idx):
    hits = 0
    n = 0
    for i, r in enumerate(ranks):
        g = gold_idx[i]
        if g < 0:
            continue
        n += 1
        if g in r[:k]:
            hits += 1
    return (hits / n) if n else 0.0

def mrr(ranks, gold_idx):
    total = 0.0
    n = 0
    for i, r in enumerate(ranks):
        g = gold_idx[i]
        if g < 0:
            continue
        n += 1
        idx = np.where(r == g)[0]
        if len(idx) > 0:
            total += 1.0 / (idx[0] + 1)
    return (total / n) if n else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--use_base", action="store_true", help="encode with base model instead of finetuned")
    args = ap.parse_args()

    cfg = load_config(args.config)
    q_col = cfg["columns"]["question"]
    a_col = cfg["columns"]["answer"]
    m_col = cfg["columns"].get("module", None)

    device = pick_device(cfg["runtime"]["device"])
    model_path = cfg["model"]["base_name"] if args.use_base else cfg["model"]["output_dir"]
    model = SentenceTransformer(model_path, device=device)

    def encode_queries(texts):
        name = (model_path or "").lower()
        # e5 family ต้อง prefix
        if "multilingual-e5" in name or "/e5-" in name or name.endswith("e5") or "intfloat/e5" in name:
            texts = [f"query: {t}" for t in texts]
        return model.encode(
            texts, batch_size=64, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False
        )

    def encode_passages(texts):
        name = (model_path or "").lower()
        if "multilingual-e5" in name or "/e5-" in name or name.endswith("e5") or "intfloat/e5" in name:
            texts = [f"passage: {t}" for t in texts]
        return model.encode(
            texts, batch_size=64, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=True
        )

    # -------- โหลดข้อมูล --------
    processed = pd.read_csv(cfg["data"]["processed_path"], dtype=str, keep_default_na=False)
    dev = pd.read_csv(cfg["data"]["dev_path"], dtype=str, keep_default_na=False)

    # -------- Global (ไม่กรองโมดูล) --------
    answers = processed[a_col].astype(str).tolist()
    ans_emb = encode_passages(answers)

    # เก็บ index global ตามเดิม
    index_dir = cfg["index"]["dir"]
    os.makedirs(index_dir, exist_ok=True)
    np.save(os.path.join(index_dir, "answers.npy"), ans_emb)
    with open(os.path.join(index_dir, "answers_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"answers": answers}, f, ensure_ascii=False, indent=2)

    dev_q = dev[q_col].astype(str).tolist()
    dev_a = dev[a_col].astype(str).tolist()
    dev_q_emb = encode_queries(dev_q)

    S = dev_q_emb @ ans_emb.T   # cosine = dot (เพราะ normalize แล้ว)
    ranks = np.argsort(-S, axis=1)

    # Gold index แบบ normalize
    text_to_idx = {norm(t): i for i, t in enumerate(answers)}
    gold_idx = [text_to_idx.get(norm(a), -1) for a in dev_a]

    top_ks = cfg.get("eval", {}).get("top_k", [1, 3, 5, 10])

    print("=== Global Retrieval Metrics ===")
    for k in top_ks:
        print(f"Recall@{k}: {recall_at_k(ranks, int(k), gold_idx):.3f}")
    print(f"MRR: {mrr(ranks, gold_idx):.3f}")

    # -------- Module-aware (ถ้ามีคอลัมน์ module) --------
    if m_col and (m_col in processed.columns) and (m_col in dev.columns):
        R_sum = {int(k): 0 for k in top_ks}
        M_sum = 0.0
        N_sum = 0

        for module, dev_grp in dev.groupby(m_col):
            proc_grp = processed[processed[m_col] == module]
            if len(proc_grp) == 0:
                continue

            answers_m = proc_grp[a_col].astype(str).tolist()
            ans_emb_m = encode_passages(answers_m)

            dev_q_m = dev_grp[q_col].astype(str).tolist()
            dev_a_m = dev_grp[a_col].astype(str).tolist()
            dev_q_emb_m = encode_queries(dev_q_m)

            S_m = dev_q_emb_m @ ans_emb_m.T
            ranks_m = np.argsort(-S_m, axis=1)

            t2i_m = {norm(t): i for i, t in enumerate(answers_m)}
            gold_idx_m = [t2i_m.get(norm(a), -1) for a in dev_a_m]

            # สะสม
            for k in top_ks:
                R_sum[int(k)] += int(round(recall_at_k(ranks_m, int(k), gold_idx_m) * len(dev_q_m)))
            M_sum += mrr(ranks_m, gold_idx_m) * len(dev_q_m)
            N_sum += len(dev_q_m)

        print("\n=== Module-aware Retrieval Metrics ===")
        if N_sum == 0:
            print("No comparable samples by module.")
        else:
            for k in top_ks:
                print(f"Recall@{k}: {R_sum[int(k)]/N_sum:.3f}")
            print(f"MRR: {M_sum/N_sum:.3f}")

if __name__ == "__main__":
    main()
