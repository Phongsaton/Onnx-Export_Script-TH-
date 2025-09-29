# src/train_e5_smart.py
# -*- coding: utf-8 -*-
import argparse, os, unicodedata as ud
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from .utils import load_config, pick_device

def norm(s: str) -> str:
    return ud.normalize("NFKC", str(s)).strip()

def mine_hard_negs_e5(model: SentenceTransformer, queries, answers, gold_idx, k=3, batch=64):
    """หา hard negatives ต่อคำถามด้วย e5-base: เลือกคำตอบที่คล้ายแต่ไม่ใช่ gold"""
    a_texts = [f"passage: {a}" for a in answers]
    A = model.encode(a_texts, batch_size=batch, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)

    q_texts = [f"query: {q}" for q in queries]
    Q = model.encode(q_texts, batch_size=batch, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)

    S = Q @ A.T
    triplets, pairs = [], []
    for i in range(len(queries)):
        g = gold_idx[i]
        if g < 0:
            continue
        order = np.argsort(-S[i])
        negs = [j for j in order if j != g][:k]
        if len(negs) > 0:
            triplets.append(InputExample(texts=[f"query: {queries[i]}",
                                                f"passage: {answers[g]}",
                                                f"passage: {answers[negs[0]]}"]))
        pairs.append(InputExample(texts=[f"query: {queries[i]}", f"passage: {answers[g]}"]))
    return triplets, pairs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--loss", choices=["triplet","mnrl"], default="triplet")
    ap.add_argument("--hard_k", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--warmup_ratio", type=float, default=None)   # รับค่าไว้ แล้วคำนวณเป็น warmup_steps เอง
    ap.add_argument("--max_seq_length", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    q_col = cfg["columns"]["question"]
    a_col = cfg["columns"]["answer"]

    proc = pd.read_csv(cfg["data"]["processed_path"], dtype=str, keep_default_na=False)
    dev  = pd.read_csv(cfg["data"]["dev_path"], dtype=str, keep_default_na=False)

    queries = dev[q_col].astype(str).tolist()
    dev_ans = dev[a_col].astype(str).tolist()
    answers = proc[a_col].astype(str).tolist()

    text_to_idx = {norm(a): i for i, a in enumerate(answers)}
    gold_idx = [text_to_idx.get(norm(a), -1) for a in dev_ans]

    device = pick_device(cfg["runtime"]["device"])
    base_name = cfg["model"]["base_name"]
    out_dir   = cfg["model"]["output_dir"]

    model = SentenceTransformer(base_name, device=device)

    max_len = args.max_seq_length or cfg.get("train", {}).get("max_seq_length", 256)
    try:
        model.max_seq_length = int(max_len)
    except Exception:
        pass

    print(f"[mining] using base model: {base_name}")
    triplets, pairs = mine_hard_negs_e5(model, queries, answers, gold_idx, k=args.hard_k)

    if args.loss == "triplet" and len(triplets) == 0:
        print("[warn] ไม่พบ triplets จาก mining -> สลับไปใช้ mnrl")
        args.loss = "mnrl"

    bs = args.batch_size or cfg.get("train", {}).get("batch_size", 8)
    if args.loss == "triplet":
        train_examples = triplets
        loss_fn = losses.TripletLoss(model, distance_metric=losses.TripletDistanceMetric.COSINE, triplet_margin=0.2)
    else:
        train_examples = pairs if len(pairs) > 0 else [
            InputExample(texts=[f"query: {q}", f"passage: {a}"]) for q, a in zip(queries, dev_ans) if q and a
        ]
        loss_fn = losses.MultipleNegativesRankingLoss(model)

    # สำคัญ: อย่า drop_last เมื่อดาต้าน้อย ไม่งั้น batch อาจเป็นศูนย์
    dl = DataLoader(train_examples, shuffle=True, batch_size=bs, drop_last=False)

    epochs = args.epochs or cfg.get("train", {}).get("epochs", 3)
    lr     = args.lr or cfg.get("train", {}).get("lr", 1.0e-5)
    wr     = args.warmup_ratio or cfg.get("train", {}).get("warmup_ratio", 0.05)

    # คำนวณ warmup_steps จากจำนวนสเต็ปจริง (รุ่นนี้ไม่รองรับ warmup_ratio)
    total_steps = max(1, len(dl) * epochs)
    warmup_steps = max(1, int(total_steps * float(wr)))

    os.makedirs(out_dir, exist_ok=True)
    print(f"[fit] loss={args.loss}, epochs={epochs}, bs={bs}, lr={lr}, warmup_steps={warmup_steps}, max_len={max_len}")

    # ใช้ API รุ่นคลาสสิกของ ST: warmup_steps / optimizer_params / use_amp / output_path
    model.fit(
        train_objectives=[(dl, loss_fn)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        show_progress_bar=True,
        use_amp=False,
        output_path=out_dir
    )

    print(f"[done] saved finetuned model to: {out_dir}")

if __name__ == "__main__":
    main()
