# -*- coding: utf-8 -*-
import os, json, argparse, numpy as np, pandas as pd, unicodedata as ud
from sentence_transformers import SentenceTransformer
from .utils import load_config, pick_device

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--use_base", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    a_col = cfg["columns"]["answer"]
    m_col = cfg["columns"].get("module", None)
    if not m_col:
        raise SystemExit("config.yaml ไม่มี columns.module")

    df = pd.read_csv(cfg["data"]["processed_path"], dtype=str, keep_default_na=False)

    device = pick_device(cfg["runtime"]["device"])
    model_path = cfg["model"]["base_name"] if args.use_base else cfg["model"]["output_dir"]
    model = SentenceTransformer(model_path, device=device)

    def encode_passages(texts):
        name = (model_path or "").lower()
        if "e5" in name:  # รองรับ e5 อัตโนมัติ
            texts = [f"passage: {t}" for t in texts]
        return model.encode(texts, batch_size=64, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=True)

    out_root = os.path.join(cfg["index"]["dir"], "by_module")
    os.makedirs(out_root, exist_ok=True)

    for module, g in df.groupby(m_col):
        answers = g[a_col].astype(str).tolist()
        emb = encode_passages(answers)

        d = os.path.join(out_root, str(module))
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "answers.npy"), emb)
        with open(os.path.join(d, "answers_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"module": module, "answers": answers}, f, ensure_ascii=False, indent=2)
        print(f"built {module}: {len(answers)} items")

if __name__ == "__main__":
    main()