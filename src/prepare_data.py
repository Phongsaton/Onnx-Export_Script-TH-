import argparse
import pandas as pd
from .utils import load_config, read_csv_robust, clean_text, ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = read_csv_robust(cfg["data"]["csv_path"])

    q_col = cfg["columns"]["question"]
    a_col = cfg["columns"]["answer"]
    m_col = cfg["columns"].get("module", None)

    if q_col not in df.columns or a_col not in df.columns:
        raise SystemExit(f"CSV must contain columns '{q_col}' and '{a_col}'. Found: {list(df.columns)}")

    # Clean
    for c in [q_col, a_col] + ([m_col] if m_col and m_col in df.columns else []):
        df[c] = df[c].apply(clean_text)

    if cfg["prep"].get("drop_empty", True):
        df = df[(df[q_col].str.len() >= cfg["prep"]["min_question_len"]) &
                (df[a_col].str.len() >= cfg["prep"]["min_answer_len"])]

    df = df.drop_duplicates()

    if cfg["prep"].get("dedup_questions", True):
        norm = df[q_col].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        df = df.loc[~norm.duplicated()].copy()

    ensure_dir(cfg["data"]["processed_path"])
    df.to_csv(cfg["data"]["processed_path"], index=False, encoding="utf-8-sig")

    # Split
    dev_ratio = float(cfg["prep"]["dev_ratio"])
    n_dev = max(1, int(len(df) * dev_ratio))
    df_shuf = df.sample(frac=1.0, random_state=42)
    dev = df_shuf.iloc[:n_dev]
    train = df_shuf.iloc[n_dev:] if len(df_shuf) > n_dev else df_shuf.iloc[0:0]

    ensure_dir(cfg["data"]["train_path"])
    train.to_csv(cfg["data"]["train_path"], index=False, encoding="utf-8-sig")
    ensure_dir(cfg["data"]["dev_path"])
    dev.to_csv(cfg["data"]["dev_path"], index=False, encoding="utf-8-sig")

    print("Processed:", cfg["data"]["processed_path"])
    print("Train:", cfg["data"]["train_path"], "Dev:", cfg["data"]["dev_path"])

if __name__ == "__main__":
    main()
