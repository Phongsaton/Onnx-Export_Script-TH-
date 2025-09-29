import argparse, os
import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation
from .utils import load_config, set_seed, pick_device

def build_examples(df: pd.DataFrame, q_col: str, a_col: str):
    ex = []
    for _, r in df.iterrows():
        q = str(r[q_col]).strip(); a = str(r[a_col]).strip()
        if q and a: ex.append(InputExample(texts=[q, a]))
    return ex

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["runtime"]["seed"])

    q_col = cfg["columns"]["question"]
    a_col = cfg["columns"]["answer"]

    train_df = pd.read_csv(cfg["data"]["train_path"], dtype=str, keep_default_na=False)
    dev_df = pd.read_csv(cfg["data"]["dev_path"], dtype=str, keep_default_na=False)

    train_ex = build_examples(train_df, q_col, a_col)
    dev_ex = build_examples(dev_df, q_col, a_col)

    device = pick_device(cfg["runtime"]["device"])
    model = SentenceTransformer(cfg["model"]["base_name"], device=device)
    model.max_seq_length = int(cfg["train"]["max_seq_length"])

    # DataLoader
    dl = DataLoader(train_ex, shuffle=True, batch_size=int(cfg["train"]["batch_size"]),
                    num_workers=int(cfg["runtime"]["num_workers"]))

    # Loss
    loss_fn = losses.MultipleNegativesRankingLoss(model)

    # Evaluator (IR)
    queries = {f"q{i}": q for i, q in enumerate(dev_df[q_col].tolist())}
    corpus  = {f"a{i}": a for i, a in enumerate(dev_df[a_col].tolist())}
    relevant = {f"q{i}": {f"a{i}"} for i in range(len(dev_df))}
    ir_eval = evaluation.InformationRetrievalEvaluator(queries, corpus, relevant, name="dev-ir", show_progress_bar=True)

    warmup = int(len(dl) * float(cfg["train"]["warmup_ratio"]) * int(cfg["train"]["epochs"]))
    out_dir = cfg["model"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    use_amp = (device == "cuda")

    model.fit(
        train_objectives=[(dl, loss_fn)],
        epochs=int(cfg["train"]["epochs"]),
        warmup_steps=warmup,
            output_path=out_dir,
            use_amp=use_amp
    )
    print("Saved model to:", out_dir)

if __name__ == "__main__":
    main()
