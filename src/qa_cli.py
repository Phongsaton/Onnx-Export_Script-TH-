# src/qa_cli.py
# -*- coding: utf-8 -*-
import os, re, json, argparse, numpy as np, pandas as pd, unicodedata as ud
from sentence_transformers import SentenceTransformer
from .utils import load_config, pick_device

def norm(s: str) -> str:
    return ud.normalize("NFKC", str(s)).strip()

def norm_lower(s: str) -> str:
    return ud.normalize("NFKC", str(s)).strip().lower()

def safe_dirname(s: str) -> str:
    return re.sub(r'[\\/|:*?"<>]', "_", str(s))

def char_ngrams(s: str, n: int = 3):
    s = norm_lower(s)
    if not s: return set()
    s = re.sub(r"\s+", "", s)
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))} if len(s) >= n else {s}

def jaccard(a: str, b: str, n: int = 3) -> float:
    A, B = char_ngrams(a, n), char_ngrams(b, n)
    if not A or not B: return 0.0
    inter = len(A & B); union = len(A | B)
    return inter / union if union else 0.0

def get_model_dim(model: SentenceTransformer) -> int:
    try:
        return model.get_sentence_embedding_dimension()
    except Exception:
        v = model.encode(["x"], convert_to_numpy=True, normalize_embeddings=True)[0]
        return int(v.shape[-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--q", required=True, help="คำถาม")
    ap.add_argument("--module", default=None, help="ระบุโมดูล (ถ้าไม่ใส่ จะเดาให้)")
    ap.add_argument("--use_base", action="store_true", help="ใช้โมเดลฐานแทน finetuned")
    ap.add_argument("--topk", type=int, default=5, help="ใช้ตอน verbose เพื่อดูผู้สมัคร")
    ap.add_argument("--min_score", type=float, default=0.35, help="เกณฑ์ความมั่นใจขั้นต่ำของ top1")
    ap.add_argument("--min_margin", type=float, default=0.08, help="ส่วนต่างคะแนน top1-top2 ขั้นต่ำ")
    ap.add_argument("--min_jaccard", type=float, default=0.02, help="เกณฑ์ Jaccard n-gram ขั้นต่ำกับคำตอบอันดับ 1")
    ap.add_argument("--ngram", type=int, default=3, help="ขนาด n-gram ของ Jaccard (ไทยแนะนำ 3)")
    ap.add_argument("--module_min_score", type=float, default=0.20, help="เกณฑ์เลือกโมดูลอัตโนมัติ")
    ap.add_argument("--strict", action="store_true", help="ถ้าไม่ผ่านเกณฑ์ จะไม่พิมพ์คำตอบใด ๆ")
    ap.add_argument("--verbose", action="store_true", help="พิมพ์คะแนน/ดีบัก/ผู้สมัคร Top-K")
    ap.add_argument("--rebuild", action="store_true", help="รีบิลด์ดัชนีใหม่ให้เข้ากับโมเดลปัจจุบัน")
    args = ap.parse_args()

    cfg = load_config(args.config)
    q_col = cfg["columns"]["question"]
    a_col = cfg["columns"]["answer"]
    m_col = cfg["columns"].get("module", None)

    df = pd.read_csv(cfg["data"]["processed_path"], dtype=str, keep_default_na=False)

    device = pick_device(cfg["runtime"]["device"])
    model_path = cfg["model"]["base_name"] if args.use_base else cfg["model"]["output_dir"]
    model = SentenceTransformer(model_path, device=device)
    emb_dim = get_model_dim(model)

    def encode_query(text: str):
        name = (model_path or "").lower()
        if "e5" in name:
            text = f"query: {text}"
        return model.encode([text], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0]

    def encode_passages(texts):
        name = (model_path or "").lower()
        if "e5" in name:
            texts = [f"passage: {t}" for t in texts]
        return model.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

    index_root = cfg["index"]["dir"]
    by_mod_root = os.path.join(index_root, "by_module")
    os.makedirs(index_root, exist_ok=True)

    def build_index_for_answers(answers, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        if len(answers) == 0:
            np.save(os.path.join(out_dir, "answers.npy"), np.zeros((0, emb_dim), dtype=np.float32))
            with open(os.path.join(out_dir, "answers_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"answers": []}, f, ensure_ascii=False, indent=2)
            return
        emb = encode_passages(answers)
        np.save(os.path.join(out_dir, "answers.npy"), emb)
        with open(os.path.join(out_dir, "answers_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"answers": answers}, f, ensure_ascii=False, indent=2)

    def load_or_build(answers, out_dir, force=False):
        npy = os.path.join(out_dir, "answers.npy")
        meta = os.path.join(out_dir, "answers_meta.json")
        if force or not os.path.exists(npy):
            build_index_for_answers(answers, out_dir)
        emb = np.load(npy)
        if emb.ndim != 2 or emb.shape[1] != emb_dim:
            build_index_for_answers(answers, out_dir)
            emb = np.load(npy)
        if os.path.exists(meta):
            try:
                answers = json.load(open(meta, encoding="utf-8"))["answers"]
            except Exception:
                pass
        return answers, emb

    # ---------- เลือกโมดูล ----------
    picked_module = None
    if m_col and (m_col in df.columns):
        if args.module:
            uniq = {}
            for raw in df[m_col].astype(str).tolist():
                n = norm_lower(raw)
                if n and n not in uniq:
                    uniq[n] = raw
            target = norm_lower(args.module)
            if target in uniq:
                picked_module = uniq[target]
            else:
                cands = [raw for nrm, raw in uniq.items() if target in nrm]
                if len(cands) == 1:
                    picked_module = cands[0]
                elif len(cands) > 1:
                    if args.verbose:
                        print("พบหลายโมดูลที่ใกล้เคียง:", cands)
                    picked_module = cands[0]
        else:
            # เดาโมดูลอัตโนมัติด้วย centroid similarity
            q_vec = encode_query(args.q)
            scores = []
            for module, grp in df.groupby(m_col):
                answers_m = grp[a_col].astype(str).tolist()
                out_dir_m = os.path.join(by_mod_root, safe_dirname(module))
                answers_m, emb_m = load_or_build(answers_m, out_dir_m, force=args.rebuild)
                if emb_m.shape[0] == 0: continue
                centroid = emb_m.mean(axis=0); centroid /= (np.linalg.norm(centroid) + 1e-12)
                scores.append((float(centroid @ q_vec), module))
            if scores:
                scores.sort(reverse=True)
                if args.verbose:
                    print("module candidates:", scores[:3])
                if scores[0][0] >= args.module_min_score:
                    picked_module = scores[0][1]

    # ---------- เตรียมคอร์ปัส ----------
    if picked_module:
        sub = df[df[m_col] == picked_module]
        answers = sub[a_col].astype(str).tolist()
        out_dir = os.path.join(by_mod_root, safe_dirname(picked_module))
        answers, ans_emb = load_or_build(answers, out_dir, force=args.rebuild)
        scope = f"module:{picked_module}"
    else:
        answers = df[a_col].astype(str).tolist()
        out_dir = index_root
        answers, ans_emb = load_or_build(answers, out_dir, force=args.rebuild)
        scope = "global"

    if ans_emb.shape[0] == 0:
        if args.verbose: print(f"[{scope}] ไม่มีคำตอบในคอร์ปัส")
        return

    # ---------- ค้นหา & ตัดสินใจ ----------
    q_emb = encode_query(args.q)
    sims = ans_emb @ q_emb
    idxs = np.argsort(-sims)[: min(args.topk, len(answers))]
    if len(idxs) == 0:
        if args.verbose: print(f"[{scope}] ไม่พบผู้สมัคร")
        return

    top1 = float(sims[idxs[0]])
    top2 = float(sims[idxs[1]]) if len(idxs) > 1 else -1.0
    margin = top1 - top2 if top2 >= 0 else top1
    jac = jaccard(args.q, answers[idxs[0]], n=args.ngram)

    if args.verbose:
        print(f"[{scope}] top1={top1:.3f}, top2={top2:.3f}, margin={margin:.3f}, jaccard={jac:.3f}")

    pass_score   = (top1 >= args.min_score)
    pass_margin  = (margin >= args.min_margin)
    pass_lexical = (jac   >= args.min_jaccard)

    if not (pass_score and pass_margin and pass_lexical):
        if args.strict:
            return
        reasons = []
        if not pass_score:   reasons.append(f"top1<{args.min_score}")
        if not pass_margin:  reasons.append(f"margin<{args.min_margin}")
        if not pass_lexical: reasons.append(f"jaccard<{args.min_jaccard}")
        print("(low confidence: " + ", ".join(reasons) + ")")
        print(answers[idxs[0]][:2000])
        return

    # ผ่านเกณฑ์ → ตอบ “คำตอบเดียว”
    print(answers[idxs[0]][:2000])

    if args.verbose and len(idxs) > 1:
        for i, j in enumerate(idxs[1:], start=2):
            print(f"[{i}] {float(sims[j]):.3f}  {answers[j][:300]}")

if __name__ == "__main__":
    main()
