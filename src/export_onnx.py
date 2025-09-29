#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Export encoder ONNX (pooled + L2-normalized embeddings)

- เลือกใช้ fine-tuned ก่อนเสมอ: <output_dir>/0_Transformer (ถ้ามี)
- tokenizer โหลดจาก <output_dir> (เพราะมี tokenizer.json) ถ้าไม่มีค่อย fallback base_name
- ส่งอินพุตเป็น int64 (input_ids, attention_mask)
- เอาท์พุตเป็น [B, H] (mean-pool + L2 normalize)
- รองรับ args: --config --out --out_dir --use_base --opset --external --seq_len --dynamo --no_fold
  * ถ้า PyTorch ไม่รองรับ --external จะ fallback ให้อัตโนมัติ
"""

import argparse, json, os, time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# ---------------------- CLI ----------------------
def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--out", type=str, default="onnx_path/encoder.onnx", help="ONNX file path")
    ap.add_argument("--out_dir", type=str, default="onnx_path", help="Folder to save tokenizer/configs")
    ap.add_argument("--use_base", action="store_true", help="Force using model.base_name (ignore fine-tuned)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--external", action="store_true", help="Try external data format (fallback if unsupported)")
    ap.add_argument("--seq_len", type=int, default=192)
    ap.add_argument("--dynamo", action="store_true", help="Use torch.onnx.dynamo_export if available")
    ap.add_argument("--no_fold", action="store_true", help="Disable constant folding")
    return ap

# ---------------------- YAML ---------------------
def load_cfg(path: str):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

# ------------------- Model Wrapper ----------------
class MeanPoolNormalize(nn.Module):
    def __init__(self, backbone: AutoModel):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state  # [B, L, H]
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)  # [B, L, 1]
        summed = (last_hidden * mask).sum(dim=1)                  # [B, H]
        counts = mask.sum(dim=1).clamp(min=1e-9)                  # [B, 1]
        pooled = summed / counts                                  # [B, H]
        norm = torch.norm(pooled, p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        return pooled / norm

# ------------------- Helpers ----------------------
def prefer_backbone_src(ft_root: str, base: str, use_base: bool):
    if not use_base and ft_root:
        ft_tr = os.path.join(ft_root, "0_Transformer")
        if os.path.isdir(ft_tr):
            return ft_tr
        if os.path.isdir(ft_root):
            # บางครั้งโหลดจากรากของ ST ได้ (ถ้ามี config ของ HF ครบ)
            return ft_root
    return base

def prefer_tokenizer_src(ft_root: str, base: str):
    if ft_root and os.path.isdir(ft_root):
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "merges.txt", "special_tokens_map.json"):
            if os.path.exists(os.path.join(ft_root, name)):
                return ft_root
    return base

def safe_hf_load_tokenizer(src: str):
    try:
        return AutoTokenizer.from_pretrained(src, use_fast=True, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(src, use_fast=True)

def safe_hf_load_model(src: str):
    try:
        return AutoModel.from_pretrained(src, local_files_only=True)
    except Exception:
        return AutoModel.from_pretrained(src)

# -------------------- Export ----------------------
def export_onnx(backbone: AutoModel, out_path: str, seq_len: int, opset: int, external: bool, dynamo: bool, do_const_folding: bool):
    model = MeanPoolNormalize(backbone).eval()

    # dummy inputs (int64)
    B, L = 2, int(seq_len)
    dummy_ids = torch.ones((B, L), dtype=torch.long)
    dummy_mask = torch.ones((B, L), dtype=torch.long)

    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)

    # New exporter (optional)
    if dynamo and hasattr(torch.onnx, "dynamo_export"):
        print(f"[export] exporting with torch.onnx.dynamo_export (opset={opset}) → {out_path}")
        ep = torch.onnx.dynamo_export(model, dummy_ids, dummy_mask, dynamic_shapes=True)
        ep.save(out_path)
        return

    # Classic exporter (with safe fallback for 'use_external_data_format')
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "sequence"},
        "attention_mask": {0: "batch", 1: "sequence"},
        "embeddings": {0: "batch", 1: "hidden"},
    }
    print(f"[export] exporting with torch.onnx.export (opset={opset}) → {out_path}")
    try:
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            out_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["embeddings"],
            dynamic_axes=dynamic_axes,
            do_constant_folding=do_const_folding,
            opset_version=opset,
            export_params=True,
            use_external_data_format=external,  # อาจไม่รองรับใน PyTorch บางเวอร์ชัน
        )
    except TypeError:
        # PyTorch เวอร์ชันคุณ: ไม่มีพารามิเตอร์นี้ → ลองใหม่แบบไม่ใส่
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            out_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["embeddings"],
            dynamic_axes=dynamic_axes,
            do_constant_folding=do_const_folding,
            opset_version=opset,
            export_params=True,
        )

# ---------------------- Main ----------------------
def main():
    args = build_parser().parse_args()

    try:
        import onnx
        print(f"[export] onnx={onnx.__version__} path={os.path.dirname(onnx.__file__)}")
    except Exception:
        print("[export] WARNING: onnx not found at import time; ensure it's installed.")

    cfg = load_cfg(args.config)
    mcfg = cfg.get("model") or {}
    base = (mcfg.get("base_name") or "intfloat/multilingual-e5-small").strip()
    ft_root = (mcfg.get("output_dir") or "").strip()

    model_src = prefer_backbone_src(ft_root, base, args.use_base)
    tok_src = prefer_tokenizer_src(ft_root, base)

    print(f"[export] loading backbone from: {model_src}")
    print(f"[export] loading tokenizer from: {tok_src}")

    tokenizer = safe_hf_load_tokenizer(tok_src)  # noqa: F841 (ต้องการเซฟทีหลัง)
    backbone = safe_hf_load_model(model_src)

    export_onnx(
        backbone=backbone,
        out_path=args.out,
        seq_len=args.seq_len,
        opset=args.opset,
        external=args.external,
        dynamo=args.dynamo,
        do_const_folding=not args.no_fold,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        tokenizer.save_pretrained(str(out_dir))
    except Exception as e:
        print(f"[export] WARN: failed to save tokenizer to {out_dir}: {e}")

    pooling_cfg = {"pooling": "mean", "normalize": True, "seq_len": int(args.seq_len)}
    (out_dir / "pooling_config.json").write_text(json.dumps(pooling_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "model_src": model_src,
        "tokenizer_src": tok_src,
        "opset": int(args.opset),
        "seq_len": int(args.seq_len),
        "external": bool(args.external),
        "dynamo": bool(args.dynamo),
        "const_folding": bool(not args.no_fold),
        "pytorch": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("ONNX:", args.out)
    print("Tokenizer & configs:", args.out_dir)
    print("[export] done.")

if __name__ == "__main__":
    main()
