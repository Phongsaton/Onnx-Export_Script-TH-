# src/onnx_infer.py
#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

def _pick_model_path(onnx_dir: str):
    for name in ("encoder.onnx", "model.onnx"):
        p = os.path.join(onnx_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"ไม่พบไฟล์ ONNX ใน {onnx_dir} (ลองหา encoder.onnx / model.onnx)")

class OnnxEncoder:
    """
    ใช้โดย onnx_encode_and_eval:
      - encode_passages(texts, max_len=256, batch_size=64)
      - encode_queries(texts,  max_len=256, batch_size=64)
    """
    def __init__(self, onnx_dir: str, threads: int = 4, intra_threads: int = None,
                 query_prefix: str = "query: ", passage_prefix: str = "passage: "):
        self.onnx_dir = onnx_dir
        self.model_path = _pick_model_path(onnx_dir)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

        # รับทั้ง threads และ intra_threads (สำหรับโค้ดที่เรียกด้วย intra_threads=...)
        if intra_threads is None:
            intra_threads = int(os.environ.get("ORT_THREADS", threads))

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = int(intra_threads)
        so.log_severity_level = 2

        self.sess = ort.InferenceSession(self.model_path, sess_options=so, providers=["CPUExecutionProvider"])

        # โหลด tokenizer จากโฟลเดอร์เดียวกับ ONNX (ตอน export เซฟไว้แล้ว)
        self.tok = AutoTokenizer.from_pretrained(onnx_dir, use_fast=True)

        # เดาชื่ออินพุตจากกราฟ (กันเคสชื่อไม่ตรง)
        self._input_ids_name = None
        self._attn_mask_name = None
        for inp in self.sess.get_inputs():
            n = inp.name.lower()
            if self._input_ids_name is None and "input_ids" in n:
                self._input_ids_name = inp.name
            if self._attn_mask_name is None and ("attention_mask" in n or "attn_mask" in n):
                self._attn_mask_name = inp.name
        if self._input_ids_name is None:
            self._input_ids_name = "input_ids"
        if self._attn_mask_name is None:
            self._attn_mask_name = "attention_mask"

    def _encode(self, texts, max_len=256, batch_size=64, is_query=False):
        if not texts:
            return np.zeros((0, 384), dtype="float32")  # safe default

        all_embs = []
        pref = self.query_prefix if is_query else self.passage_prefix

        for s in range(0, len(texts), batch_size):
            batch = texts[s:s+batch_size]
            enc = self.tok([pref + (t or "") for t in batch],
                           padding=True, truncation=True, max_length=max_len, return_tensors="np")

            # 🔧 สำคัญ: ONNX ต้องการ int64
            inputs = {
                self._input_ids_name: enc["input_ids"].astype(np.int64),
                self._attn_mask_name: enc["attention_mask"].astype(np.int64),
            }

            outs = self.sess.run(None, inputs)
            hidden = outs[0]  # อาจเป็น [B,H] หรือ [B,L,H]

            if hidden.ndim == 2:
                pooled = hidden.astype("float32")           # [B,H]
            elif hidden.ndim == 3:
                # mean-pool ด้วย mask
                mask = enc["attention_mask"].astype(np.float32)[:, :, None]  # [B,L,1]
                denom = np.clip(mask.sum(axis=1, keepdims=True), 1e-9, None) # [B,1,1]
                pooled = (hidden.astype(np.float32) * mask).sum(axis=1) / denom.squeeze(2)  # [B,H]
            else:
                raise RuntimeError(f"Unexpected ONNX output shape: {hidden.shape}")

            # L2 normalize
            norm = np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-12
            pooled = (pooled / norm).astype("float32")
            all_embs.append(pooled)

        return np.vstack(all_embs)

    def encode_passages(self, texts, max_len=256, batch_size=64):
        return self._encode(texts, max_len=max_len, batch_size=batch_size, is_query=False)

    def encode_queries(self, texts, max_len=256, batch_size=64):
        return self._encode(texts, max_len=max_len, batch_size=batch_size, is_query=True)
