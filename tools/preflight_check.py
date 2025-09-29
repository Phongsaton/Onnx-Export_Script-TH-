# tools/preflight_check.py
import os, sys, pickle, json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CSV = ROOT / "data" / "QA.csv"
PKL = ROOT / "outputs" / "corpus_embeds.pkl"
ONNX_DIR = ROOT / "onnx_path"
APP = ROOT / "server" / "app.py"

def fail(msg, code=1):
    print(f"[preflight:FAIL] {msg}")
    sys.exit(code)

def ok(msg):
    print(f"[preflight:OK] {msg}")

# 1) check critical files/dirs
if not APP.exists():
    fail(f"ไม่พบ server/app.py ที่ {APP}")

if not CSV.exists():
    fail(f"ไม่พบ CSV: {CSV}")

if not PKL.exists():
    fail(f"ไม่พบ index: {PKL}")

if not ONNX_DIR.exists():
    fail(f"ไม่พบ onnx_path: {ONNX_DIR}")

# 2) read CSV (try CSV_ENCODING env else try utf-8/cp874)
enc = os.getenv("CSV_ENCODING")
encodings = [enc] if enc else ["utf-8", "cp874"]
read_ok = False
for e in encodings:
    try:
        df = pd.read_csv(CSV, encoding=e)
        ok(f"CSV ok shape={df.shape} encoding='{e}'")
        read_ok = True
        break
    except Exception as ex:
        print(f"[preflight:warn] read CSV with encoding='{e}' failed: {ex}")

if not read_ok:
    fail("อ่าน CSV ไม่ได้ (ลองตั้ง CSV_ENCODING เป็น 'cp874' หรือ 'utf-8')", code=2)

# minimal cols check (ไม่บังคับชื่อคอลัมน์ตายตัว แค่มากกว่า 1 คอลัมน์)
if df.shape[1] < 2:
    fail("CSV มีจำนวนน้อยกว่าที่คาด (ต้องมีอย่างน้อย 2 คอลัมน์)")

# 3) check PKL content
with open(PKL, "rb") as f:
    obj = pickle.load(f)

if isinstance(obj, np.ndarray):
    X = obj
elif isinstance(obj, dict):
    if "embeds" in obj and isinstance(obj["embeds"], np.ndarray):
        X = obj["embeds"]
    elif "X" in obj and isinstance(obj["X"], np.ndarray):
        X = obj["X"]
    else:
        fail(f"{PKL} เป็น dict แต่ไม่มี key 'embeds' หรือ 'X'")
else:
    fail(f"{PKL} ไม่ใช่ numpy.ndarray หรือ dict ที่รองรับ")

if X.ndim != 2:
    fail(f"index shape ผิดปกติ: {X.shape} (ต้องเป็น 2 มิติ)")

ok(f"Index ok shape={X.shape} dtype={X.dtype}")

# 4) check onnx files
enc_onnx = ONNX_DIR / "encoder.onnx"
tok_json = ONNX_DIR / "tokenizer.json"
if not enc_onnx.exists():
    fail(f"ไม่พบ ONNX model: {enc_onnx}")
if not tok_json.exists():
    fail(f"ไม่พบ tokenizer.json: {tok_json}")

ok(f"ONNX ok: {enc_onnx.name}, tokenizer.json ok")

# 5) print guardrails env (review)
def getenv_float(k, d=None):
    v = os.getenv(k)
    if v is None: return d
    try: return float(v)
    except: return v

envs = {
    "GR_USE": os.getenv("GR_USE"),
    "GR_MIN_TOP1": getenv_float("GR_MIN_TOP1"),
    "GR_MIN_SCORE": getenv_float("GR_MIN_SCORE"),
    "GR_MIN_KW": getenv_float("GR_MIN_KW"),
    "GR_MIN_OVERLAP": getenv_float("GR_MIN_OVERLAP"),
    "GR_MIN_LEN": os.getenv("GR_MIN_LEN"),
    "GR_MIN_MARGIN": getenv_float("GR_MIN_MARGIN"),
    "CSV_ENCODING": os.getenv("CSV_ENCODING"),
}
print("[preflight] guardrails/env =", json.dumps(envs, ensure_ascii=False))

ok("ทุกอย่างพร้อมเริ่มเซิร์ฟเวอร์ ✅")
