import os, re, random, yaml
import numpy as np
import pandas as pd

def load_config(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def read_csv_robust(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp874", "windows-874", "tis-620", "iso-8859-11", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, engine="python", dtype=str, keep_default_na=False)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to read CSV with known encodings: {last_err}")

_ws = re.compile(r"\s+")
def clean_text(s: str) -> str:
    if s is None: return ""
    s = str(s).strip()
    s = _ws.sub(" ", s)
    return s

def set_seed(seed: int = 42):
    import torch
    import numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass

def pick_device(name: str = "auto") -> str:
    if name == "cpu": return "cpu"
    if name == "cuda": return "cuda"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
