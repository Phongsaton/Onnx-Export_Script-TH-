# check_env.py
# -*- coding: utf-8 -*-
import sys, os, inspect, platform, importlib, traceback
from pathlib import Path
from typing import Optional

try:
    # Py3.8+: ใช้ importlib.metadata เพื่ออ่านเวอร์ชันแพ็กเกจ
    from importlib.metadata import version, PackageNotFoundError
except Exception:
    version = None
    PackageNotFoundError = Exception  # type: ignore

PKGS = [
    # (dist_name on pip, import_name)
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("sentence-transformers", "sentence_transformers"),
    ("tokenizers", "tokenizers"),
    ("datasets", "datasets"),
    ("huggingface-hub", "huggingface_hub"),
    ("numpy", "numpy"),
    ("protobuf", "google.protobuf"),
]

SHADOW_NAMES = {"onnx", "transformers", "torch", "tokenizers"}

def get_dist_version(dist: str) -> Optional[str]:
    if version is None:
        return None
    try:
        return version(dist)
    except PackageNotFoundError:
        return None
    except Exception:
        return None

def import_info(import_name: str):
    try:
        m = importlib.import_module(import_name)
        path = Path(inspect.getfile(m)).parent
        return True, path, None
    except Exception as e:
        return False, None, e

def print_header():
    print("="*72)
    print("[ENV]")
    print(f"Python: {sys.version.split()[0]}  |  exe: {sys.executable}")
    print(f"Platform: {platform.platform()}")
    venv = (sys.prefix != getattr(sys, "base_prefix", sys.prefix))
    print(f"Virtualenv: {venv}  |  cwd: {Path.cwd()}")
    print("="*72)

def check_shadowing():
    print("\n[SHADOWING CHECK]  (ตรวจชื่อโฟลเดอร์/ไฟล์ที่อาจชนชื่อแพ็กเกจ)")
    any_shadow = False
    for name in SHADOW_NAMES:
        for p in [Path.cwd()] + list(Path.cwd().parents)[:2]:
            cand_dir = p / name
            cand_py  = p / f"{name}.py"
            if cand_dir.exists() or cand_py.exists():
                any_shadow = True
                print(f" ! พบ {cand_dir if cand_dir.exists() else cand_py}  -> อาจชนชื่อแพ็กเกจ '{name}'")
    if not any_shadow:
        print(" - ไม่พบการชนชื่อแพ็กเกจใน cwd/parent ใกล้เคียง")

def check_vc_runtime_hint():
    print("\n[WINDOWS VC++ RUNTIME HINT]")
    if os.name == "nt":
        print(" - ถ้า import onnx ล้มเหลวแบบ DLL load failed ให้ติดตั้ง:")
        print("   Microsoft Visual C++ Redistributable 2015–2022 (x64)")
    else:
        print(" - ข้าม (ไม่ใช่ Windows)")

def check_packages():
    print("\n[PACKAGES]")
    for dist_name, import_name in PKGS:
        dist_ver = get_dist_version(dist_name)
        ok, path, err = import_info(import_name)
        status = "OK" if ok else "FAIL"
        print(f"- {dist_name:<20} import {import_name:<22} : {status}  "
              f"{'(ver='+str(dist_ver)+')' if dist_ver else '(not installed?)'}")
        if ok:
            print(f"    path: {path}")
            if import_name == "torch":
                try:
                    import torch
                    print(f"    torch.__version__={torch.__version__}  cuda_available={torch.cuda.is_available()}")
                except Exception:
                    pass
            if import_name == "onnx":
                # ทดสอบส่วน onnx_cpp2py_export ด้วย
                try:
                    from onnx.onnx_cpp2py_export import ONNX_ML  # noqa
                    print("    onnx_cpp2py_export: OK")
                except Exception as e:
                    print("    onnx_cpp2py_export: FAIL ->", type(e).__name__, str(e)[:200])
        else:
            if err is not None:
                msg = str(err)
                if "DLL load failed" in msg:
                    print("    เหตุผล: DLL load failed -> มักขาด VC++ Redistributable หรือ PATH/AntiVirus ขวาง")
                elif "No module named" in msg:
                    print("    เหตุผล: ไม่มีโมดูลนี้ใน env ปัจจุบัน")
                else:
                    print("    เหตุผล:", msg[:300])
    print()

def quick_repro_hints():
    print("[FIX HINTS]")
    print(" - เปิด PowerShell ใหม่ แล้วรันด้วย Python 3.12 ชัดเจน:  py -3.12 ...")
    print(" - ติดตั้ง onnx ที่มีไบนารีสำหรับ Win+Py3.12:")
    print("     py -3.12 -m pip install --only-binary=:all: \"onnx==1.16.2\" \"protobuf<5,>=3.20.2\"")
    print(" - หลีกเลี่ยงการใช้ชื่อโฟลเดอร์ 'onnx' หรือ 'transformers' ในโปรเจกต์")
    print(" - ถ้าจะ export ใหญ่ >2GB ให้เปิด external weights ในสคริปต์ export (use_external_format=True)")

if __name__ == "__main__":
    print_header()
    check_shadowing()
    check_vc_runtime_hint()
    check_packages()
    quick_repro_hints()