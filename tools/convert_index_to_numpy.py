# tools/convert_index_to_numpy.py
import sys, os, pickle, numpy as np

CAND_KEYS = ("embeds", "X", "E", "arr", "array", "vectors", "data", "embeddings")

def pick_array(obj):
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, dict):
        for k in CAND_KEYS:
            v = obj.get(k)
            if isinstance(v, np.ndarray) and v.ndim == 2:
                return v
        for v in obj.values():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                return v
        for k in CAND_KEYS:
            v = obj.get(k)
            if isinstance(v, (list, tuple)):
                arr = np.asarray(v)
                if arr.ndim == 2:
                    return arr
    if isinstance(obj, (list, tuple)):
        arr = np.asarray(obj)
        if arr.ndim == 2:
            return arr
    return None

def main():
    if len(sys.argv) < 2:
        print("Usage: python tools/convert_index_to_numpy.py <path_to_pkl> [out_path]")
        sys.exit(1)

    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) >= 3 else in_path

    if not os.path.exists(in_path):
        print(f"[ERROR] not found: {in_path}")
        sys.exit(1)

    with open(in_path, "rb") as f:
        obj = pickle.load(f)

    arr = pick_array(obj)
    if arr is None:
        print("[ERROR] cannot find 2D embeddings array inside the object.")
        sys.exit(2)

    arr = np.asarray(arr)
    if arr.ndim != 2:
        print(f"[ERROR] array ndim must be 2, got {arr.ndim}")
        sys.exit(3)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)

    with open(out_path, "wb") as f:
        pickle.dump(arr, f)

    npy_path = os.path.splitext(out_path)[0] + ".npy"
    np.save(npy_path, arr)

    print(f"[OK] wrote: {out_path} as pickled np.ndarray shape={arr.shape} dtype={arr.dtype}")
    print(f"[OK] wrote: {npy_path}")

if __name__ == "__main__":
    main()
