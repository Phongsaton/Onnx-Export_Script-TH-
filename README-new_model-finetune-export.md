# README — ใช้โมเดลใหม่, Fine-tune, และ Export ONNX

> สำหรับโปรเจกต์ 1.3.x (FastAPI + ONNX Retriever)  
> เอกสารนี้โฟกัส **3 ขั้นตอนหลัก**: 1) เปลี่ยน/เลือกโมเดลใหม่ 2) เทรนฟายน์จูน 3) Export เป็น ONNX  
> **หลังจากนั้นอย่าลืม re-encode คอร์ปัส** ให้ตรงกับโมเดลใหม่ก่อนรันเซิร์ฟเวอร์

---

## 0) เตรียมสภาพแวดล้อม

รันใน venv เดิมของโปรเจกต์คุณ แล้วติดตั้งเครื่องมือเสริมสำหรับเทรนและเอ็กซ์พอร์ต ONNX:

```powershell
python -m pip install -U accelerate optimum[onnxruntime]
```

> โปรเจกต์นี้มี `torch`, `transformers`, `sentence-transformers`, `onnxruntime` อยู่แล้ว  
> บรรทัดด้านบนเป็นแพ็กเกจเสริมสำหรับการฝึกและการ export เป็น ONNX

---

## 1) เลือกโมเดล & ตั้งค่า `config.yaml`

ปรับไฟล์ `config.yaml` ของคุณให้ชี้ไปยังโมเดลฐานที่ต้องการ และโฟลเดอร์ผลลัพธ์หลังฟายน์จูน เช่น:

```yaml
model:
  base_name: intfloat/multilingual-e5-base     # โมเดลฐาน (แนะนำสำหรับไทย/หลายภาษา)
  output_dir: outputs/models/e5-multilingual-ft

data:
  csv: data/QA.csv
  col_question: "คำถาม"
  col_answer: "คำตอบ"

train:
  epochs: 2
  batch_size: 32
  lr: 2e-5
  warmup_ratio: 0.1
  max_len: 256

encode:
  max_len: 256
  batch_size: 64

eval:
  top_k: [1, 3, 5, 10]
```

> ต้องการเริ่มด้วยโมเดลอื่น ให้เปลี่ยน `model.base_name` (เช่น `paraphrase-multilingual-mpnet-base-v2` เป็นต้น)

---

## 2) Fine-tune โมเดล (E5-style)

ใช้สคริปต์ฝึกในโปรเจกต์: `src/train_e5_smart.py`  
สคริปต์นี้รองรับ MultipleNegatives/Triplet, mining hard negatives และจัดการ prefix `query:` / `passage:` ให้

```powershell
python -m src.train_e5_smart ^
  --config config.yaml ^
  --loss mnrl ^
  --epochs 2 ^
  --batch_size 32 ^
  --lr 2e-5
```
> บน PowerShell สามารถใช้ backtick (`` ` ``) หรือเครื่องหมาย `^` สำหรับขึ้นบรรทัดใหม่ได้ตามถนัด  
> ถ้าไม่มี GPU ให้ลด `--batch_size` หรือย้ายไปเทรนบนเครื่องที่มี GPU แล้วคัดลอกโฟลเดอร์โมเดลกลับมา

โมเดลที่ฝึกเสร็จจะถูกบันทึกไว้ที่ `model.output_dir` (เช่น `outputs/models/e5-multilingual-ft`).

---

## 3) Re-encode คอร์ปัส (สร้างดัชนีเวกเตอร์ให้ตรงกับโมเดลใหม่)

**ขั้นตอนนี้จำเป็นทุกครั้ง** ที่เปลี่ยนหรือฟายน์จูนโมเดล เพื่อให้ฝั่งดัชนีสอดคล้องกับมิติของโมเดลใหม่:

```powershell
python -m src.build_corpus_index config.yaml
```

- ระบุใน `config.yaml` ให้ **ชี้โมเดลใหม่** (เช่น `outputs/models/e5-multilingual-ft`)
- จะได้ไฟล์ `outputs/corpus_embeds.pkl` (ชนิด `np.ndarray(float32)` รูปร่าง `(N, D)`) สำหรับ backend

> หากคุณใช้สาย `encode_and_eval.py` ในโปรเจกต์ จะได้ `index/answers.npy` + meta;  
> แต่สำหรับ backend ที่รอ `.pkl` อยู่แล้ว ให้ใช้ `build_corpus_index` ตามตัวอย่างข้างบนจะตรงที่สุด

---

## 4) Export โมเดลเป็น ONNX (สำหรับ OnnxRuntime ในเซิร์ฟเวอร์)

ใช้สคริปต์ในโปรเจกต์: `src/export_onnx.py` (ดูแล mean-pooling + L2-normalize และชนิดอินพุต `int64` ให้เรียบร้อย)

```powershell
python -m src.export_onnx ^
  --config config.yaml ^
  --out_dir onnx_path ^
  --out onnx_path/encoder.onnx ^
  --opset 17
```

**ผลลัพธ์ในโฟลเดอร์ `onnx_path/` ควรมีอย่างน้อย:**
- `encoder.onnx` (หรือ `model.onnx` ตามที่กำหนดใน `--out`)
- `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`

> แนะนำ `opset >= 17`  
> หากต้องการลดขนาด/เพิ่มความเร็ว CPU และสคริปต์รองรับ สามารถเพิ่มตัวเลือกควอนไทซ์ภายหลังได้

---

## 5) ชี้ backend ให้ใช้ชุดใหม่ แล้วรัน

หากคุณแพตช์ `server/app.py` ให้รับ ENV แล้ว (แนะนำ):
```python
ONNX_DIR  = os.getenv("ONNX_DIR",  str(ROOT_DIR / "onnx_path"))
CORPUS_PKL = os.getenv("INDEX_PKL", str(ROOT_DIR / "outputs" / "corpus_embeds.pkl"))
```

ตั้งค่า ENV ให้ชี้ไปยังโฟลเดอร์ ONNX และไฟล์ดัชนีชุดใหม่ แล้วรันเซิร์ฟเวอร์:

```powershell
$env:ONNX_DIR  = "C:\path\to\onnx_path"
$env:INDEX_PKL = "C:\path\to\outputs\corpus_embeds.pkl"

.\scriptsun-dev.ps1
```

ตรวจสุขภาพระบบ:
```powershell
curl http://127.0.0.1:8000/health
# ค่า dim ต้องตรงกับมิติโมเดล (เช่น 768 สำหรับ e5-base) และ N เท่าจำนวนแถวใน QA.csv
```

---

## 6) เช็กลิสต์ & แก้ปัญหาที่พบบ่อย

- ✅ **ต้องทำสองอย่างให้ “เข้าคู่” กันเสมอ**  
  (1) Re-encode คอร์ปัสด้วยโมเดลนั้น ๆ → `outputs/corpus_embeds.pkl`  
  (2) Export โมเดลเดียวกันเป็น ONNX → `onnx_path/`  
  หากใช้โมเดลคนละตัวระหว่างสองขั้นตอน จะเกิด shape mismatch / คะแนนเพี้ยน

- ⚠️ **มิติไม่ตรง (384 / 768 / 1024)**  
  มักเกิดจาก re-encode ด้วยโมเดล A แต่ฝั่ง ONNX เป็นโมเดล B → ชี้ `INDEX_PKL` และ `ONNX_DIR` ให้เป็นโมเดลเดียวกัน

- ⚠️ **โฟลเดอร์ ONNX ไม่มีไฟล์ tokenizer/config**  
  ต้องมีไฟล์ `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `config.json` อยู่ในโฟลเดอร์เดียวกับ `.onnx`

- 💡 **CPU ล้วน**  
  พิจารณา export + quantize (ถ้าสคริปต์รองรับ) เพื่อให้วิ่งไวขึ้นโดยความแม่นยำลดลงน้อยมากในงาน retrieval ทั่วไป

---

## สรุปสั้นที่สุด (One-pass)

1) ปรับ `config.yaml` ให้ชี้โมเดลใหม่  
2) `train_e5_smart.py` → ฟายน์จูน (ทางเลือก)  
3) `build_corpus_index` → re-encode คอร์ปัส → ได้ `outputs/corpus_embeds.pkl`  
4) `export_onnx.py` → สร้าง `onnx_path/encoder.onnx` (+ tokenizer)  
5) ตั้ง `ONNX_DIR` และ `INDEX_PKL` แล้วรันเซิร์ฟเวอร์ → ตรวจ `/health`
