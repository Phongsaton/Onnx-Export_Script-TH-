# V.1.3

เวอร์ชันนี้ปรับให้ **ค้นหาภาษาไทยได้ดีขึ้น**, มี **Hybrid retrieval (Dense + TF‑IDF)** และเพิ่ม **Guardrails** กันผลลัพธ์มั่ว/ไม่เกี่ยวข้อง พร้อมสคริปต์ `scripts/run-dev.ps1` ที่ตรวจสภาพแวดล้อม (preflight) และสตาร์ทเซิร์ฟเวอร์ให้อัตโนมัติ

---

## สิ่งที่ต้องมี
- Windows 10/11 + PowerShell
- Python **3.12** (แนะนำ) หรือ 3.13 (มี venv 3.12 แยกในโปรเจกต์ชื่อ `.venv312`)
- ชุดข้อมูล Q&A: `data/QA.csv` (เข้ารหัส **cp874** เป็นค่า default ของไฟล์ตัวอย่าง)

> **แนะนำ:** ใช้ `python -m pip` และ `python -m uvicorn` เสมอ เพื่อลดปัญหา *launcher* หรือ shebang ชี้ไป venv เก่า

---

## โครงสร้างโปรเจกต์โดยย่อ
```
project/
├─ server/
│  └─ app.py                 # FastAPI + Hybrid + Guardrails + TF‑IDF
├─ frontend/
│  ├─ index.html             # UI หลัก
│  └─ static/
│     ├─ css/style.css       # สไตล์
│     └─ js/app.js           # หน้าเว็บเรียก /health และ /search
├─ data/QA.csv               # คลังคำถาม‑คำตอบ (ภาษาไทย)
├─ outputs/corpus_embeds.pkl # index ฝั่ง dense (vector) 384 dim
├─ outputs/e5-small-finetuned/  # โฟลเดอร์โมเดล (ถ้ามี)
├─ config.yaml               # ค่าตั้งต้นสำหรับ build index
├─ scripts/run-dev.ps1       # สคริปต์เตรียมสภาพแวดล้อม + run server
└─ requirements.txt
```

---

## วิธีรัน (แนะนำบน Windows/PowerShell/Terminal)

1) เปิด PowerShell ในโฟลเดอร์โปรเจกต์ แล้วเปิด venv 
.\.venv312\Scripts\Activate.ps1
หรือกดที่ scripts/run-dev.ps1

2) ติดตั้ง dependency (ครั้งแรกเท่านั้น):
python -m pip install -r requirements.txt

3) สร้าง/อัปเดตดัชนีเวกเตอร์ (ถ้าแก้ `data/QA.csv` ให้รันใหม่):

python -m src.build_corpus_index config.yaml

> เสร็จแล้วจะได้ `outputs/corpus_embeds.pkl (shape=(N, 384))`

4) รันสคริปต์รวม (preflight + server):

.\scripts\run-dev.ps1

กรณีรันสคริปต์ PowerShell ไม่ได้เพราะ “not digitally signed
วิธีที่ 1 : เปลี่ยน Execution Policy เฉพาะ Process (ชั่วคราว)
รันในหน้าต่างที่คุณใช้อยู่
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& ".\scripts\run-dev.ps1"

วิธีที่ 2 : Unblock ไฟล์สคริปต์ (ถาวรเฉพาะไฟล์นี้)
Unblock-File -Path ".\scripts\run-dev.ps1"
& ".\scripts\run-dev.ps1"

ถ้ายังติดเรื่องสิทธิ์ ลองแบบเรียกไฟล์โดยบังคับ Bypass:
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run-dev.ps1"

- สคริปต์จะ:
  - ตรวจ `data/QA.csv` (พยายามอ่าน UTF‑8 ก่อน ถ้าไม่ได้จะใช้ **cp874** อัตโนมัติ)
  - ตรวจ `outputs/corpus_embeds.pkl` ถ้า format ไม่ถูกจะ normalize เป็น `numpy.ndarray`
  - แสดงค่ากำแพงกรอง (Guardrails) ปัจจุบัน
  - สตาร์ทเซิร์ฟเวอร์ `uvicorn server.app:app --host 0.0.0.0 --port 8000`

5) เปิดเว็บ: <http://127.0.0.1:8000>

---

## การใช้งานหน้าเว็บ
- ช่อง “คำค้นหา” พิมพ์ภาษาไทย/อังกฤษได้
- `Top-K`, `α (Hybrid blend)`, `Min Score` ปรับจาก UI ได้
- เช็กสถานะเซิร์ฟเวอร์ในแถบด้านบน (จะโชว์ N, dim, vocab)
- ถ้าถูก Guardrails บล็อก (เช่น สั้นไป/ไม่เกี่ยว) จะไม่มีผลลัพธ์ แสดงข้อความเตือน

> ถ้าคำค้นสั้นมาก เช่น “po” ให้เสริมบริบท เช่น “บันทึก PO ไม่ได้ error”

---

## 🧱 Guardrails (ตัวกรอง)
ตั้งค่าได้ผ่าน **Environment variables**:
- `GR_USE=1` เปิดใช้งานตัวกรอง
- `GR_MIN_TOP1=0.80` คะแนนผลลัพธ์อันดับ 1 ต้อง ≥ ค่านี้
- `GR_MIN_SCORE=0.78` คะแนนผสม (dense/keyword/hybrid) ต้อง ≥ ค่านี้
- `GR_MIN_KW=0.02` สัดส่วน keyword overlap ขั้นต่ำ
- `GR_MIN_OVERLAP=0.15` สัดส่วนคำทับซ้อนระหว่าง query กับเอกสาร
- `GR_MIN_LEN=2` จำนวน token ขั้นต่ำ (เวอร์ชันนี้นับ token ภาษาไทยแบบง่าย)
- `GR_MIN_LEN_CHARS=4` จำนวนอักขระขั้นต่ำ (กันเคสสั้นเกิน)
- `GR_MIN_MARGIN=0.02` ส่วนต่างคะแนนระหว่างอันดับ 1 และ 2 ขั้นต่ำ
- `CSV_ENCODING` ถ้าต้องการบังคับ (เช่น `cp874`)

> ปรับให้เหมาะกับข้อมูลจริงได้ เช่น ถ้าบล็อกง่ายไป ลด `GR_MIN_*` ลง

---

## ทดสอบ API ตรง (PowerShell)
```powershell
# health
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get | ConvertTo-Json -Depth 5

# search (ส่งเป็น UTF‑8 byte array เพื่อกันปัญหา encoding)
$body = @{
  q = "บันทึก PO ไม่ได้"
  topk = 10
  hybrid = $true
  alpha = 0.9
  min_score = 0.0
  use_reranker = $false
  rerank_k = 10
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/search" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) |
  ConvertTo-Json -Depth 5
```

---

## แก้ปัญหาพบบ่อย
- **เปิดสคริปต์ไม่ได้ (execution policy)**  
  ใช้เฉพาะใน session นี้:  
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
  ```
  และ/หรือ `Unblock-File .\scripts\run-dev.ps1`

- **`corpus_embeds.pkl` ผิดฟอร์แมต / ไม่มี key `embeds`**  
  รัน `.\scripts\run-dev.ps1` สคริปต์จะ normalize ให้ หรือสร้างใหม่ด้วย `python -m src.build_corpus_index config.yaml`

- **อ่าน CSV ไม่ได้เพราะ encoding**  
  เปลี่ยนไฟล์เป็น UTF‑8 หรือกำหนด `CSV_ENCODING=cp874` ก่อนรันสคริปต์

- **ค้นหาแล้วได้คำตอบไม่เกี่ยวข้อง**  
  เพิ่มบริบทในคำค้น และ/หรือเพิ่มเกณฑ์ `GR_MIN_*`

- **Uvicorn/Pip เรียกผิด interpreter**  
  ใช้รูปแบบ `python -m uvicorn ...` และ `python -m pip ...` เสมอ

---

## มีอะไรใหม่ใน V.1.3
- Guardrails ปรับให้ละเอียดขึ้น (เพิ่ม `GR_MIN_LEN_CHARS`)
- สคริปต์ **preflight** ตรวจ CSV + normalize index อัตโนมัติ
- UI: ปรับสถานะมุมบนให้โชว์สรุป (`N/dim/vocab`) และ error guardrails
- Hybrid (Dense+TF‑IDF) เร็วขึ้นบนข้อมููลไทยชุดเล็ก‑กลาง
