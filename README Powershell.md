# README (PowerShell) — Retriever UI V.1.3

> คู่มือฉบับสั้นสำหรับรันบน Windows PowerShell

## 0) เปิด venv + เตรียมของ
```powershell
# เข้าโฟลเดอร์โปรเจกต์ก่อน
Set-Location "C:\path\to\project"

# เปิด virtualenv (3.12)
.\.venv312\Scripts\Activate.ps1

# ติดตั้ง dependency (ครั้งแรกเท่านั้น)
python -m pip install -r requirements.txt
```

> ถ้าเจอปัญหา execution policy:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
Unblock-File .\scripts\run-dev.ps1
```

## 1) สร้าง/อัปเดตดัชนีเวกเตอร์
```powershell
python -m src.build_corpus_index config.yaml
# ได้ไฟล์: outputs\corpus_embeds.pkl  (shape=(N,384))
```

## 2) รันแบบอัตโนมัติ (preflight + server)
```powershell
.\scripts\run-dev.ps1
```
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
สิ่งที่สคริปต์ทำ:
- ลองอ่าน `data/QA.csv` แบบ **UTF‑8** ถ้าไม่สำเร็จจะใช้ **cp874** อัตโนมัติ
- ตรวจ `outputs/corpus_embeds.pkl` ถ้าไม่ใช่ `numpy.ndarray` จะ normalize ให้เอง
- แสดงค่าตัวกรอง Guardrails ก่อนสตาร์ท
- เปิดเซิร์ฟเวอร์ที่ `http://127.0.0.1:8000`

## 3) ทดสอบ API (ตรง)
```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health" -Method Get | ConvertTo-Json -Depth 5

# ทดสอบค้นหา (ส่ง UTF‑8 bytes)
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

## 4) ตัวแปรแวดล้อม (Guardrails)
ค่าตั้งต้นที่ฝังในแอปอยู่แล้ว — สามารถ override ก่อนรันได้ เช่น:
```powershell
$env:GR_USE="1"
$env:GR_MIN_TOP1="0.80"
$env:GR_MIN_SCORE="0.78"
$env:GR_MIN_KW="0.02"
$env:GR_MIN_OVERLAP="0.15"
$env:GR_MIN_LEN="2"
$env:GR_MIN_LEN_CHARS="4"
$env:GR_MIN_MARGIN="0.02"
$env:CSV_ENCODING="cp874"  # บังคับ
.\scripts\run-dev.ps1
```

## 5) เคล็ดลับ/แก้ปัญหา
- ใช้ `python -m uvicorn` และ `python -m pip` เสมอ เพื่อลดปัญหา shebang ผูกกับ venv เก่า
- ถ้ากดค้นหาแล้วเงียบ ให้ดู log ฝั่ง server: ถ้า `guardrails:debug` แจ้ง *too_short / overlap ต่ำ* ให้ขยายประโยคคำค้น หรือคลายค่ากรอง
- ถ้า `corpus_embeds.pkl` ผิดฟอร์แมต สคริปต์จะ normalize ให้ หรือสร้างใหม่ด้วยข้อ 1) ข้างบน
- หาก Static 404: ตรวจโครงสร้าง `frontend/static/{css,js}` ตรงกับ `app.mount("/static", ...)`

