# Environment & Requirements — V.1.3

## Stack โดยสรุป
- **Backend**: FastAPI (Uvicorn), Python 3.12
- **Retrieval**: Hybrid = Dense (Sentence Embedding 384‑d) + TF‑IDF (Scikit‑learn)
- **Embeddings**: ใช้ไฟล์เวกเตอร์จาก `outputs/corpus_embeds.pkl` (numpy.ndarray: shape=(N,384))
- **Guardrails**: กรองคำค้น/ผลลัพธ์ด้วยเกณฑ์หลายตัว เพื่อกันคำตอบมั่ว/ไม่เกี่ยว
- **Frontend**: Static HTML/JS/CSS ใน `frontend/`

## Dependencies (หลัก)
- fastapi, uvicorn, numpy, scikit-learn, pandas
- onnxruntime (สำหรับใช้ ONNX encoder เมื่อ encode ใหม่)
- huggingface-hub / sentence-transformers (เฉพาะขั้นตอน build index ถ้าต้องโหลดโมเดล)
> ติดตั้งผ่าน `requirements.txt`

## โครงสร้างไดเรกทอรี (สำคัญ)
```
server/app.py                 # เสิร์ฟ /, /health, /search + Guardrails + Hybrid
frontend/index.html           # UI
frontend/static/css/style.css # CSS
frontend/static/js/app.js     # JS
data/QA.csv                   # คลัง Q&A (ตัวอย่าง cp874)
outputs/corpus_embeds.pkl     # อาเรย์เวกเตอร์ (float32) ขนาด (N,384)
config.yaml                   # ค่า model/save/ทางลัดตอน build
scripts/run-dev.ps1           # preflight (CSV/Index/ENV) + run server
```

## รูปแบบข้อมูล
### `data/QA.csv`
ต้องมีอย่างน้อยคอลัมน์: `module,question,answer`  
สามารถมีฟิลด์เสริม (`id`, `source`, …) ได้ไม่จำกัด  
คำแนะนำสำหรับภาษาไทย: บันทึกเป็น **cp874** (เข้ากับ Excel บน Windows) หรือ UTF‑8 (ถ้าเลือก UTF‑8 ให้เซ็ต `CSV_ENCODING=utf-8` หรือปรับสคริปต์)

### `outputs/corpus_embeds.pkl`
- เป็น **`numpy.ndarray` แบบ pickled** (`float32`, shape=(N,384))
- ถ้าไฟล์เดิมเป็น `dict` (เช่น `{"embeds": np.array(...)}`) สคริปต์ `run-dev.ps1` จะ **normalize** ให้เป็น ndarray อัตโนมัติ

### `config.yaml` (ใช้ตอน build index)
ตัวอย่างค่า:
```yaml
csv: data/QA.csv
model: outputs/e5-small-finetuned
save_to: outputs/corpus_embeds.pkl
concat_q_and_a: true  # รวม question + answer เพื่อ encode ให้ได้บริบทมากขึ้น
```

## ตัวแปรแวดล้อม (Environment Variables)
| ชื่อ | ค่าเริ่มต้น | ความหมาย |
|---|---:|---|
| `GR_USE` | `1` | เปิด/ปิด Guardrails |
| `GR_MIN_TOP1` | `0.80` | คะแนนผลลัพธ์อันดับ 1 ขั้นต่ำ |
| `GR_MIN_SCORE` | `0.78` | คะแนนผสม (hybrid) ขั้นต่ำ |
| `GR_MIN_KW` | `0.02` | สัดส่วน keyword overlap ขั้นต่ำ |
| `GR_MIN_OVERLAP` | `0.15` | สัดส่วนคำทับซ้อนขั้นต่ำ |
| `GR_MIN_LEN` | `2` | จำนวนโทเค็นขั้นต่ำ |
| `GR_MIN_LEN_CHARS` | `4` | จำนวนอักขระขั้นต่ำ |
| `GR_MIN_MARGIN` | `0.02` | ส่วนต่างคะแนนอันดับ 1 กับ 2 ขั้นต่ำ |
| `CSV_ENCODING` | _(ว่าง)_ | บังคับ encoding ตอนอ่าน CSV (`utf-8`, `cp874`, …) |

> **หมายเหตุ:** ค่าเหล่านี้มี default ภายในแอปแล้ว ไม่จำเป็นต้องตั้งทุกครั้ง ยกเว้นต้องการ override

## Health & API
- `GET /health` → `{ok, N, dim, vocab}`
- `POST /search` body:
```json
{
  "q": "ข้อความค้นหา",
  "topk": 10,
  "hybrid": true,
  "alpha": 0.9,
  "min_score": 0.0,
  "use_reranker": false,
  "rerank_k": 10
}
```
คำตอบ: `items` เป็นอาร์เรย์ของ `{rank, score, cos, kw, module, question, answer}` และ `guardrail` บอกสถานะการกรอง

## สิ่งที่เปลี่ยนใน V.1.3
- Guardrails เข้มขึ้น/ปรับละเอียด (เพิ่ม `GR_MIN_LEN_CHARS`)
- สคริปต์ preflight: ตรวจ CSV + normalize index (dict → ndarray) อัตโนมัติ
- Frontend ปรับสถานะด้านบน (N/dim/vocab) และโชว์ guardrail message ถ้ามี
- ปรับ tokenizer TF‑IDF สำหรับไทย (ตัดคำเบื้องต้น) ให้ vocab กะทัดรัดขึ้น

## ประสิทธิภาพ & ขอบเขต
- เหมาะกับชุด Q&A หลักสิบ–หลักพันเรคคอร์ด
- ถ้าขยายใหญ่มาก แนะนำพิจารณา FAISS/Annoy/HNSW หรือบริการภายนอก
