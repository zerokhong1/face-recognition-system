# Face Recognition System

> **AI VIET NAM – AIO2025** | Project: Face Recognition System

Real-time face recognition pipeline:  
**SCRFD** (detection) → **Face Alignment** → **ArcFace** (embedding) → **FAISS** (matching)

---

## Architecture

```
Camera (PyQt6 GUI)
    │  WebSocket (JPEG frames)
    ▼
FastAPI Backend
    ├── FaceDetector  (SCRFD via insightface)
    ├── FaceRecognizer (ArcFace + Similarity Transform alignment)
    ├── FeatureMatcher (FAISS IndexFlatIP, cosine similarity)
    └── Database       (SQLite attendance log)
         │  REST API
         ▼
React Dashboard (Vite)
    ├── Dashboard   – real-time stats + recent attendance
    ├── Attendance  – searchable attendance history
    ├── Unknowns    – faces below similarity threshold
    └── Settings    – enroll / delete identities
```

---

## Quick Start

### 1. Backend

```bash
cd backend
pip install -r requirements.txt
python main.py
# API available at http://localhost:8000
# Docs at        http://localhost:8000/docs
```

Environment variables (optional):

| Variable | Default | Description |
|---|---|---|
| `MODEL_PACK` | `buffalo_sc` | insightface model pack (`buffalo_sc` / `buffalo_l`) |
| `SIM_THRESHOLD` | `0.4` | Cosine similarity threshold |
| `FACE_DB_DIR` | `data/face_db` | FAISS index directory |
| `SQL_DB` | `data/attendance.db` | SQLite path |

### 2. Desktop GUI

```bash
cd gui
pip install -r requirements.txt
python main.py
```

> Requires the backend to be running first.

### 3. Web Dashboard

```bash
cd dashboard
npm install
npm run dev
# Open http://localhost:3000
```

### 4. Docker (backend + dashboard)

```bash
docker compose up --build
```

---

## Enrolling Faces

**From the GUI:** click *Enroll from Camera* or *Enroll from File*  
**From the Dashboard:** go to Settings → Enroll New Face  
**Batch enroll from a folder:**

```bash
# Create faces/<Name>/<img>.jpg structure, then:
python scripts/enroll_batch.py --data faces/ --db data/face_db
```

---

## Dataset Preparation (SCRFD training)

Download [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) and convert to YOLO format:

```bash
python scripts/convert_widerface.py --root WIDERFACE --out dataset --copy-images
```

Upload to Roboflow for training:

```bash
pip install roboflow
roboflow login
roboflow import -w <WORKSPACE_ID> -p <PROJECT_ID> dataset/
```

---

## Pipeline Details

### Face Detection (SCRFD)
- Input: `C×H×W` BGR image  
- Output: bounding boxes `(x1,y1,x2,y2)` + 5-point keypoints  
- Model: SCRFD via [insightface](https://github.com/deepinsight/insightface)

### Face Alignment
- Similarity Transform mapping detected landmarks → canonical 112×112 template  
- `M = argmin Σ ‖M·pᵢ − pᵢ*‖²`

### Feature Extraction (ArcFace)
- Input: aligned 112×112 face  
- Output: L2-normalized embedding `f ∈ ℝᵈ`  
- Loss: Additive Angular Margin — `L = −(1/N) Σ log [exp(s·cos(θᵧ+m)) / (exp(s·cos(θᵧ+m)) + Σⱼ≠ᵧ exp(s·cosθⱼ))]`

### Feature Matching (FAISS)
- Cosine similarity: `sim(f, fᵢ) = f·fᵢ / (‖f‖·‖fᵢ‖)`  
- Nearest-neighbour search with threshold τ  
- `i* = argmax sim(f, fᵢ)` ; if `sim < τ` → "unknown"

---

## Project Structure

```
face-recognition-system/
├── backend/
│   ├── main.py             # FastAPI app (REST + WebSocket)
│   ├── face_detector.py    # SCRFD wrapper
│   ├── face_recognizer.py  # ArcFace + alignment
│   ├── feature_matcher.py  # FAISS vector store
│   ├── database.py         # SQLite attendance DB
│   └── requirements.txt
├── gui/
│   ├── main.py             # PyQt6 desktop app
│   └── requirements.txt
├── dashboard/              # React (Vite) web dashboard
│   └── src/components/
│       ├── Dashboard.jsx
│       ├── Attendance.jsx
│       ├── Unknowns.jsx
│       └── Settings.jsx
├── scripts/
│   ├── convert_widerface.py   # WIDER FACE → YOLO
│   └── enroll_batch.py        # Batch face enrollment
├── docker-compose.yml
└── README.md
```

---

## References

- [insightface](https://github.com/deepinsight/insightface) — SCRFD + ArcFace
- [FAISS](https://github.com/facebookresearch/faiss) — similarity search
- [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) — face detection benchmark
- [ArcFace paper](https://arxiv.org/abs/1801.07698)
- [SCRFD paper](https://arxiv.org/abs/2105.04714)
