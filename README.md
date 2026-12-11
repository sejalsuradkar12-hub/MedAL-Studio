# MedAL Studio — Adaptive Multi-Strategy Active Learning Platform for Medical Image Annotation

**MedAL Studio** is an end-to-end, research-oriented medical imaging annotation platform implementing the active learning framework proposed in *"Active Learning Based Framework for Reducing Annotation Cost in Large Medical Imaging Datasets"* ([IEEE.pdf](docs/IEEE.pdf)).

It integrates **PyTorch** transfer learning, **MONAI** preprocessing, **pydicom** de-identification, **FAISS** Core-Set diversity search, **Query-by-Committee** disagreement modeling, and **Hybrid Multi-Strategy Acquisition** directly with a **Doctor Verification Workspace**, **PostgreSQL** provenance tracking, **React Three Fiber** 3D visualization, and **Recharts** experimental analytics.

> **Research Scope Notice:** MedAL Studio is a research and annotation tool, not an independently validated clinical diagnostic system. AI predictions remain explicitly marked as provisional/unverified until reviewed by a qualified medical expert.

---

## Core Architecture & Implemented Features

1. **Multi-Strategy Active Learning Engine (`ml_engine/`)**
   - **Uncertainty Sampling:** Least Confidence ($1 - \max P$), Margin Sampling ($1 - (p_1 - p_2)$), Normalized Shannon Entropy ($-\sum p \log p / \log C$), and optional Monte Carlo Dropout BALD uncertainty.
   - **Diversity Sampling:** Penultimate layer embedding extraction + FAISS L2/Cosine **Core-Set / K-Center Greedy** selection with batch-aware distance updates to prevent redundant selections.
   - **Query-by-Committee (QBC):** Diverse 3-model committee ensembles evaluated with **Vote Entropy** and **KL / Jensen-Shannon Divergence** from consensus.
   - **Hybrid Acquisition:** $H(x) = \alpha U(x) + \beta D(x) + \gamma Q(x)$ (default $\alpha=0.40, \beta=0.30, \gamma=0.30$, $\alpha+\beta+\gamma=1$) using percentile-rank normalization, class-imbalance awareness, duplicate/verified exclusion, and human-readable selection rationales.
   - **Modular Extensions:** Experimental Adaptive Hybrid Weight Scheduler, Grad-CAM gradient-weighted region proposals, Semi-Supervised confidence pseudo-labeling (`pseudo_label`), FAISS k-NN graph label propagation (`propagated_unverified`), and Multi-Annotator conflict tracking.

2. **Leakage-Safe Medical Data Pipeline**
   - Supports PNG, JPG, JPEG, ZIP archives (folder-based labels or `manifest.csv`), and DICOM (`.dcm`) with PHI tag stripping.
   - SHA-256 exact deduplication and 64-bit dHash perceptual near-duplicate rejection.
   - Patient-level `GroupShuffleSplit` (when pseudonymized patient IDs exist) or stratified splitting into `train_pool`, `val`, and untouched `test`.
   - Initial 20% seed pool and active learning queries sample strictly from `train_pool`.

3. **Clinical Annotation Workspace & Role-Based Access**
   - Roles: **Admin / Researcher**, **Doctor / Annotator**, **Research Viewer** (PBKDF2/bcrypt + JWT + Audit Logs).
   - Interactive radiology viewport with Zoom, Pan, Brightness, Contrast, Invert, Reset, Grad-CAM heatmap overlay, ROI proposals, keyboard shortcuts (`1-9`, `A`, `Enter`, `R`, `←/→`), and measured annotation timing.

4. **Research Analytics & Cost Evaluation (INR)**
   - Compares **Random**, **Uncertainty**, **Diversity**, **QBC**, **Hybrid**, and **Hybrid Ablation Studies** on identical initial seed subsets and held-out test splits.
   - Tracks Accuracy, Precision, Recall, Macro F1, Class-wise F1, AUROC, Sensitivity, Specificity, Balanced Accuracy, Confusion Matrix, and Expected Calibration Error (ECE).
   - Transparent INR Annotation Cost Calculator distinguishing measured annotation/compute seconds from assumed manual baseline rates.

---

## Quick Start (Local Development on Windows / Linux)

### Prerequisites
- Python 3.12 (`d:\Sayalis Project\.venv` already prepared)
- Node.js 20+ / 24+
- PostgreSQL 13+ (or Docker Desktop)

### 1. Environment Configuration
```bash
cp .env.example .env
```

### 2. Initialize & Start Local PostgreSQL (port 5433)
Run in PowerShell:
```powershell
$PgBin = "C:\Program Files\PostgreSQL\13\bin"
& "$PgBin\postgres.exe" -D "d:\Sayalis Project\.pgdata" -p 5433
```
*(Or run `powershell -ExecutionPolicy Bypass -File scripts/setup_local_pg.ps1`)*

Apply database migrations:
```powershell
cd backend
..\.venv\Scripts\alembic.exe upgrade head
```

### 3. Start Backend API (FastAPI)
```powershell
cd backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload
```
API docs available at `http://localhost:8000/docs`.

### 4. Start Frontend (React + Vite)
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173`.

### 5. Docker Compose (PostgreSQL 16 + Redis + Celery Worker + FastAPI + Nginx Frontend)
```bash
docker compose up --build
```

---

## Default Demo Accounts (Seeded when `SEED_DEMO_USERS=true`)

| Role | Email | Password |
| :--- | :--- | :--- |
| **Admin / Researcher** | `admin@medalstudio.org` | `Admin@123` |
| **Doctor (Radiologist)** | `doctor@medalstudio.org` | `Doctor@123` |
| **Doctor (Pathologist)** | `pathologist@medalstudio.org` | `Doctor@123` |
| **Research Viewer** | `viewer@medalstudio.org` | `Viewer@123` |

---

## Running Tests

### Backend & ML / Active Learning Test Suite
```powershell
cd backend
..\.venv\Scripts\pytest.exe tests -v
```

### Frontend Production Build Check
```powershell
cd frontend
npm run build
```

---

## Further Documentation
- [Research Methodology & IEEE.pdf Alignment](docs/RESEARCH_METHODOLOGY.md)
- [Dataset Ingestion & DICOM Guide](docs/DATASET_GUIDE.md)
- [Running Comparative Experiments & Ablations](docs/EXPERIMENTS_GUIDE.md)
- [REST API Reference](docs/API_DOCUMENTATION.md)
## 📚 IEEE Research Publication

Our research paper, **"Active Learning Based Framework for Reducing Annotation Cost in Large Medical Imaging Datasets,"** has been published in the IEEE Xplore Digital Library.

- **Publisher:** IEEE
- **Publication Platform:** IEEE Xplore
- **Research Domain:** Artificial Intelligence, Machine Learning, Medical Imaging
- **Research Focus:** Reducing manual annotation costs using Active Learning techniques.

🔗 **IEEE Xplore Conference Proceedings:**  
https://ieeexplore.ieee.org/xpl/conhome/11741401/proceeding

This research explores Active Learning approaches to minimize annotation requirements and improve the efficiency of machine learning workflows for large-scale medical imaging datasets.
