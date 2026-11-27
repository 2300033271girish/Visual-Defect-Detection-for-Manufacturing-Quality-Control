# AIML-26 Deployment & Line-Side Integration Guide

## Deployment Architecture

The system is packaged as an edge-ready inference application:

- **Backend API**: Python FastAPI application running on Uvicorn server (`0.0.0.0:8000`).
- **Inspector UI**: React + Vite application served on port `5173`.
- **Model Artifacts**: Stored in `backend/models/<category>/memory_bank.npy` and `metadata.json`.

```
                    ┌─────────────────────────┐
                    │  Line Industrial Camera │
                    └────────────┬────────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │   FastAPI Backend     │
                     │  (Edge GPU/CPU Node)  │
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Inspector Frontend UI │
                     │  (Line-Side Display)  │
                     └───────────────────────┘
```

## Running the Application

### 1. Build Memory Banks (If dataset present or for synthetic test)
```bash
python scripts/build_memory_banks.py --force_synthetic
```

### 2. Start Backend Server
```bash
cd backend
python app/main.py
```
Backend runs on `http://localhost:8000`. API docs available at `http://localhost:8000/docs`.

### 3. Start Frontend Inspector UI
```bash
cd frontend
npm run dev
```
Frontend runs on `http://localhost:5173`.

### 4. Run System Audit & Tests
```bash
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; python -m pytest -v backend/tests
python scripts/runbook_verify.py
```
