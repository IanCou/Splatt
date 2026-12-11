# Splatt: technical details

[← Back to README](../README.md)

## Pipeline

```
video upload  (FastAPI, background task)
   ├─► GPU worker over SSH: Nerf4Dgsplat.py
   │      nerfstudio Splatfacto + COLMAP camera poses
   │      → baked_splat.ply + transforms.json (camera path over time)
   └─► Gemini 2.5 Flash on sampled frames
          → objects, activities, positions relative to the camera
                    │
   camera pose + object-relative-to-camera = world position of each object
                    │
   Supabase (video groups, descriptors) + Gemini embeddings (pgvector)
                    │
   ├─► semantic scene queries      POST /api/query
   └─► safety review (RAG)         POST /analyze-safety
          LangChain + FAISS over backend/construction_safety.pdf
          → flags issues like pedestrian/forklift proximity or missing PPE
```

## Stack

| Layer | Tech |
|---|---|
| Frontend | Next.js, React, Tailwind, shadcn/ui |
| API | FastAPI (background tasks for long video jobs) |
| 3D | nerfstudio Splatfacto, COLMAP, `.ply` export, run on a remote GPU worker via SSH (paramiko) |
| AI | Gemini 2.5 Flash (vision + reasoning), Gemini embeddings, LangChain |
| Data | Supabase (storage, tables, pgvector search), FAISS for the safety manual |

## Repo layout

| Path | What it is |
|---|---|
| `frontend/` | Next.js app: upload, 3D viewer, path/object maps, query UI |
| `backend/main.py` | FastAPI app and all endpoints |
| `backend/app/services/worker_service.py` | Sends a video to the GPU worker, runs reconstruction, pulls results back |
| `backend/Nerf4Dgsplat.py`, `server/Nerf4Dgsplat.py` | Reconstruction script (COLMAP + Splatfacto + `.ply` bake); the worker runs its own copy |
| `backend/video_descriptor*.py`, `backend/llm_service.py` | Gemini frame analysis and object localization |
| `backend/construction_safety.py`, `backend/faiss_index/` | Safety RAG over the construction-safety PDF |
| `old/` | Earlier prototype, unused |

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/process-video-filebin` | Start reconstruction from a Filebin URL (worker downloads directly; fastest) |
| POST | `/process-video` | Start reconstruction from an uploaded file (sent to the worker over SFTP) |
| GET | `/tasks/{task_id}` | Status and progress of a reconstruction job |
| GET | `/results/{task_id}/{filename}` | Fetch a result file (`.ply`, `transforms.json`) |
| GET | `/api/videos/groups` | List video groups with their descriptors |
| POST | `/api/videos/groups` | Upload a video, run Gemini analysis, store descriptors |
| POST | `/api/query` | Natural-language query over scene descriptors |
| POST | `/analyze-safety` | Safety hazard review (RAG) |
| POST | `/video`, `/process` | Single-video / single-image Gemini analysis |

## Running locally

### Backend

Python 3.10+.

```sh
cd backend
pip install -r requirements.txt
cat > .env <<'ENV'
GOOGLE_API_KEY=...
SUPABASE_URL=...
SUPABASE_KEY=...
SUPABASE_STORAGE_BUCKET=videos      # optional, default "videos"

# GPU worker for splat reconstruction
WORKER_HOST=...
WORKER_USER=root
WORKER_PORT=22
WORKER_KEY_PATH=/path/to/id_rsa
WORKER_PROJECT_DIR=/workspace
ENV
uvicorn main:app --reload --port 8000
```

Semantic search expects a `video_frame_descriptions` table and a `match_video_frame_descriptions` pgvector function in your Supabase project.

### GPU worker

Reconstruction runs on a separate CUDA machine reached over SSH. It needs nerfstudio and COLMAP installed (the backend calls `/opt/miniforge3/envs/nerf/bin/python`), and `Nerf4Dgsplat.py` in `WORKER_PROJECT_DIR`. Everything except reconstruction works without a worker.

### Frontend

```sh
cd frontend
npm install
BACKEND_URL=http://localhost:8000 \
NEXT_PUBLIC_SUPABASE_URL=... NEXT_PUBLIC_SUPABASE_KEY=... \
npm run dev                              # http://localhost:3000
```
