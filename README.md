# Splatt

**Turn a phone video of a job site into a 3D scene you can search and check for safety hazards.**

Upload a walkthrough video. Splatt reconstructs the space as a 3D Gaussian splat, uses Gemini to find and locate the objects and activity in it, and lets you ask questions like *"where is the forklift near the exit?"* or *"what safety risks are on this site?"*, answered against real construction-safety guidance.

Hackathon project; won a $1K prize. [Devpost write-up →](https://devpost.com/software/splatt-72dxb8)

## How it works

```
video upload
   ├─► Gaussian splatting (nerfstudio Splatfacto, COLMAP camera poses)
   │      → 3D scene + camera path over time  → .ply for the 3D viewer
   └─► Gemini 2.5 Flash on sampled frames
          → objects, activities, positions relative to the camera
                    │
   camera pose + object-relative-to-camera = world position of each object
                    │
   Supabase (video groups, descriptors) + Gemini embeddings
                    │
   ├─► semantic scene queries      POST /api/query
   └─► safety review (RAG)         POST /analyze-safety
          LangChain + FAISS over a construction-safety manual
          → flags issues like pedestrian/forklift proximity or missing PPE
```

## Features
- **3D reconstruction** of the scene from ordinary phone video, viewable in the browser.
- **Object localization**: combines splat camera poses with Gemini's per-frame detections to place objects in world coordinates and track them over time.
- **Natural-language search** across one video or a group of videos.
- **Safety hazard detection**: retrieval-augmented answers grounded in a construction-safety PDF, not just the model's opinion.
- **Path and object maps**: camera path and object overlays, alongside the 3D splat view.

## Stack

| Layer | Tech |
|---|---|
| Frontend | Next.js, React, Tailwind, shadcn/ui |
| API | FastAPI (background tasks for long video jobs) |
| 3D | nerfstudio Splatfacto, COLMAP, `.ply` export (`backend/Nerf4Dgsplat.py`) |
| AI | Gemini 2.5 Flash (vision + reasoning), Gemini embeddings, LangChain |
| Data | Supabase, FAISS |

## Running locally

**Backend** (Python 3.10+; a CUDA GPU is needed for splat training):

```sh
cd backend
pip install -r requirements.txt          # plus nerfstudio for reconstruction
cat > .env <<'EOF'
GOOGLE_API_KEY=...
SUPABASE_URL=...
SUPABASE_KEY=...
EOF
uvicorn main:app --reload --port 8000
```

**Frontend:**

```sh
cd frontend
npm install
BACKEND_URL=http://localhost:8000 \
NEXT_PUBLIC_SUPABASE_URL=... NEXT_PUBLIC_SUPABASE_KEY=... \
npm run dev                              # http://localhost:3000
```

## Team

Built by [@IanCou](https://github.com/IanCou), [@Chrovo](https://github.com/Chrovo), [@Darksharkthe1st](https://github.com/Darksharkthe1st), [@beabravedude](https://github.com/beabravedude) and [@innovateshah](https://github.com/innovateshah).
