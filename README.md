# NightWatch AI – Backend API & Detection Engine

FastAPI + OpenCV + PyTorch + Ultralytics YOLO11 + ByteTrack backend for real-time night-vision perimeter security.

## Setup & Run

```bash
copy .env.example .env
pip install -r requirements.txt
python main.py
```

- Server runs at `http://127.0.0.1:8000` (Swagger docs at `/docs`).
- On first startup, `yolo11n.pt` is automatically downloaded into `../models/` (or `models/`).
- Default local dev login (change in `.env`): `admin` / `nightwatch-admin`.
- **Turso Cloud Database (optional):** Set `TURSO_DATABASE_URL` (`libsql://...`) and `TURSO_AUTH_TOKEN` in `.env` or Render Environment Variables to persist zones, camera metadata, settings, and event logs in Turso instead of ephemeral local SQLite.
