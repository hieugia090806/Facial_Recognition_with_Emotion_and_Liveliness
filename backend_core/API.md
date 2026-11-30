# Backend-Core HTTP API (contract for the web frontend)

Start the server from the repository root (the three models must be in `backend_core/weights/`):

```bash
pip install -r requirements.txt
python -m backend_core.api                 # http://127.0.0.1:8000, interactive docs at http://127.0.0.1:8000/docs
```

Then start the frontend (`cd frontend_gui/web && npm run dev`, http://localhost:5173). The API already allows
requests from the Vite dev server and preview ports (`api.cors_origins` in `configs/config.yaml`).

Images are sent as `multipart/form-data` files (JPEG, PNG or WebP, at most 10 MB). They are processed in
memory and never stored; only embeddings (`registry_data/embeddings/`) and check-ins
(`registry_data/attendance_log.csv`) are written.

## Endpoints

| Method | Path | Body | Use in the GUI |
|---|---|---|---|
| GET | `/api/health` | | models loaded, thresholds, number of enrolled people |
| GET | `/api/config` | | enrolment frames, smoothing window, cooldown, suggested frame interval (300 ms) |
| GET | `/api/emotions` | | the 7 classes with display name, description and icon (legend) |
| POST | `/api/stream/{session}/frame` | `image` | **live check-in screen**: one webcam frame every ~300 ms, smoothed decision, attendance |
| DELETE | `/api/stream/{session}` | | call when the camera stops |
| POST | `/api/verify` | `image` | single photo (Upload tab); no smoothing, no attendance |
| POST | `/api/enroll` | `name`, `images` (repeat 5 times) | registration wizard |
| GET | `/api/identities` | | People / admin page (ID, name, status, check-ins, last check-in) |
| DELETE | `/api/identities/{id}` | | remove or re-register a person |
| GET | `/api/attendance?date=YYYY-MM-DD&identity_id=0001&limit=200` | | History log page (newest first) |

## Response of `/api/verify` and `/api/stream/{session}/frame`

```jsonc
{
  "status": "VERIFIED",            // VERIFIED | NOT FOUND | SPOOF | NO FACE | CHECKING (stream only)
  "analysis": {                    // exactly the AnalysisResult type of frontend_gui/web/src/analysis.ts
    "kind": "face", "origin": "model",
    "face": { "bounds": { "x": 0.42, "y": 0.34, "width": 0.15, "height": 0.28 } },   // 0..1 of the original image
    "liveness": { "status": "live", "confidence": { "value": 0.97, "unit": "probability" } },
    "identity": { "status": "matched", "name": "Hieu", "similarity": { "value": 0.71, "unit": "cosine" } },
    "expression": { "label": "Happy", "confidence": { "value": 0.88, "unit": "probability" } }
  },
  "details": { "identity_id": "0001", "match_score": 0.71, "liveness_mean": 0.97, "emotion_icon": "😄", "frames": 7, "agree": 6 },  // stream; /api/verify gives liveness_score, match_threshold, emotion probabilities
  "check_in": { "logged": true, "timestamp": "2026-12-01T08:31:05+07:00", "identity_id": "0001", "name": "Hieu", "last_check_in": null },
  "image_size": { "width": 1280, "height": 720 }
}
```

Rules the backend already applies (the GUI must not re-decide):

* `SPOOF`: `identity` and `expression` are absent, so a spoofed face is never named.
* `NO FACE`: `analysis` is `{"kind": "no-face", "origin": "model"}`.
* `CHECKING` (stream only): fewer than `min_agree` of the last `window` frames agree yet; `liveness.status` is
  `inconclusive`. Keep showing the previous stable result.
* `check_in.logged` is `true` once per person per cooldown (30 min); `false` means "already checked in".
* Thresholds: liveness 0.7810 (validation ACER), recognition cosine 0.1973 (Youden's J on validation pairs).

## Minimal frontend adapter (TypeScript)

```ts
const API = "http://127.0.0.1:8000";
const session = crypto.randomUUID();

// call every ~300 ms while the webcam is on
async function sendFrame(video: HTMLVideoElement) {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext("2d")!.drawImage(video, 0, 0);            // unmirrored frame: bounds match the image
  const blob = await new Promise<Blob>((r) => canvas.toBlob((b) => r(b!), "image/jpeg", 0.85));
  const form = new FormData(); form.append("image", blob, "frame.jpg");
  const res = await fetch(`${API}/api/stream/${session}/frame`, { method: "POST", body: form });
  return res.json();            // .analysis is an AnalysisResult; .status and .check_in drive the banners
}

async function enroll(name: string, frames: Blob[]) {
  const form = new FormData(); form.append("name", name);
  frames.forEach((b, i) => form.append("images", b, `f${i}.jpg`));
  return (await fetch(`${API}/api/enroll`, { method: "POST", body: form })).json();
  // .status: REGISTERED | USER ALREADY EXISTS | ENROLL FAILED, .message explains why
}
```

Send one frame at a time (wait for the answer before sending the next) so frames never pile up on a slow CPU.
If the preview is mirrored with CSS, mirror the box (`x' = 1 - x - width`) when drawing it.

## Errors

| Code | Meaning |
|---|---|
| 400 | empty or unreadable image, wrong number of enrolment images, bad session id |
| 404 | identity not found (DELETE) |
| 413 | image larger than `api.max_image_mb` |
| 422 | missing field or invalid query value (for example a date that is not YYYY-MM-DD) |
