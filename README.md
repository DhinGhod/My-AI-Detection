# Vinyo Daniel AI Recognition

A single-page photo recognition app. It sends a selected image to your deployed Ultralytics YOLO model and marks only detections whose returned class is `Vinyo Daniel`. A model match is not identity verification.

## Configure the deployment

The supplied dedicated endpoint's live OpenAPI document identifies the deployment as `exp-2-paris` and documents `POST /predict`. Use the full prediction URL, not just the host:

```dotenv
ULTRALYTICS_ENDPOINT_URL=https://predict-6b0cd43e6b815bf594fd4889-dproatj77a-od.a.run.app/predict
ULTRALYTICS_API_KEY=YOUR_NEW_BOUND_API_KEY
TARGET_CLASS=Vinyo Daniel
```

Set these values in `backend/.env`. The key must be active and authorized for this exact deployment. Keep it server-side; never put it in frontend files or commit `.env`. The file is ignored by Git. `backend/.env.example` contains placeholders. Optional variables include `ULTRALYTICS_TIMEOUT` (read timeout, seconds) and `PORT`.

The deployment's live documentation is at `https://predict-6b0cd43e6b815bf594fd4889-dproatj77a-od.a.run.app/docs`; the public `/health` endpoint can indicate service availability but does not validate API-key authorization.

## Run locally

From the project directory in PowerShell:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python app.py
```

After setting both environment values and restarting Flask, open <http://127.0.0.1:5000>.

## Deploy to Vercel

The repository root is the Vercel project root. Keep the **Root Directory** set to the repository root (not `backend`). Vercel uses `pyproject.toml` to load the existing Flask `app` from `backend/app.py`; `vercel.json` includes the frontend files in the function bundle and sets a 120-second maximum duration. The root `requirements.txt` installs the existing backend dependencies.

In the Vercel project settings, add these environment variables for each environment you deploy (Production, Preview, and Development as needed):

- `ULTRALYTICS_API_KEY` — active key authorized for the deployment; keep it server-side.
- `ULTRALYTICS_ENDPOINT_URL` — exact HTTPS prediction URL ending in `/predict`.
- `TARGET_CLASS` — optional; defaults to `Vinyo Daniel`.

Do not commit `backend/.env` or put the API key in frontend code. Redeploy after changing Vercel environment variables. Without the API key and endpoint URL, the website and `/api/health` still load, but image inference returns a clear configuration error until credentials are set.

After deployment, verify `/`, `/recognition.css`, `/recognition.js`, and `/api/health`. An image request is served by a Vercel Function and is subject to your plan's function duration and request-size limits; the app's local upload limit is 10 MB.

## Request and response

The browser prepares an orientation-corrected JPEG (maximum edge 1920 px) and sends it only to Flask as multipart field `image`. Flask validates the image signature and 10 MB limit, then sends multipart field `file`, `conf`, and `iou` to the exact endpoint URL with `Authorization: Bearer …`.

Ultralytics returns detections under `images[].results[]`. For object detection each result includes `name`, `confidence`, and `box` coordinates (`x1`, `y1`, `x2`, `y2`); image dimensions are in `images[].shape` as `[height, width]`. Flask filters for the configured class and returns a consistent JSON contract. Failures are not converted into “not found” results.

## Diagnose without the browser

With dependencies installed and the new key set in `backend/.env`, run from `backend`:

```powershell
python diagnose_endpoint.py C:\path\to\photo.jpg
```

This calls the deployed `/predict` endpoint directly and prints the HTTP status plus returned class names, confidences, and boxes. It does not print the API key or image content. It can verify a photo with Vinyo Daniel and one without him. Missing/invalid local files are checked before any request.

Interpret errors carefully: `401` means the key was rejected; `403` can reflect deployment access/permissions or key authorization, so check the deployment's bound key and access settings rather than assuming a typo; `404` points to the exact URL/path; `429` means capacity; `5xx` indicates a service-side failure. The diagnostic reports status without dumping upstream response bodies.

Official references: [Ultralytics inference API](https://docs.ultralytics.com/platform/deploy/inference), [dedicated endpoints](https://docs.ultralytics.com/platform/deploy/endpoints), and the deployment-specific `/docs` URL above.
