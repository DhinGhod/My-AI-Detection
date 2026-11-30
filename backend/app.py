"""Vinyo Daniel AI Recognition System.

Flask serves the website and forwards images to a deployed Ultralytics model.
The private API key is read from the environment and is never sent to the browser.

Official request and response contract:
https://docs.ultralytics.com/platform/deploy/inference
https://docs.ultralytics.com/platform/deploy/endpoints
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

load_dotenv(Path(__file__).resolve().parent / ".env")

PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"
FRONTEND_DIR = PUBLIC_DIR if PUBLIC_DIR.exists() else (Path(__file__).resolve().parent.parent / "frontend")
DOCS_URL = "https://docs.ultralytics.com/platform/deploy/inference"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
TARGET_CLASS_DEFAULT = "Vinyo Daniel"
CLIENT_HEADER = "X-Vinyo-Client"

DETECTED_MESSAGE = "Vinyo Daniel detected successfully!"
NOT_DETECTED_IMAGE = "Vinyo Daniel was not detected in this image."

# Status text published by Ultralytics for the predict API.
UPSTREAM_HINTS = {
    400: "Ultralytics rejected the image or request. Check the image and model deployment.",
    401: "Ultralytics rejected the API key. Confirm it is active and bound to this deployment.",
    403: "Ultralytics forbade this request. Verify deployment access and that this key is authorized for this endpoint.",
    404: "The prediction route or deployment was not found. Check ULTRALYTICS_ENDPOINT_URL.",
    413: "The deployment rejected the image as too large.",
    422: "Ultralytics rejected the request format. Check the uploaded image and prediction parameters.",
    429: "The deployment is at capacity. Wait, then try again.",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vinyo")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + (1 * 1024 * 1024)
app.config["JSON_SORT_KEYS"] = False


def json_error(message: str, status: int, **extra):
    """Return a failure that can never be read as a successful detection."""
    body = {
        "ok": False,
        "detected": False,
        "count": 0,
        "detections": [],
        "error": message,
    }
    body.update(extra)
    response = jsonify(body)
    response.status_code = status
    return response


def env_value(name: str) -> str:
    return os.getenv(name, "").strip()


def is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    markers = (
        "your_api_key",
        "your-api-key",
        "your_bound_api_key",
        "your_deployment_url",
        "your_deployment_host",
        "changeme",
        "placeholder",
        "example.com",
    )
    return any(marker in lowered for marker in markers)


def normalize_predict_url(url: str) -> str:
    cleaned = url.strip().strip("'\"")
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    parts = urlsplit(cleaned)
    hostname = parts.hostname or ""
    if hostname.endswith(".a.run.app") and not hostname.startswith("predict-"):
        hostname = "predict-" + hostname
    path = parts.path.rstrip("/")
    if path.endswith("/docs"):
        path = path[:-5]
    if not path.endswith("/predict"):
        path = path + "/predict"
    return f"https://{hostname}{path}"


def deployment_settings() -> tuple[str, str, str | None]:
    """Return (api_key, predict_url, error_message)."""
    api_key = env_value("ULTRALYTICS_API_KEY").strip("'\"")
    raw_predict_url = env_value("ULTRALYTICS_ENDPOINT_URL").strip("'\"")
    missing = []
    if is_placeholder(api_key):
        missing.append("ULTRALYTICS_API_KEY")
    if is_placeholder(raw_predict_url):
        missing.append("ULTRALYTICS_ENDPOINT_URL")
    if missing:
        return "", "", (
            "Ultralytics is not configured. Set "
            + " and ".join(missing)
            + " in project environment variables, then redeploy."
        )

    predict_url = normalize_predict_url(raw_predict_url)
    parts = urlsplit(predict_url)
    if not parts.hostname or not parts.path.endswith("/predict"):
        return "", "", (
            "ULTRALYTICS_ENDPOINT_URL must be a valid HTTPS URL (e.g. https://<deployment-host>/predict)."
        )

    return api_key, predict_url, None


def endpoint_host() -> str | None:
    parts = urlsplit(normalize_predict_url(env_value("ULTRALYTICS_ENDPOINT_URL")))
    if not parts.hostname:
        return None
    return parts.hostname


def request_timeout() -> float:
    raw = env_value("ULTRALYTICS_TIMEOUT") or "90"
    try:
        value = float(raw)
    except ValueError:
        value = 90.0
    return min(max(value, 5.0), 300.0)


def target_class() -> str:
    return env_value("TARGET_CLASS") or TARGET_CLASS_DEFAULT


def normalize_label(value: str) -> str:
    cleaned = value.replace("_", " ").replace("-", " ").lower()
    return " ".join(cleaned.split())


def clean_text(value: object, limit: int = 40) -> str:
    if not isinstance(value, str):
        return ""
    printable = "".join(ch for ch in value if ch.isprintable())
    return " ".join(printable.split())[:limit]


def as_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def clamp_unit(raw: object, default: float, low: float, high: float) -> float:
    number = as_float(raw)
    if number is None:
        number = default
    return min(max(number, low), high)


def sniff_image(data: bytes) -> tuple[str, str] | None:
    """Accept only JPEG, PNG, and WEBP by file signature, not by the filename."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "image.jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "image.png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "image.webp"
    return None


def box_to_pixels(box: object, width: float | None, height: float | None):
    """Convert a documented detect box to pixel x1,y1,x2,y2.

    The predict API returns box.x1, box.y1, box.x2, box.y2. With the default
    normalize=false those values are pixels. With normalize=true they are 0–1.
    """
    if not isinstance(box, dict):
        return None
    x1 = as_float(box.get("x1"))
    y1 = as_float(box.get("y1"))
    x2 = as_float(box.get("x2"))
    y2 = as_float(box.get("y2"))
    if None in (x1, y1, x2, y2):
        return None

    normalized = max(x1, y1, x2, y2) <= 1.0
    if normalized:
        if not width or not height:
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            if right <= left or bottom <= top:
                return None
            return left, top, right, bottom, True
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height

    left, right = min(x1, x2), max(x1, x2)
    top, bottom = min(y1, y2), max(y1, y2)
    if right - left < 1 or bottom - top < 1:
        return None
    return left, top, right, bottom, False


def parse_prediction(payload: object, threshold: float) -> dict:
    """Turn the documented predict JSON into the website's detection result.

    A detection counts only when it has a bounding box, a confidence at or
    above the threshold, and the configured class name. Nothing is invented
    when the list is empty.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
        return {"error": "The Ultralytics endpoint returned an unexpected response."}

    images = payload["images"]
    if not images:
        return {"error": "The Ultralytics endpoint returned no image result."}

    image = images[0]
    if not isinstance(image, dict) or not isinstance(image.get("results"), list):
        return {"error": "The Ultralytics response did not include a results list."}

    shape = image.get("shape") if isinstance(image.get("shape"), list) else []
    height = as_float(shape[0]) if len(shape) >= 2 else None
    width = as_float(shape[1]) if len(shape) >= 2 else None

    target = normalize_label(target_class())
    matched = []
    ignored_names = []
    invalid = 0
    any_normalized = False

    for item in image["results"]:
        if not isinstance(item, dict):
            invalid += 1
            continue
        parsed_box = box_to_pixels(item.get("box"), width, height)
        confidence = as_float(item.get("confidence"))
        name = clean_text(item.get("name"))
        if parsed_box is None or confidence is None:
            invalid += 1
            continue
        if confidence < threshold:
            continue
        left, top, right, bottom, was_normalized = parsed_box
        any_normalized = any_normalized or was_normalized
        if not name or normalize_label(name) != target:
            if name:
                ignored_names.append(name)
            else:
                invalid += 1
            continue
        class_id = item.get("class")
        try:
            class_id = int(class_id)
        except (TypeError, ValueError):
            class_id = None
        matched.append(
            {
                "class_id": class_id,
                "name": name,
                "confidence": round(confidence, 5),
                "box": {
                    "x1": round(left, 2),
                    "y1": round(top, 2),
                    "x2": round(right, 2),
                    "y2": round(bottom, 2),
                },
            }
        )

    matched.sort(key=lambda row: row["confidence"], reverse=True)
    speed_raw = image.get("speed") if isinstance(image.get("speed"), dict) else {}
    speed = {}
    for key in ("preprocess", "inference", "postprocess"):
        value = as_float(speed_raw.get(key))
        if value is not None:
            speed[key] = round(value, 2)
    processing_ms = round(sum(speed.values()), 2) if speed else None

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    task = clean_text(metadata.get("task"), 32) or None

    detected = len(matched) > 0
    message = DETECTED_MESSAGE if detected else NOT_DETECTED_IMAGE
    detail = None
    if not detected and ignored_names:
        unique = []
        for label in ignored_names:
            if label not in unique:
                unique.append(label)
        detail = "Other labels were not counted: " + ", ".join(unique[:5]) + "."
    elif not detected and invalid and not image["results"]:
        detail = None
    elif not detected and invalid and not ignored_names and image["results"]:
        detail = (
            "The endpoint returned predictions without usable bounding boxes, "
            "so nothing was counted as a detection."
        )
    if task and task != "detect" and not detected:
        extra = f"The deployment task is '{task}'. This site only counts detection boxes."
        detail = f"{detail} {extra}" if detail else extra

    return {
        "ok": True,
        "detected": detected,
        "message": message,
        "detail": detail,
        "count": len(matched),
        "detections": matched,
        "width": int(width) if width else None,
        "height": int(height) if height else None,
        "normalized": any_normalized and not (width and height),
        "speed_ms": speed or None,
        "processing_ms": processing_ms,
        "task": task,
        "threshold": threshold,
    }


def call_ultralytics(image_bytes: bytes, filename: str, mime: str, confidence: float, iou: float):
    api_key, predict_url, config_error = deployment_settings()
    if config_error:
        return json_error(config_error, 503, configured=False, docs=DOCS_URL)

    started = time.perf_counter()
    try:
        response = requests.post(
            predict_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "VinyoDanielAI/1.0",
            },
            files={"file": (filename, image_bytes, mime)},
            data={
                "conf": f"{confidence:.2f}",
                "iou": f"{iou:.2f}",
            },
            timeout=(10, request_timeout()),
            allow_redirects=False,
        )
    except requests.Timeout:
        log.warning("Ultralytics request timed out")
        return json_error(
            "The Ultralytics deployment did not respond in time. If this is the first request, the endpoint may be waking up. Try again or raise ULTRALYTICS_TIMEOUT.",
            504,
        )
    except requests.ConnectionError:
        log.warning("Ultralytics connection failed")
        return json_error(
            "Could not connect to the Ultralytics endpoint. Check ULTRALYTICS_ENDPOINT_URL and your network.",
            502,
        )
    except requests.RequestException as error:
        log.warning("Ultralytics request failed type=%s", type(error).__name__)
        return json_error("The request to the Ultralytics endpoint failed.", 502)

    elapsed_ms = round((time.perf_counter() - started) * 1000)
    if response.is_redirect or response.status_code in {301, 302, 303, 307, 308}:
        return json_error(
            "The endpoint returned a redirect. Set ULTRALYTICS_ENDPOINT_URL to the exact HTTPS prediction URL from the deployment docs.",
            502,
        )
    if response.status_code != 200:
        hint = UPSTREAM_HINTS.get(response.status_code)
        if hint is None and response.status_code >= 500:
            hint = "Ultralytics returned a server error. Check deployment status and logs, then retry."
        elif hint is None:
            hint = "The Ultralytics endpoint returned an unexpected HTTP status."
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                hint += f" Retry after {retry_after} seconds."
        log.info("upstream status=%s elapsed_ms=%s", response.status_code, elapsed_ms)
        client_status = (
            response.status_code
            if response.status_code in {400, 401, 403, 404, 413, 422, 429}
            else 502
        )
        return json_error(
            hint,
            client_status,
            upstream_status=response.status_code,
            elapsed_ms=elapsed_ms,
        )

    try:
        payload = response.json()
    except ValueError:
        return json_error("The Ultralytics endpoint did not return JSON.", 502, elapsed_ms=elapsed_ms)

    parsed = parse_prediction(payload, confidence)
    if parsed.get("error"):
        return json_error(parsed["error"], 502, elapsed_ms=elapsed_ms)

    parsed["elapsed_ms"] = elapsed_ms
    parsed["configured"] = True
    log.info(
        "inference status=200 detections=%s elapsed_ms=%s bytes=%s",
        parsed["count"],
        elapsed_ms,
        len(image_bytes),
    )
    return jsonify(parsed)


def read_upload():
    upload = request.files.get("image")
    if upload is None:
        return None, json_error("Choose an image before analyzing it.", 400)

    data = upload.stream.read(MAX_IMAGE_BYTES + 1)
    if not data:
        return None, json_error("The uploaded file is empty.", 400)
    if len(data) > MAX_IMAGE_BYTES:
        return None, json_error("The image is larger than 10 MB.", 413)

    sniffed = sniff_image(data)
    if sniffed is None:
        return None, json_error("Use a JPG, JPEG, PNG, or WEBP image.", 400)
    return (data, sniffed[0], sniffed[1]), None


def detect_upload():
    if request.headers.get(CLIENT_HEADER) != "1":
        return json_error("This endpoint only accepts requests from the Vinyo Daniel AI website.", 403)

    payload, error = read_upload()
    if error is not None:
        return error
    data, mime, filename = payload
    confidence = clamp_unit(request.form.get("conf"), 0.50, 0.01, 1.0)
    iou = clamp_unit(request.form.get("iou"), 0.50, 0.0, 0.95)
    return call_ultralytics(data, filename, mime, confidence, iou)


@app.after_request
def add_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    _key, _url, config_error = deployment_settings()
    configured = config_error is None
    return jsonify(
        {
            "ok": True,
            "status": "ok",
            "service": "vinyo-daniel-ai",
            "deployment_configured": configured,
            "endpoint_host": endpoint_host(),
            "target_class": target_class(),
            "max_upload_mb": MAX_IMAGE_BYTES // (1024 * 1024),
            "message": (
                "Endpoint URL and API key are configured. Authorization is checked when a prediction is requested."
                if configured
                else config_error
            ),
            "docs": DOCS_URL,
        }
    )


@app.post("/api/detect")
def detect():
    return detect_upload()


@app.get("/")
@app.get("/index.html")
def index():
    html_name = "index.html" if (FRONTEND_DIR / "index.html").exists() else "recognition.html"
    return send_from_directory(FRONTEND_DIR, html_name)


@app.get("/recognition.css")
def styles():
    return send_from_directory(FRONTEND_DIR, "recognition.css")


@app.get("/recognition.js")
def scripts():
    return send_from_directory(FRONTEND_DIR, "recognition.js")


@app.errorhandler(413)
def too_large(_error):
    return json_error("The image is larger than 10 MB.", 413)


@app.errorhandler(404)
def not_found(_error):
    return json_error("Not found.", 404)


@app.errorhandler(HTTPException)
def http_exception(error):
    status = error.code or 500
    message = "The request could not be completed."
    if status == 413:
        message = "The image is larger than 10 MB."
    elif status == 404:
        message = "Not found."
    return json_error(message, status)


@app.errorhandler(Exception)
def unexpected_exception(error):
    if isinstance(error, HTTPException):
        return http_exception(error)
    log.error("Unhandled server error type=%s", type(error).__name__)
    return json_error("The recognition server encountered an unexpected error.", 500)


if __name__ == "__main__":
    port = int(env_value("PORT") or "5000")
    _key, _url, config_error = deployment_settings()
    print(f"Vinyo Daniel AI is running at http://127.0.0.1:{port}")
    if config_error:
        print(config_error)
    app.run(host="127.0.0.1", port=port, debug=env_value("FLASK_DEBUG") == "1")
