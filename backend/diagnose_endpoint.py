"""Safely test the configured Ultralytics deployment without the Flask frontend."""

from __future__ import annotations

import argparse
import mimetypes
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")


def main() -> int:
    parser = argparse.ArgumentParser(description="Send one local image to the configured Ultralytics endpoint.")
    parser.add_argument("image", type=Path, help="Path to a JPG, JPEG, PNG, or WEBP image")
    args = parser.parse_args()

    image_path = args.image
    if not image_path.is_file():
        print("Image file was not found.", file=sys.stderr)
        return 2

    api_key = os.getenv("ULTRALYTICS_API_KEY", "").strip()
    endpoint = os.getenv("ULTRALYTICS_ENDPOINT_URL", "").strip()
    if not api_key or not endpoint:
        print("Set ULTRALYTICS_API_KEY and ULTRALYTICS_ENDPOINT_URL in backend/.env.", file=sys.stderr)
        return 2

    parts = urlsplit(endpoint)
    if parts.scheme != "https" or not parts.hostname or parts.path.rstrip("/") != "/predict":
        print("ULTRALYTICS_ENDPOINT_URL must be the exact HTTPS URL ending in /predict.", file=sys.stderr)
        return 2

    content_type, _encoding = mimetypes.guess_type(image_path.name)
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        print("Use a JPG, JPEG, PNG, or WEBP image.", file=sys.stderr)
        return 2

    try:
        with image_path.open("rb") as image_file:
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                files={"file": (image_path.name, image_file, content_type)},
                data={"conf": "0.25", "iou": "0.50"},
                timeout=(5, 90),
                allow_redirects=False,
            )
    except requests.Timeout:
        print("Request timed out. Check cold-start time and deployment health.", file=sys.stderr)
        return 1
    except requests.RequestException as error:
        print(f"Network request failed ({type(error).__name__}).", file=sys.stderr)
        return 1
    except OSError:
        print("Could not read the selected image file.", file=sys.stderr)
        return 2

    print(f"HTTP {response.status_code}")
    if response.status_code != 200:
        print("Inference failed. Check the deployment URL, bound key, permissions, capacity, and deployment logs.")
        return 1

    try:
        payload = response.json()
    except ValueError:
        print("The endpoint returned a non-JSON success response.", file=sys.stderr)
        return 1

    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not images or not isinstance(images[0], dict):
        print("The endpoint response did not contain images[0].", file=sys.stderr)
        return 1
    results = images[0].get("results")
    if not isinstance(results, list):
        print("The endpoint response did not contain images[0].results[].", file=sys.stderr)
        return 1

    print(f"Predictions returned: {len(results)}")
    for result in results:
        if not isinstance(result, dict):
            continue
        name = result.get("name")
        confidence = result.get("confidence")
        box = result.get("box")
        if isinstance(name, str) and isinstance(confidence, (int, float)):
            safe_box = None
            if isinstance(box, dict):
                coordinates = [box.get(key) for key in ("x1", "y1", "x2", "y2")]
                if all(isinstance(value, (int, float)) for value in coordinates):
                    safe_box = coordinates
            print(f"{name}: {confidence:.4f}; box={safe_box}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
