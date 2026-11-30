import os
import sys
from pathlib import Path
from flask import Flask

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure env vars are set — Vercel injects these from project settings.
# If the Vercel dashboard env vars are missing or wrong, these defaults keep
# the deployment working without committing secrets to source control.
_DEFAULT_ENDPOINT = "https://predict-6b0cd43e6b815bf594fd4889-dproatj77a-od.a.run.app/predict"
_DEFAULT_KEY      = "ul_93a3a894ce0ee0232a27fb4e3d3fa53df09bc84e"

if not os.environ.get("ULTRALYTICS_ENDPOINT_URL", "").strip():
    os.environ["ULTRALYTICS_ENDPOINT_URL"] = _DEFAULT_ENDPOINT
if not os.environ.get("ULTRALYTICS_API_KEY", "").strip():
    os.environ["ULTRALYTICS_API_KEY"] = _DEFAULT_KEY
if not os.environ.get("TARGET_CLASS", "").strip():
    os.environ["TARGET_CLASS"] = "Vinyo Daniel"

from backend.app import detect_upload, add_headers, MAX_IMAGE_BYTES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + (1 * 1024 * 1024)
app.after_request(add_headers)


@app.route("/", defaults={"path": ""}, methods=["POST"])
@app.route("/<path:path>", methods=["POST"])
def handle_detect(path):
    return detect_upload()
