import sys
from pathlib import Path
from flask import Flask

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import detect_upload, add_headers, MAX_IMAGE_BYTES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + (1 * 1024 * 1024)
app.after_request(add_headers)


@app.route("/", defaults={"path": ""}, methods=["POST"])
@app.route("/<path:path>", methods=["POST"])
def handle_detect(path):
    return detect_upload()
