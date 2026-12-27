
"""
Flask app: upload an image or video, get a REAL/FAKE prediction,
and download a PDF report for a cybercrime complaint.
"""

import os
import uuid
import hashlib
import datetime
import time

import numpy as np
import cv2
import tensorflow as tf

from flask import Flask, request, render_template, send_file, url_for
from werkzeug.utils import secure_filename

from preprocess import extract_faces_from_frame
from report import build_report


UPLOAD_FOLDER = "static/uploads"
REPORT_FOLDER = "static/reports"

ALLOWED_EXT = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}
IMAGE_EXT = {"png", "jpg", "jpeg"}
MODEL_PATH = "models/deepfake_cnn.keras"

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

_model = None
RESULTS = {}


def log_time(message, seconds):
    print(f"[TIMING] {message}: {seconds:.3f} seconds", flush=True)


def get_model():
    """Load the model once and reuse it while the process runs."""
    global _model

    if _model is None:
        start = time.perf_counter()

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model at {MODEL_PATH}. Run train.py first."
            )

        _model = tf.keras.models.load_model(MODEL_PATH)

        log_time("Model loading", time.perf_counter() - start)

    return _model


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT
    )


def sha256_of(path):
    """Calculate the SHA-256 hash of the uploaded file."""
    start = time.perf_counter()

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    log_time("SHA-256 hashing", time.perf_counter() - start)

    return h.hexdigest()


def make_preview(src_path, out_path, is_video):
    """Create a small JPG preview of an image or video."""
    start = time.perf_counter()

    if is_video:
        cap = cv2.VideoCapture(src_path)

        try:
            ok, frame = cap.read()
        finally:
            cap.release()

        if not ok:
            log_time("Preview generation", time.perf_counter() - start)
            return False

    else:
        frame = cv2.imread(src_path)

        if frame is None:
            log_time("Preview generation", time.perf_counter() - start)
            return False

    h, w = frame.shape[:2]
    scale = min(1.0, 640 / max(h, w))

    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    success = cv2.imwrite(out_path, frame)

    log_time("Preview generation", time.perf_counter() - start)

    return success


def predict_image(path):
    """Detect faces in an image and classify them."""
    total_start = time.perf_counter()

    start = time.perf_counter()
    frame = cv2.imread(path)
    log_time("Image reading", time.perf_counter() - start)

    if frame is None:
        return None, "Could not read this image file."

    start = time.perf_counter()
    faces = extract_faces_from_frame(frame)
    log_time("Face detection and preprocessing", time.perf_counter() - start)

    if not faces:
        log_time("Total image prediction", time.perf_counter() - total_start)
        return None, "No face detected in image."

    result, error = score_faces(faces)

    log_time("Total image prediction", time.perf_counter() - total_start)

    return result, error


def predict_video(path, frame_stride=15, max_frames=30):
    """Sample video frames, detect faces, and classify them."""
    total_start = time.perf_counter()

    cap = cv2.VideoCapture(path)
    faces = []
    idx = 0

    if not cap.isOpened():
        return None, "Could not open this video file."

    start = time.perf_counter()

    try:
        while cap.isOpened() and len(faces) < max_frames:
            ret, frame = cap.read()

            if not ret:
                break

            if idx % frame_stride == 0:
                faces.extend(extract_faces_from_frame(frame))

            idx += 1
    finally:
        cap.release()

    log_time("Video reading and face detection", time.perf_counter() - start)

    if not faces:
        log_time("Total video prediction", time.perf_counter() - total_start)
        return None, "No face detected in video."

    # Respect the configured maximum number of analyzed faces.
    faces = faces[:max_frames]

    result, error = score_faces(faces)

    log_time("Total video prediction", time.perf_counter() - total_start)

    return result, error


def score_faces(faces):
    """Run CNN inference on a batch of detected faces."""
    start = time.perf_counter()

    model = get_model()
    model_ready = time.perf_counter()

    batch = np.stack(faces).astype("float32")
    batch_ready = time.perf_counter()

    # Direct inference avoids model.predict() data-adapter overhead
    # for small batches. The model's training preprocessing is unchanged.
    predictions = model(batch, training=False)

    # Convert TensorFlow output to a NumPy array.
    preds = np.asarray(predictions).reshape(-1)

    inference_done = time.perf_counter()

    if len(preds) != len(faces):
        raise ValueError(
            "The model must return one prediction per face. "
            f"Received {len(preds)} predictions for {len(faces)} faces."
        )

    avg_fake_prob = float(np.mean(preds))
    label = "FAKE" if avg_fake_prob >= 0.5 else "REAL"

    log_time("Model loading/retrieval", model_ready - start)
    log_time("Batch preparation", batch_ready - model_ready)
    log_time("CNN inference", inference_done - batch_ready)
    print(f"[TIMING] Faces analyzed: {len(faces)}", flush=True)

    return {
        "label": label,
        "fake_probability": round(avg_fake_prob * 100, 2),
        "faces_analyzed": len(faces),
    }, None


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, report_id, info = None, None, None, None

    if request.method == "POST":
        request_start = time.perf_counter()

        file = request.files.get("file")

        if file is None or file.filename == "":
            error = "No file selected."

        elif not allowed_file(file.filename):
            error = "Unsupported file type."

        else:
            ext = file.filename.rsplit(".", 1)[1].lower()
            safe_name = secure_filename(file.filename)

            if not safe_name or "." not in safe_name:
                safe_name = f"upload.{ext}"

            new_id = uuid.uuid4().hex[:10].upper()
            path = os.path.join(
                UPLOAD_FOLDER,
                f"{new_id}_{safe_name}"
            )

            start = time.perf_counter()
            file.save(path)
            log_time("Upload file saving", time.perf_counter() - start)

            is_video = ext not in IMAGE_EXT

            try:
                result, error = (
                    predict_video(path)
                    if is_video
                    else predict_image(path)
                )

            except FileNotFoundError as e:
                result, error = None, str(e)

            except Exception as e:
                app.logger.exception("Analysis failed")
                result, error = None, (
                    f"Analysis failed: {type(e).__name__}. "
                    "Check the server terminal for details."
                )

            if result:
                report_id = new_id

                preview_name = f"{new_id}_preview.jpg"
                preview_path = os.path.join(
                    UPLOAD_FOLDER,
                    preview_name
                )

                has_preview = make_preview(
                    path, preview_path, is_video
                )

                sha = sha256_of(path)

                RESULTS[new_id] = {
                    "report_id": new_id,
                    "created": datetime.datetime.now(),
                    "filename": safe_name,
                    "file_type": "Video" if is_video else "Image",
                    "size_bytes": os.path.getsize(path),
                    "sha256": sha,
                    "label": result["label"],
                    "fake_probability": result["fake_probability"],
                    "faces_analyzed": result["faces_analyzed"],
                    "preview_path": (
                        preview_path if has_preview else None
                    ),
                }

                info = {
                    "filename": safe_name,
                    "sha_short": sha[:16],
                    "preview_url": (
                        url_for(
                            "static",
                            filename=f"uploads/{preview_name}"
                        )
                        if has_preview
                        else None
                    ),
                }

        log_time(
            "Total POST request processing",
            time.perf_counter() - request_start
        )

    return render_template(
        "index.html",
        result=result,
        error=error,
        report_id=report_id,
        info=info
    )


@app.route("/report/<report_id>", methods=["POST"])
def download_report(report_id):
    data = RESULTS.get(report_id)

    if data is None:
        return (
            "This report is no longer available. "
            "Please run the analysis again.",
            404
        )

    complainant = {
        key: request.form.get(key, "").strip()[:2000]
        for key in ("name", "contact", "platform", "description")
    }

    out_path = os.path.abspath(
        os.path.join(
            REPORT_FOLDER,
            f"Deepfake_Report_{report_id}.pdf"
        )
    )

    build_report(out_path, data, complainant)

    return send_file(
        out_path,
        as_attachment=True,
        download_name=f"Deepfake_Report_{report_id}.pdf",
        mimetype="application/pdf"
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
