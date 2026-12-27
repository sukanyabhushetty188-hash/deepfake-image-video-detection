
"""
Preprocessing pipeline: turns raw videos/images into face-crop datasets
the CNN can train on.

Dataset layout:
    dataset/
        real/
        fake/

Output layout:
    processed/
        real/*.jpg
        fake/*.jpg
"""

import cv2
from pathlib import Path

IMG_SIZE = 64
MAX_DETECTION_DIMENSION = 800

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if FACE_CASCADE.empty():
    raise RuntimeError("Failed to load OpenCV Haar Cascade face detector.")


def extract_faces_from_frame(frame):
    """Detect faces efficiently and return resized RGB face crops."""

    if frame is None or frame.size == 0:
        return []

    height, width = frame.shape[:2]

    # Resize large images before face detection.
    scale = min(
        1.0,
        MAX_DETECTION_DIMENSION / max(height, width)
    )

    if scale < 1.0:
        detection_frame = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )
    else:
        detection_frame = frame

    gray = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2GRAY)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    crops = []

    for (x, y, w, h) in faces:
        # Map detected face coordinates to the original image.
        x0 = max(0, int(x / scale))
        y0 = max(0, int(y / scale))
        x1 = min(width, int((x + w) / scale))
        y1 = min(height, int((y + h) / scale))

        # Add padding around the face.
        pad = int(0.15 * max(x1 - x0, y1 - y0))

        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(width, x1 + pad)
        y1 = min(height, y1 + pad)

        face = frame[y0:y1, x0:x1]

        if face.size == 0:
            continue

        # Convert BGR to RGB and resize to CNN input dimensions.
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        face = cv2.resize(
            face,
            (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_AREA
        )

        crops.append(face)

    return crops


def process_video(
    video_path,
    out_dir,
    label_prefix,
    frame_stride=10,
    max_faces=60
):
    """Sample video frames, extract faces, and save face crops."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[skip] Could not open video: {video_path}")
        return 0

    frame_idx = 0
    saved = 0
    stem = Path(video_path).stem
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        while cap.isOpened() and saved < max_faces:
            ret, frame = cap.read()

            if not ret:
                break

            if frame_idx % frame_stride == 0:
                for i, face in enumerate(extract_faces_from_frame(frame)):
                    out_path = (
                        out_dir /
                        f"{label_prefix}_{stem}_{frame_idx}_{i}.jpg"
                    )

                    if cv2.imwrite(str(out_path), cv2.cvtColor(
                        face, cv2.COLOR_RGB2BGR
                    )):
                        saved += 1

                    if saved >= max_faces:
                        break

            frame_idx += 1
    finally:
        cap.release()

    return saved


def process_image(image_path, out_dir, label_prefix):
    """Extract faces from one image and save face crops."""

    frame = cv2.imread(str(image_path))

    if frame is None:
        print(f"[skip] Could not read image: {image_path}")
        return 0

    stem = Path(image_path).stem
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0

    for i, face in enumerate(extract_faces_from_frame(frame)):
        out_path = out_dir / f"{label_prefix}_{stem}_{i}.jpg"

        if cv2.imwrite(
            str(out_path),
            cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
        ):
            saved += 1

    return saved


def build_dataset(raw_dir="dataset", processed_dir="processed"):
    """Build the processed face dataset from real/fake media."""

    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    image_exts = {".jpg", ".jpeg", ".png"}

    for label in ("real", "fake"):
        src = Path(raw_dir) / label
        dst = Path(processed_dir) / label

        dst.mkdir(parents=True, exist_ok=True)

        if not src.exists():
            print(f"[skip] {src} not found")
            continue

        total = 0

        for file_path in src.iterdir():
            if not file_path.is_file():
                continue

            ext = file_path.suffix.lower()

            if ext in video_exts:
                total += process_video(file_path, dst, label)

            elif ext in image_exts:
                total += process_image(file_path, dst, label)

        print(f"[{label}] extracted {total} face crops -> {dst}")


if __name__ == "__main__":
    build_dataset()
