"""Camera handling and face detection shared by registration and attendance."""
from __future__ import annotations

import threading
from contextlib import contextmanager

import cv2
from deepface import DeepFace

import config

GREEN = (0, 255, 0)
RED = (0, 0, 255)

# Only one stream may use the webcam at a time. Starting a new stream (or calling
# stop_streams) bumps the generation; older streams notice and release the camera.
_camera_lock = threading.Lock()
_generation = 0
_generation_lock = threading.Lock()

# Live state shown in the web UI (polled via /api/status).
status = {
    "mode": "idle",          # idle | register | attendance
    "name": None,            # person being registered
    "collected": 0,
    "target": config.SAMPLES_TO_COLLECT,
    "recognized": [],        # names in the current frame
    "message": None,         # last result, e.g. "Registered Bibek"
}


def set_status(**changes) -> None:
    status.update(changes)


def stop_streams() -> int:
    """Ask any running stream to stop. Returns the new generation number."""
    global _generation
    with _generation_lock:
        _generation += 1
        return _generation


def is_current(generation: int) -> bool:
    return generation == _generation


@contextmanager
def camera_session(timeout: float = 5.0):
    """Stop other streams, then open the webcam exclusively.

    Yields (capture, generation); the loop should run while is_current(generation).
    """
    generation = stop_streams()
    if not _camera_lock.acquire(timeout=timeout):
        raise RuntimeError("Camera is busy.")
    video = cv2.VideoCapture(config.CAMERA_INDEX)
    try:
        if not video.isOpened():
            raise RuntimeError(f"Could not open camera {config.CAMERA_INDEX}.")
        yield video, generation
    finally:
        video.release()
        set_status(mode="idle", name=None, collected=0, recognized=[])
        _camera_lock.release()


def read_frame(video):
    """Read one mirrored frame, or None if the camera returned nothing."""
    ok, frame = video.read()
    return cv2.flip(frame, 1) if ok else None


def detect_faces(frame) -> list[dict]:
    """Return confident faces in the frame, each with 'embedding' and 'facial_area'."""
    try:
        faces = DeepFace.represent(
            img_path=frame,
            model_name=config.MODEL_NAME,
            detector_backend=config.DETECTOR_BACKEND,
            enforce_detection=False,
        )
    except Exception as e:  # a bad frame should not kill the stream
        print(f"Face detection error: {e}")
        return []
    return [f for f in faces if f.get("face_confidence", 0) > config.MIN_FACE_CONFIDENCE]


def draw_box(frame, facial_area: dict, color=GREEN) -> None:
    x, y, w, h = (facial_area[k] for k in ("x", "y", "w", "h"))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)


def draw_text(frame, text: str, color=GREEN, pos=(10, 30)) -> None:
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def to_mjpeg_chunk(frame) -> bytes | None:
    """Encode a frame as one part of a multipart/x-mixed-replace stream."""
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        return None
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
