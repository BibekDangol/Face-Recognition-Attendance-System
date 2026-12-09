"""Attendance: recognise faces from the camera and record them in MySQL."""
from datetime import datetime, timedelta

import config
import database
import face_store
import vision

# name -> time after which the person may be logged again
_next_allowed: dict[str, datetime] = {}


def _record(name: str) -> None:
    now = datetime.now()
    if now < _next_allowed.get(name, datetime.min):
        return
    if database.log_attendance(name, now):
        _next_allowed[name] = now + timedelta(minutes=config.ATTENDANCE_COOLDOWN_MINUTES)
        print(f"Attendance saved for {name} at {now:%H:%M:%S}.")


def attendance_stream():
    """Yield MJPEG chunks, labelling recognised faces and logging attendance."""
    matcher = face_store.FaceMatcher(*face_store.load())
    if not matcher:
        print("No registered users found.")
        return

    with vision.camera_session() as (video, generation):
        vision.set_status(mode="attendance", message=None)
        while vision.is_current(generation):
            frame = vision.read_frame(video)
            if frame is None:
                print("Failed to grab frame.")
                break

            seen = []
            for face in vision.detect_faces(frame):
                name = matcher.match(face["embedding"])
                area = face["facial_area"]
                color = vision.GREEN if name else vision.RED
                vision.draw_box(frame, area, color)
                vision.draw_text(frame, name or "Unknown", color, pos=(area["x"], max(area["y"] - 10, 20)))
                if name:
                    seen.append(name)
                    _record(name)
            vision.set_status(recognized=seen)

            chunk = vision.to_mjpeg_chunk(frame)
            if chunk:
                yield chunk
