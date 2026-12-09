"""FastAPI entry point. Run with:  uvicorn main:app --reload"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from mysql.connector import Error

import config
import database
import face_store
import vision
from attendance import attendance_stream
from register import registration_stream

MJPEG = "multipart/x-mixed-replace; boundary=frame"


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.setup_database()
    yield
    vision.stop_streams()


app = FastAPI(title="Face Recognition Attendance", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")


def _clean_name(name: str) -> str:
    name = " ".join(name.split())
    if not name:
        raise HTTPException(400, "Name cannot be empty.")
    if len(name) > config.MAX_NAME_LENGTH:
        raise HTTPException(400, f"Name must be at most {config.MAX_NAME_LENGTH} characters.")
    return name


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/video_feed/register/{name}")
def video_feed_register(name: str):
    name = _clean_name(name)
    if face_store.is_registered(name):
        raise HTTPException(409, f"'{name}' is already registered.")
    return StreamingResponse(registration_stream(name), media_type=MJPEG)


@app.get("/video_feed/attendance")
def video_feed_attendance():
    if not face_store.registered_names():
        raise HTTPException(404, "No registered users. Register someone first.")
    return StreamingResponse(attendance_stream(), media_type=MJPEG)


@app.post("/api/stop")
def stop_camera():
    vision.stop_streams()
    return {"stopped": True}


@app.get("/api/users")
def list_users():
    return [{"name": n, "samples": c} for n, c in face_store.registered_names().items()]


@app.delete("/api/users/{name}")
def delete_user(name: str):
    removed = face_store.remove_person(_clean_name(name))
    if not removed:
        raise HTTPException(404, f"'{name}' is not registered.")
    return {"name": name, "removed_samples": removed}


@app.get("/api/status")
def camera_status():
    return vision.status


def _db(fn, *args):
    try:
        return fn(*args)
    except Error as e:
        raise HTTPException(503, f"Database unavailable: {e}")


@app.get("/api/stats")
def stats():
    return {"registered_users": len(face_store.registered_names()), **_db(database.fetch_stats)}


@app.get("/api/attendance/today")
def attendance_today():
    return _db(database.fetch_today)


@app.get("/api/attendance")
def list_attendance(limit: int = 200):
    return _db(database.fetch_attendance, min(max(limit, 1), 1000))
