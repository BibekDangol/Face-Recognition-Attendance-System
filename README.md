# Face Recognition Attendance System

A webcam-based attendance system. You register a person by capturing 25 face samples. After that, anyone the camera recognises is logged with the time in a **MySQL** database. Everything runs from one browser page served by **FastAPI**.

## Tools and technologies

| Area | Tool | Used for |
|---|---|---|
| Language | **Python 3** | Everything |
| Computer vision | **OpenCV** (`cv2`) | Webcam capture, mirroring, drawing boxes and labels, JPEG encoding for the live stream; also DeepFace's face detector |
| Face recognition | **DeepFace** + **ArcFace** model | Face detection and 512-dimension face embeddings |
| Deep learning | **TensorFlow / tf-keras** | Runs ArcFace (installed with DeepFace) |
| Math | **NumPy** | Vectorised cosine distance to find the closest registered face |
| Database | **MySQL** + `mysql-connector-python` | Stores attendance records |
| Face data storage | **pickle** | Embeddings and names in `Dataa/` |
| Web | **FastAPI**, **Uvicorn**, **Jinja2** | API, MJPEG video streaming, HTML page |
| Config | **python-dotenv** | Loads database credentials from `.env` |
| Frontend | HTML + plain JavaScript | Controls, user list, attendance log |

## Project structure

```
Attendance System/
├── main.py            FastAPI app: page, video streams and JSON API
├── config.py          All settings; DB credentials come from .env
├── database.py        MySQL: create database/table, migrate old column, insert and read records
├── face_store.py      Saved faces: load/add/remove people, FaceMatcher (cosine distance)
├── vision.py          Shared camera session (one stream at a time), face detection, drawing, MJPEG
├── register.py        Registration stream: collects 25 samples, then saves them
├── attendance.py      Attendance stream: recognises faces and logs to MySQL (5-minute cooldown)
├── templates/index.html  Web UI
├── Dataa/             face_embedding.pkl + names.pkl (biometric data; git-ignored)
├── requirements.txt
├── .env.example       Template for .env
└── .gitignore
```

## How it works

**Registration:** opens the webcam and keeps only frames that contain exactly one face with detection confidence above 0.9. It computes an ArcFace embedding for each kept frame and shows progress (n / 25) on the video. Once it has 25 samples it saves them under the person's name. If it is stopped early, nothing is saved. A name that is already registered is refused.

**Attendance:** for every confident face in the frame, it finds the stored embedding with the smallest cosine distance. A distance below 0.55 counts as a match. The person's name is drawn above their face and a row is written to MySQL, at most once every 5 minutes per person. Unknown faces get a red box.

**One camera at a time:** starting a stream, or pressing Stop, stops any stream already running and releases the webcam first.

### Settings (`config.py`)
| Setting | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `ArcFace` | Embedding model |
| `DETECTOR_BACKEND` | `opencv` | Face detector |
| `MATCH_THRESHOLD` | `0.55` | Max cosine distance counted as a match |
| `MIN_FACE_CONFIDENCE` | `0.9` | Weaker detections are ignored |
| `SAMPLES_TO_COLLECT` | `25` | Samples per registration |
| `ATTENDANCE_COOLDOWN_MINUTES` | `5` | Minimum gap between two records for the same person |

### Routes (`main.py`)
| Method & path | Purpose |
|---|---|
| `GET /` | Web page |
| `GET /video_feed/register/{name}` | Registration stream (400 for an invalid name, 409 if already registered) |
| `GET /video_feed/attendance` | Attendance stream (404 if nobody is registered) |
| `POST /api/stop` | Stop the camera |
| `GET /api/users` | Registered people and their sample counts |
| `DELETE /api/users/{name}` | Delete a person's face data |
| `GET /api/attendance?limit=200` | Latest attendance records (503 if MySQL is unreachable) |

### Database table
```sql
CREATE TABLE attendance (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    attendance_time DATETIME NOT NULL,
    INDEX idx_time (attendance_time)
);
```
The database and table are created on startup. If an older table has the time column named `Attendance` or `timestamp`, it is renamed to `attendance_time`.

## Setup and running

1. Install the dependencies: `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and enter your MySQL user and password.
3. Make sure MySQL is running, then start the app from the project folder:
   ```bash
   uvicorn main:app --reload
   ```
4. Open http://127.0.0.1:8000.

The first run downloads the ArcFace weights (about 130 MB) to `~/.deepface`.

## Remaining ideas
- Export attendance to CSV or Excel
- An option to log once per day instead of every 5 minutes
- Automated tests
