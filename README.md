# Face Recognition Attendance System

Takes attendance with a webcam. Register a person once, and the system recognises their face and saves their name and time to MySQL.

## Project documentation
- [Architecture, improvements, and HRM API implementation plan](docs/HRM_API_PLAN.md)

## Tech stack
Python, OpenCV, DeepFace (ArcFace), TensorFlow, NumPy, FastAPI, MySQL, HTML/JavaScript.

## Setup
1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file with your MySQL password:
   ```
   DB_PASSWORD=your_mysql_password
   ```
3. Start MySQL. The database and table are created automatically.

## Run
```bash
uvicorn main:app --reload
```
Open http://127.0.0.1:8000.

## Usage
- **Register user:** enter a name and look at the camera until 25 samples are collected.
- **Take attendance:** recognised people are saved automatically.
- Active attendance picks up registration changes automatically. Deleted users
  are no longer matched on subsequent frames, including when the last user is deleted.
- The attendance log appears on the page, and is also in the MySQL table `attendance`.

## Face data
Face embeddings and names are saved together in `Dataa/faces.pkl`. Saves use a
temporary file and atomic replacement so a failed write preserves the previous data.
Reads and writes are synchronized within one server process; run a single Uvicorn worker.

Existing `face_embedding.pkl` and `names.pkl` files are migrated automatically on
first access. Both legacy files are kept as backups. Incomplete or corrupt data
raises an error instead of being treated as an empty registration list. Restore a
valid backup before retrying. Keep backups of `faces.pkl` after migration; the
legacy backups do not include later changes.

## Storage checks
```bash
python -m unittest discover -s tests -v
```
These checks use temporary files and do not access the camera or MySQL.
