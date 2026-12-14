"""Application settings. Secrets come from environment variables or a local .env file."""
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional; plain environment variables still work
    pass

# --- Face data storage ---
DATA_DIR = "Dataa"
FACE_STORE_FILE = os.path.join(DATA_DIR, "faces.pkl")
# Legacy files are retained as backups after automatic migration.
EMBEDDINGS_FILE = os.path.join(DATA_DIR, "face_embedding.pkl")
NAMES_FILE = os.path.join(DATA_DIR, "names.pkl")

# --- Recognition ---
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"
MATCH_THRESHOLD = 0.55        # max cosine distance counted as a match
MIN_FACE_CONFIDENCE = 0.9     # ignore weak detections
SAMPLES_TO_COLLECT = 25       # embeddings captured per person at registration
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

# --- Attendance ---
ATTENDANCE_COOLDOWN_MINUTES = 5   # don't log the same person again within this window
MAX_NAME_LENGTH = 100

# --- MySQL ---
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
}
DB_NAME = os.getenv("DB_NAME", "Data")
