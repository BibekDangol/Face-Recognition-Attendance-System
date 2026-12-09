"""MySQL access: schema setup, writing and reading attendance records."""
from contextlib import contextmanager
from datetime import datetime

import mysql.connector
from mysql.connector import Error

import config

TIME_COLUMN = "attendance_time"
# Column names used by earlier versions of this project; renamed on startup.
LEGACY_TIME_COLUMNS = ("Attendance", "timestamp")


@contextmanager
def get_connection(use_database: bool = True):
    """Yield an open connection and always close it afterwards."""
    params = dict(config.DB_CONFIG)
    if use_database:
        params["database"] = config.DB_NAME
    conn = mysql.connector.connect(**params)
    try:
        yield conn
    finally:
        conn.close()


def setup_database() -> bool:
    """Create the database and table if needed, and migrate the old column name."""
    try:
        with get_connection(use_database=False) as conn:
            cur = conn.cursor()
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{config.DB_NAME}`")
            cur.execute(f"USE `{config.DB_NAME}`")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS attendance (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    {TIME_COLUMN} DATETIME NOT NULL,
                    INDEX idx_time ({TIME_COLUMN})
                )
                """
            )
            cur.execute("SHOW COLUMNS FROM attendance")
            columns = {row[0] for row in cur.fetchall()}
            if TIME_COLUMN not in columns:
                legacy = next((c for c in LEGACY_TIME_COLUMNS if c in columns), None)
                if legacy:
                    cur.execute(
                        f"ALTER TABLE attendance CHANGE `{legacy}` {TIME_COLUMN} DATETIME NOT NULL"
                    )
                    print(f"Renamed column '{legacy}' to '{TIME_COLUMN}'.")
            conn.commit()
        print("Database table 'attendance' is ready.")
        return True
    except Error as e:
        print(f"Database setup failed: {e}")
        return False


def log_attendance(name: str, when: datetime) -> bool:
    """Insert one attendance row. Returns True on success."""
    try:
        with get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                f"INSERT INTO attendance (name, {TIME_COLUMN}) VALUES (%s, %s)", (name, when)
            )
            conn.commit()
        return True
    except Error as e:
        print(f"Could not save attendance for {name}: {e}")
        return False


def fetch_attendance(limit: int = 200) -> list[dict]:
    """Return the most recent attendance rows, newest first."""
    with get_connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            f"SELECT id, name, {TIME_COLUMN} AS time FROM attendance "
            f"ORDER BY {TIME_COLUMN} DESC LIMIT %s",
            (limit,),
        )
        rows = cur.fetchall()
    for row in rows:
        row["time"] = row["time"].isoformat(sep=" ")
    return rows
