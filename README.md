# Face Recognition Attendance System

Takes attendance with a webcam. Register a person once, and the system recognises their face and saves their name and time to MySQL.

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
- The attendance log appears on the page, and is also in the MySQL table `attendance`.
