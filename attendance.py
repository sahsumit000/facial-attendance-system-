"""
attendance.py
--------------
Main application. Opens the webcam, recognizes registered faces in real time,
and marks attendance (name, date, time) in attendance/attendance_<date>.csv.
Each person is marked present only once per day.

Run:
    python attendance.py
"""

import os
import pickle
import csv
from datetime import datetime

import cv2
import face_recognition
import numpy as np

ENCODINGS_FILE = "encodings.pkl"
ATTENDANCE_DIR = "attendance"
TOLERANCE = 0.5          # lower = stricter matching (0.4-0.6 typical)
FRAME_RESIZE_SCALE = 0.25  # process a smaller frame for speed


def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        print(f"'{ENCODINGS_FILE}' not found. Run encode_faces.py first.")
        return None
    with open(ENCODINGS_FILE, "rb") as f:
        return pickle.load(f)


def get_today_csv_path():
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")


def load_marked_names(csv_path):
    marked = set()
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if row:
                    marked.add(row[0])
    return marked


def mark_attendance(name, csv_path, marked_names):
    if name in marked_names or name == "Unknown":
        return

    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Date", "Time"])
        now = datetime.now()
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

    marked_names.add(name)
    print(f"Attendance marked for {name} at {datetime.now().strftime('%H:%M:%S')}")


def run_attendance_system():
    data = load_encodings()
    if data is None:
        return

    known_encodings = data["encodings"]
    known_names = data["names"]

    csv_path = get_today_csv_path()
    marked_names = load_marked_names(csv_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Starting attendance system. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for encoding, location in zip(face_encodings, face_locations):
            distances = face_recognition.face_distance(known_encodings, encoding)
            name = "Unknown"

            if len(distances) > 0:
                best_match_index = np.argmin(distances)
                if distances[best_match_index] < TOLERANCE:
                    name = known_names[best_match_index]
                    mark_attendance(name, csv_path, marked_names)

            # Scale face location back up to original frame size
            top, right, bottom, left = location
            scale = int(1 / FRAME_RESIZE_SCALE)
            top, right, bottom, left = top * scale, right * scale, bottom * scale, left * scale

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(
                frame, name, (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

        cv2.putText(
            frame, "Press Q to quit", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        cv2.imshow("Face Recognition Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession ended. Attendance saved to {csv_path}")


if __name__ == "__main__":
    run_attendance_system()
