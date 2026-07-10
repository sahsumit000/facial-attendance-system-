"""
register_faces.py
------------------
Registers a new person into the system by capturing photos of their face
using the webcam and saving them under dataset/<person_name>/.

Run:
    python register_faces.py
"""

import cv2
import os

DATASET_DIR = "dataset"


def register_person():
    name = input("Enter the person's name (no spaces, e.g. john_doe): ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print("\nInstructions:")
    print(" - Press SPACE to capture a photo")
    print(" - Capture at least 5-10 photos with different angles/expressions")
    print(" - Press Q to finish\n")

    count = len(os.listdir(person_dir))

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        display = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(
            display,
            f"Captured: {count} | SPACE=capture, Q=quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Register Face - " + name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if len(faces) == 0:
                print("No face detected, try again.")
                continue
            count += 1
            filepath = os.path.join(person_dir, f"{name}_{count}.jpg")
            cv2.imwrite(filepath, frame)
            print(f"Saved {filepath}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {count} images saved for '{name}'.")
    print("Next step: run encode_faces.py to update the face database.")


if __name__ == "__main__":
    register_person()
