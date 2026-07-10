"""
encode_faces.py
----------------
Scans the dataset/ folder (dataset/<person_name>/*.jpg), computes a face
encoding for each image using the face_recognition library, and saves all
encodings + names into encodings.pkl.

Run this every time you add/remove people from the dataset.

Run:
    python encode_faces.py
"""

import os
import pickle
import face_recognition

DATASET_DIR = "dataset"
ENCODINGS_FILE = "encodings.pkl"


def encode_dataset():
    known_encodings = []
    known_names = []

    if not os.path.isdir(DATASET_DIR):
        print(f"Dataset folder '{DATASET_DIR}' not found.")
        return

    people = [
        p for p in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, p))
    ]

    if not people:
        print("No people found in dataset/. Run register_faces.py first.")
        return

    for person in people:
        person_dir = os.path.join(DATASET_DIR, person)
        images = [
            f for f in os.listdir(person_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if not images:
            print(f"No images found for {person}, skipping.")
            continue

        print(f"Processing {person} ({len(images)} images)...")

        for img_name in images:
            img_path = os.path.join(person_dir, img_name)
            image = face_recognition.load_image_file(img_path)
            boxes = face_recognition.face_locations(image, model="hog")
            encodings = face_recognition.face_encodings(image, boxes)

            if len(encodings) == 0:
                print(f"  Warning: no face found in {img_name}, skipping.")
                continue

            # Use the first face found in the image
            known_encodings.append(encodings[0])
            known_names.append(person)

    if not known_encodings:
        print("No encodings were generated. Check your dataset images.")
        return

    data = {"encodings": known_encodings, "names": known_names}
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    print(f"\nDone. Encoded {len(known_encodings)} face images "
          f"for {len(set(known_names))} people.")
    print(f"Saved to {ENCODINGS_FILE}")


if __name__ == "__main__":
    encode_dataset()
