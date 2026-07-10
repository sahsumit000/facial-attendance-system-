# Face Recognition Attendance System

A simple Python project that uses your webcam to recognize registered faces
and automatically log attendance (name, date, time) to a CSV file.

## How it works
1. **Register** each person by capturing a few photos of their face.
2. **Encode** those photos into numerical "face signatures".
3. **Run** the live attendance system — it recognizes faces on camera and
   marks each person present (once per day) in a CSV file.

## Project structure
```
face_attendance_system/
├── dataset/                 # captured face photos, one folder per person
├── attendance/               # daily attendance CSV files (auto-created)
├── register_faces.py         # Step 1: capture face photos
├── encode_faces.py           # Step 2: build the face database
├── attendance.py              # Step 3: run live recognition + attendance
├── encodings.pkl              # generated face database (auto-created)
└── requirements.txt
```

## Setup

1. Install Python 3.8+ (3.9/3.10 recommended for easiest `dlib` install).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Note: `face_recognition` depends on `dlib`, which needs CMake and a C++
   compiler to build.
   - **Windows**: install "Visual Studio Build Tools" (C++ workload) and
     CMake first, or install a prebuilt dlib wheel.
   - **Mac**: `brew install cmake`
   - **Linux**: `sudo apt install cmake build-essential`

## Usage

### 1. Register people
```bash
python register_faces.py
```
Enter a name (e.g. `john_doe`), then press **SPACE** to capture each photo
(take 5-10 from different angles), and **Q** when done. Repeat for every
person you want the system to recognize.

### 2. Build the face database
```bash
python encode_faces.py
```
Run this every time you add or remove people from `dataset/`.

### 3. Run attendance
```bash
python attendance.py
```
- Recognized faces are boxed in **green** with their name shown.
- Unrecognized faces are boxed in **red** and labeled "Unknown".
- Each recognized person is automatically logged once per day to
  `attendance/attendance_YYYY-MM-DD.csv` with columns: `Name, Date, Time`.
- Press **Q** to stop.

## Tips for better accuracy
- Capture registration photos in good, even lighting.
- Include a couple of photos with slightly different head angles.
- Adjust `TOLERANCE` in `attendance.py` (default `0.5`) — lower is stricter
  (fewer false matches, but may miss real matches); higher is more lenient.
- For a bigger project write-up, you can mention this uses HOG-based face
  detection (fast, CPU-friendly) and a pre-trained deep learning model
  (via `face_recognition`/dlib, based on a ResNet architecture) for
  generating 128-dimension face encodings compared by Euclidean distance.

## Possible extensions (good for project reports)
- Store attendance in a database (SQLite/MySQL) instead of CSV.
- Add a simple GUI (Tkinter or a Flask web dashboard).
- Add "time-out" marking (check-out time as well as check-in).
- Email/SMS notification when attendance is marked.
- Use CNN model (`model="cnn"`) instead of HOG for higher accuracy if you
  have a GPU.
