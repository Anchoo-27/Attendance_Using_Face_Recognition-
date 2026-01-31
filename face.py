# attendance_orb.py
import cv2
import mediapipe as mp
import os
import numpy as np
import csv
from datetime import datetime
from pathlib import Path

# ---------------- config ----------------
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
ORB_FEATURES = 500
MATCH_DISTANCE_THRESH = 50   # lower = stricter
MATCH_COUNT_THRESH = 25      # how many good matches to accept a person
# ----------------------------------------

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# ensure known faces folder exists
Path(KNOWN_FACES_DIR).mkdir(exist_ok=True)

# ensure attendance file exists with header
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])

marked_today = set()

def load_known_descriptors():
    """Load images in known_faces/<name>/ and compute ORB descriptors."""
    known = {}  # name -> list of descriptor arrays
    for name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        if not os.path.isdir(person_dir):
            continue
        descs = []
        for file in os.listdir(person_dir):
            path = os.path.join(person_dir, file)
            img = cv2.imread(path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, des = orb.detectAndCompute(gray, None)
            if des is not None:
                descs.append(des)
        if descs:
            known[name] = descs
    return known

def crop_face_from_detection(frame, detection, expand=0.25):
    h, w, _ = frame.shape
    bbox = detection.location_data.relative_bounding_box
    x = int(bbox.xmin * w)
    y = int(bbox.ymin * h)
    bw = int(bbox.width * w)
    bh = int(bbox.height * h)
    # expand bbox a bit
    ex = int(bw * expand)
    ey = int(bh * expand)
    x1 = max(0, x - ex)
    y1 = max(0, y - ey)
    x2 = min(w, x + bw + ex)
    y2 = min(h, y + bh + ey)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

def match_descriptors(des1, des2):
    if des1 is None or des2 is None:
        return 0
    matches = bf.match(des1, des2)
    good = [m for m in matches if m.distance < MATCH_DISTANCE_THRESH]
    return len(good)

def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    key = (name, date)
    if key not in marked_today:
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, date, time])
        marked_today.add(key)
        print(f"Marked {name} at {date} {time}")
        return True
    return False

# load known faces once
known = load_known_descriptors()
print("Known people loaded:", list(known.keys()))

cap = cv2.VideoCapture(0)
with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb)

        label_text = ""
        color = (0, 255, 0)

        if results.detections:
            # handle first detection (or loop through)
            for detection in results.detections:
                face_crop_res = crop_face_from_detection(frame, detection)
                if face_crop_res is None:
                    continue
                face_img, (x1, y1, x2, y2) = face_crop_res

                # compute descriptors for current face
                gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                # resize to help ORB (optional)
                gray = cv2.resize(gray, (200, 200))
                kp, des = orb.detectAndCompute(gray, None)

                recognized_name = None
                best_score = 0

                # compare to known people
                for name, desc_list in known.items():
                    for reg_des in desc_list:
                        score = match_descriptors(des, reg_des)
                        if score > best_score:
                            best_score = score
                            recognized_name = name

                # decide recognition
                if best_score >= MATCH_COUNT_THRESH:
                    # recognized
                    label_text = f"{recognized_name}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    marked = mark_attendance(recognized_name)
                    if marked:
                        cv2.putText(frame, f"{recognized_name} Present", (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                    else:
                        cv2.putText(frame, f"{recognized_name} Already Marked", (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
                else:
                    # unknown
                    label_text = "Unknown - press r to register"
                    color = (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label_text, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # instructions
        cv2.putText(frame, "'r' register | 'q' quit", (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.imshow("Attendance ORB", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            # register the face currently visible (uses last detection)
            if results.detections:
                # pick first detection to register
                det = results.detections[0]
                face_crop_res = crop_face_from_detection(frame, det)
                if face_crop_res is None:
                    print("Could not crop face to register.")
                    continue
                face_img, _ = face_crop_res
                name = input("Enter name to register: ").strip()
                if name == "":
                    print("Name empty, cancel.")
                    continue
                # make person folder
                person_dir = os.path.join(KNOWN_FACES_DIR, name)
                os.makedirs(person_dir, exist_ok=True)
                # save image
                timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
                save_path = os.path.join(person_dir, f"{name}_{timestamp}.jpg")
                cv2.imwrite(save_path, face_img)
                print(f"Saved {save_path}")
                # reload known descriptors
                known = load_known_descriptors()
                print("Known people now:", list(known.keys()))
            else:
                print("No face detected to register.")

cap.release()
cv2.destroyAllWindows()
