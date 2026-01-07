import cv2
import numpy as np
import mediapipe as mp
from coin import Coin
from mediapipe.tasks.python import vision

# -------- MediaPipe Face Landmarker --------
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=2,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

landmarker = FaceLandmarker.create_from_options(options)

# -------- Webcam --------
cap = cv2.VideoCapture(0)

# -------- Particle system --------
coins = []
faces = {}

def mouth_center(landmarks, w, h):
    upper = landmarks[13]
    lower = landmarks[14]
    x = (upper.x + lower.x) * 0.5 * w
    y = (upper.y + lower.y) * 0.5 * h
    return int(x), int(y)

def mouth_open_distance(landmarks, w, h):
    upper = landmarks[13]
    lower = landmarks[14]
    p1 = np.array([upper.x * w, upper.y * h])
    p2 = np.array([lower.x * w, lower.y * h])
    return np.linalg.norm(p1 - p2)

frame_timestamp_ms = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    )

    result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
    frame_timestamp_ms += 20

    if result.face_landmarks:
        for face_id, landmarks in enumerate(result.face_landmarks):

            if face_id not in faces:
                faces[face_id] = {
                    "coins": [],
                    "cooldown": 0,
                }

            mouth_dist = mouth_open_distance(landmarks, w, h)

            if mouth_dist > 25 and faces[face_id]["cooldown"] == 0:
                mx, my = mouth_center(landmarks, w, h)

                for _ in range(5):
                    faces[face_id]["coins"].append(Coin(mx, my))

                faces[face_id]["cooldown"] = 5  # frames

            if faces[face_id]["cooldown"] > 0:
                faces[face_id]["cooldown"] -= 1

    # Update & draw coins
    for face_data in faces.values():
        for coin in face_data["coins"][:]:
            coin.update()
            coin.draw(frame)
            if coin.life <= 0:
                face_data["coins"].remove(coin)

    cv2.imshow("Coin Mouth Filter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()