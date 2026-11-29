
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import csv
import numpy as np
import mediapipe as mp

from model.keypoint_classifier.keypoint_classifier import KeyPointClassifier

classifier = KeyPointClassifier()

with open("model/keypoint_classifier/keypoint_classifier_label.csv", encoding="utf-8-sig") as f:
    labels = [row[0] for row in csv.reader(f)]

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot open webcam")
    hands.close()
    exit()

print("Two-hand gesture recognition started. Press Q to quit.")

try:
    while True:
        ret, frame = camera.read()

        if not ret:
            print("Cannot read webcam frame")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            detected_hands = []

            for hand in results.multi_hand_landmarks:
                points = np.array([
                    [point.x * frame.shape[1], point.y * frame.shape[0]]
                    for point in hand.landmark
                ], dtype=np.float32)

                center_x = np.mean(points[:, 0])
                detected_hands.append((center_x, points))

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

            detected_hands.sort(key=lambda item: item[0])
            detected_hands = detected_hands[:2]

            features = []

            for _, points in detected_hands:
                wrist = points[0].copy()
                relative = points - wrist
                features.extend(relative.flatten().tolist())

            while len(features) < 84:
                features.extend([0.0] * 42)

            features = np.array(features[:84], dtype=np.float32)

            max_value = max(np.max(np.abs(features)), 1.0)
            features = features / max_value

            probabilities = classifier.model.predict_proba(
                features.reshape(1, -1)
            )[0]

            top_indices = np.argsort(probabilities)[-3:][::-1]

            cv2.rectangle(
                frame, (10, 10), (420, 175), (30, 30, 30), -1
            )

            cv2.putText(
                frame,
                f"Hands detected: {len(detected_hands)}",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "TOP 3 PREDICTIONS",
                (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            for rank, index in enumerate(top_indices):
                percentage = probabilities[index] * 100
                text = f"{rank + 1}. {labels[index]} : {percentage:.2f}%"

                color = (0, 255, 0) if rank == 0 else (255, 255, 255)

                cv2.putText(
                    frame,
                    text,
                    (25, 105 + rank * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

        else:
            cv2.putText(
                frame,
                "No hands detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("Two-Hand Gesture Recognition - Top 3", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
