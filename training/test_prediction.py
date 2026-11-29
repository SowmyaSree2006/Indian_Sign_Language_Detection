import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import mediapipe as mp
import numpy as np
import os
from model.keypoint_classifier.keypoint_classifier import KeyPointClassifier

classifier = KeyPointClassifier()
hands = mp.solutions.hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

labels = sorted([
    d for d in os.listdir("raw")
    if os.path.isdir(os.path.join("raw", d))
])

for actual_label in ["A", "B", "C", "R", "S"]:
    folder = os.path.join("raw", actual_label)
    filename = next(
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    image = cv2.imread(os.path.join(folder, filename))
    result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if not result.multi_hand_landmarks:
        print(actual_label, "Hand not detected")
        continue

    landmarks = []
    for point in result.multi_hand_landmarks[0].landmark:
        x = min(int(point.x * image.shape[1]), image.shape[1] - 1)
        y = min(int(point.y * image.shape[0]), image.shape[0] - 1)
        landmarks.append([x, y])

    base_x, base_y = landmarks[0]
    relative = [[x - base_x, y - base_y] for x, y in landmarks]
    flat = np.array(relative).flatten()
    normalized = (flat / max(np.max(np.abs(flat)), 1)).tolist()

    prediction = classifier(normalized)

    print("Actual:", actual_label, "| Predicted:", labels[prediction])

hands.close()
