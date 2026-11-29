
import os
import cv2
import csv
import numpy as np
import mediapipe as mp

DATASET_PATH = "raw"
OUTPUT_PATH = "training/landmarks.csv"
LABEL_PATH = "model/keypoint_classifier/keypoint_classifier_label.csv"

mp_hands = mp.solutions.hands

classes = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

os.makedirs("training", exist_ok=True)
os.makedirs("model/keypoint_classifier", exist_ok=True)

with open(LABEL_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerows([[label] for label in classes])

total_images = 0
successful_images = 0
skipped_images = 0

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
) as hands:

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)

        for class_id, label in enumerate(classes):
            folder_path = os.path.join(DATASET_PATH, label)
            print(f"\nProcessing class: {label}")

            for filename in os.listdir(folder_path):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                total_images += 1
                image = cv2.imread(os.path.join(folder_path, filename))

                if image is None:
                    skipped_images += 1
                    continue

                height, width = image.shape[:2]
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(image_rgb)

                if not results.multi_hand_landmarks:
                    skipped_images += 1
                    continue

                detected_hands = []

                for hand in results.multi_hand_landmarks:
                    points = np.array([
                        [landmark.x * width, landmark.y * height]
                        for landmark in hand.landmark
                    ], dtype=np.float32)

                    center_x = np.mean(points[:, 0])
                    detected_hands.append((center_x, points))

                detected_hands.sort(key=lambda item: item[0])

                all_features = []

                for _, points in detected_hands:
                    wrist = points[0].copy()
                    relative = points - wrist
                    all_features.extend(relative.flatten().tolist())

                while len(all_features) < 84:
                    all_features.extend([0.0] * 42)

                all_features = np.array(all_features, dtype=np.float32)
                max_value = max(np.max(np.abs(all_features)), 1.0)
                all_features = all_features / max_value

                writer.writerow([class_id] + all_features.tolist())
                successful_images += 1

            print(f"Completed: {label}")

print("\nLANDMARK EXTRACTION COMPLETED")
print("Total images:", total_images)
print("Successful images:", successful_images)
print("Skipped images:", skipped_images)
print("Features per image:", 84)
print("Saved to:", OUTPUT_PATH)
