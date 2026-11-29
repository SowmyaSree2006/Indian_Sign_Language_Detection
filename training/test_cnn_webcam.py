
import cv2
import json
import numpy as np
import tensorflow as tf
import mediapipe as mp

MODEL_PATH = "model/cnn_classifier/cnn_model.keras"
LABEL_PATH = "model/cnn_classifier/class_names.json"

IMAGE_SIZE = 128

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r") as f:
    class_names = json.load(f)

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

print("CNN Webcam Started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    display = frame.copy()

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        all_x = []
        all_y = []

        for hand in results.multi_hand_landmarks:
            for point in hand.landmark:
                all_x.append(int(point.x * width))
                all_y.append(int(point.y * height))

        x1 = max(0, min(all_x) - 40)
        y1 = max(0, min(all_y) - 40)
        x2 = min(width, max(all_x) + 40)
        y2 = min(height, max(all_y) + 40)

        crop = frame[y1:y2, x1:x2]

        if crop.size > 0:
            h, w = crop.shape[:2]
            side = max(h, w)

            square = np.zeros((side, side, 3), dtype=np.uint8)

            ox = (side - w) // 2
            oy = (side - h) // 2

            square[oy:oy+h, ox:ox+w] = crop

            resized = cv2.resize(
                square,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            rgb_image = cv2.cvtColor(
                resized,
                cv2.COLOR_BGR2RGB
            )

            input_image = np.expand_dims(
                rgb_image.astype(np.float32),
                axis=0
            )

            predictions = model.predict(
                input_image,
                verbose=0
            )[0]

            top = np.argsort(predictions)[-3:][::-1]

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            y = 40

            for index in top:
                label = class_names[index]
                confidence = predictions[index] * 100

                cv2.putText(
                    display,
                    f"{label}: {confidence:.2f}%",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                y += 35

    else:
        cv2.putText(
            display,
            "No Hand Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("CNN ISL Recognition", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
