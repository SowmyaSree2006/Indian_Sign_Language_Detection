
import cv2
import json
import numpy as np
import tensorflow as tf
import mediapipe as mp

MODEL_PATH = "model/cnn_classifier_v2/cnn_model_v2.keras"
LABEL_PATH = "model/cnn_classifier_v2/class_names.json"
IMAGE_SIZE = 128

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH) as f:
    class_names = json.load(f)

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("CNN V2 Webcam Started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    display = frame.copy()

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        xs, ys = [], []

        for hand in result.multi_hand_landmarks:
            for point in hand.landmark:
                xs.append(int(point.x * width))
                ys.append(int(point.y * height))

        x1 = max(0, min(xs) - 20)
        y1 = max(0, min(ys) - 20)
        x2 = min(width, max(xs) + 20)
        y2 = min(height, max(ys) + 20)

        crop = frame[y1:y2, x1:x2]

        if crop.size:
            h, w = crop.shape[:2]
            side = max(h, w)

            square = np.zeros((side, side, 3), dtype=np.uint8)
            ox = (side - w) // 2
            oy = (side - h) // 2
            square[oy:oy+h, ox:ox+w] = crop

            resized = cv2.resize(
                square, (IMAGE_SIZE, IMAGE_SIZE)
            )

            rgb_image = cv2.cvtColor(
                resized, cv2.COLOR_BGR2RGB
            )

            input_image = np.expand_dims(
                rgb_image.astype(np.float32), axis=0
            )

            predictions = model.predict(
                input_image, verbose=0
            )[0]

            best = int(np.argmax(predictions))
            confidence = predictions[best] * 100

            label = class_names[best]

            cv2.rectangle(
                display, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                display,
                f"{label}: {confidence:.2f}%",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow("CNN V2 ISL Recognition", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
