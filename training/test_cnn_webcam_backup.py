
import cv2
import json
import numpy as np
import tensorflow as tf
import mediapipe as mp

MODEL_PATH = "model/cnn_classifier/cnn_model.keras"
LABEL_PATH = "model/cnn_classifier/class_names.json"

IMAGE_SIZE = 128
MARGIN = 0.30

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r") as f:
    class_names = json.load(f)

if isinstance(class_names, dict):
    class_names = list(class_names.values())

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("CNN Hand Landmark Webcam Started")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame failed.")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        x_coordinates = [
            landmark.x * width
            for landmark in hand_landmarks.landmark
        ]

        y_coordinates = [
            landmark.y * height
            for landmark in hand_landmarks.landmark
        ]

        x_min = int(min(x_coordinates))
        x_max = int(max(x_coordinates))
        y_min = int(min(y_coordinates))
        y_max = int(max(y_coordinates))

        box_width = x_max - x_min
        box_height = y_max - y_min

        margin_x = int(box_width * MARGIN)
        margin_y = int(box_height * MARGIN)

        x_min = max(0, x_min - margin_x)
        y_min = max(0, y_min - margin_y)
        x_max = min(width, x_max + margin_x)
        y_max = min(height, y_max + margin_y)

        if x_max > x_min and y_max > y_min:
            hand_crop = frame[y_min:y_max, x_min:x_max]

            if hand_crop.size > 0:
                crop_height, crop_width = hand_crop.shape[:2]
                square_size = max(crop_width, crop_height)

                square_image = np.zeros(
                    (square_size, square_size, 3),
                    dtype=np.uint8
                )

                offset_x = (square_size - crop_width) // 2
                offset_y = (square_size - crop_height) // 2

                square_image[
                    offset_y:offset_y + crop_height,
                    offset_x:offset_x + crop_width
                ] = hand_crop

                resized = cv2.resize(
                    square_image,
                    (IMAGE_SIZE, IMAGE_SIZE)
                )

                rgb_crop = cv2.cvtColor(
                    resized,
                    cv2.COLOR_BGR2RGB
                )

                input_image = np.expand_dims(
                    rgb_crop.astype(np.float32),
                    axis=0
                )

                predictions = model.predict(
                    input_image,
                    verbose=0
                )[0]

                top_indices = np.argsort(predictions)[-3:][::-1]

                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Hand Detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                y_position = 85

                for index in top_indices:
                    label = str(class_names[index])
                    confidence = predictions[index] * 100

                    text = f"{label}: {confidence:.2f}%"

                    cv2.putText(
                        frame,
                        text,
                        (20, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 255),
                        2
                    )

                    y_position += 40

    else:
        cv2.putText(
            frame,
            "No Hand Detected",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

    cv2.imshow("CNN ISL - Hand Landmark Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
