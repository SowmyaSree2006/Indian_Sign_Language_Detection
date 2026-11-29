
import os
import json
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

DATASET_DIR = "raw"
MODEL_DIR = "model/cnn_classifier_v2"
RESULT_DIR = "results/cnn_v2"

IMAGE_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 12
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

tf.random.set_seed(SEED)
np.random.seed(SEED)

mp_hands = mp.solutions.hands

detector = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

def extract_hand_image(path):
    image = cv2.imread(path)

    if image is None:
        return None

    height, width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = detector.process(rgb)

    if result.multi_hand_landmarks:
        xs = []
        ys = []

        for hand in result.multi_hand_landmarks:
            for point in hand.landmark:
                xs.append(int(point.x * width))
                ys.append(int(point.y * height))

        margin = 20
        x1 = max(0, min(xs) - margin)
        y1 = max(0, min(ys) - margin)
        x2 = min(width, max(xs) + margin)
        y2 = min(height, max(ys) + margin)

        crop = image[y1:y2, x1:x2]
    else:
        crop = image

    if crop.size == 0:
        return None

    h, w = crop.shape[:2]
    side = max(h, w)

    square = np.zeros((side, side, 3), dtype=np.uint8)
    ox = (side - w) // 2
    oy = (side - h) // 2
    square[oy:oy+h, ox:ox+w] = crop

    square = cv2.resize(square, (IMAGE_SIZE, IMAGE_SIZE))
    square = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)

    return square

class_names = sorted(
    name for name in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, name))
)

class_to_index = {
    name: index for index, name in enumerate(class_names)
}

X_train, y_train = [], []
X_test, y_test = [], []

print("Preparing hand-cropped dataset...")

for class_name in class_names:
    folder = os.path.join(DATASET_DIR, class_name)

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    files.sort(key=lambda f: int(os.path.splitext(f)[0]))

    split_point = int(len(files) * 0.80)

    for i, filename in enumerate(files):
        path = os.path.join(folder, filename)
        image = extract_hand_image(path)

        if image is None:
            continue

        if i < split_point:
            X_train.append(image)
            y_train.append(class_to_index[class_name])
        else:
            X_test.append(image)
            y_test.append(class_to_index[class_name])

    print("Processed:", class_name)

detector.close()

X_train = np.array(X_train, dtype=np.uint8)
X_test = np.array(X_test, dtype=np.uint8)
y_train = np.array(y_train, dtype=np.int32)
y_test = np.array(y_test, dtype=np.int32)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.15,
    random_state=SEED,
    stratify=y_train
)

augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.10, 0.10),
    layers.RandomContrast(0.20),
    layers.RandomBrightness(0.15)
])

model = models.Sequential([
    layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
    augmentation,
    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.20),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),

    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.30),

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.50),

    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        patience=2,
        factor=0.5,
        min_lr=0.00001
    )
]

print("Starting CNN V2 training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)

model_path = os.path.join(MODEL_DIR, "cnn_model_v2.keras")
model.save(model_path)

with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f, indent=4)

print("Evaluating independent test set...")

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=1
)

probabilities = model.predict(X_test, batch_size=BATCH_SIZE)
predictions = np.argmax(probabilities, axis=1)

report = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    digits=4,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(class_names))
)

print("\nCNN V2 TEST ACCURACY:", round(test_accuracy * 100, 2), "%")
print(report)

with open(os.path.join(RESULT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

with open(os.path.join(RESULT_DIR, "metrics.json"), "w") as f:
    json.dump({
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "training_images": int(len(X_train)),
        "validation_images": int(len(X_val)),
        "testing_images": int(len(X_test))
    }, f, indent=4)

np.save(os.path.join(RESULT_DIR, "confusion_matrix.npy"), matrix)

plt.figure(figsize=(10, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN V2 Accuracy")
plt.legend()
plt.grid()
plt.savefig(os.path.join(RESULT_DIR, "accuracy.png"), dpi=200)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN V2 Loss")
plt.legend()
plt.grid()
plt.savefig(os.path.join(RESULT_DIR, "loss.png"), dpi=200)
plt.close()

plt.figure(figsize=(16, 14))
plt.imshow(matrix, cmap="Blues")
plt.xticks(range(len(class_names)), class_names, rotation=90)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("CNN V2 Confusion Matrix")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix.png"), dpi=200)
plt.close()

print("\nCNN V2 completed.")
print("Model:", model_path)
print("Results:", RESULT_DIR)
