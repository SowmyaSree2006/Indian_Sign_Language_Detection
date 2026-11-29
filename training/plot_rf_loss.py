
import os
import csv
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import log_loss
from sklearn.base import clone

DATA_PATH = "training/landmarks.csv"
MODEL_PATH = "model/keypoint_classifier/classifier.pkl"
RESULT_DIR = "results/rf"

os.makedirs(RESULT_DIR, exist_ok=True)

data = []
labels = []

with open(DATA_PATH, "r") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) == 85:
            labels.append(int(row[0]))
            data.append([float(v) for v in row[1:]])

X = np.array(data, dtype=np.float32)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load(MODEL_PATH)

train_sizes, train_scores, val_scores = learning_curve(
    model,
    X_train,
    y_train,
    train_sizes=np.linspace(0.2, 1.0, 5),
    cv=3,
    scoring="neg_log_loss",
    n_jobs=-1
)

train_loss = -np.mean(train_scores, axis=1)
val_loss = -np.mean(val_scores, axis=1)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_loss, marker="o", label="Training Loss")
plt.plot(train_sizes, val_loss, marker="o", label="Validation Loss")
plt.xlabel("Training Samples")
plt.ylabel("Log Loss")
plt.title("Random Forest Training vs Validation Log Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "loss.png"), dpi=300)
plt.close()

print("RF learning curve saved: results/rf/loss.png")
