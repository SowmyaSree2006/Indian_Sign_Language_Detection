
import os
import csv
import json
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    classification_report,
    confusion_matrix
)

DATA_PATH = "training/landmarks.csv"
MODEL_PATH = "model/keypoint_classifier/classifier.pkl"
RESULT_PATH = "results/rf"

os.makedirs(RESULT_PATH, exist_ok=True)

data = []
labels = []

print("Loading dataset...")

with open(DATA_PATH, "r") as f:
    reader = csv.reader(f)

    for row in reader:
        if len(row) != 85:
            continue

        labels.append(int(row[0]))
        data.append([float(value) for value in row[1:]])

X = np.array(data, dtype=np.float32)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Loading saved Random Forest model...")

model = joblib.load(MODEL_PATH)

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_probabilities = model.predict_proba(X_train)
test_probabilities = model.predict_proba(X_test)

train_accuracy = accuracy_score(y_train, train_predictions)
test_accuracy = accuracy_score(y_test, test_predictions)

test_precision = precision_score(
    y_test, test_predictions,
    average="weighted", zero_division=0
)

test_recall = recall_score(
    y_test, test_predictions,
    average="weighted", zero_division=0
)

test_f1 = f1_score(
    y_test, test_predictions,
    average="weighted", zero_division=0
)

train_loss = log_loss(
    y_train, train_probabilities, labels=model.classes_
)

test_loss = log_loss(
    y_test, test_probabilities, labels=model.classes_
)

print("\n========== RANDOM FOREST EVALUATION ==========")
print("Training Accuracy:", round(train_accuracy * 100, 2), "%")
print("Training Log Loss:", round(train_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Log Loss:", round(test_loss, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1 Score:", round(test_f1, 4))

report = classification_report(
    y_test,
    test_predictions,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(os.path.join(RESULT_PATH, "classification_report.txt"), "w") as f:
    f.write(report)

matrix = confusion_matrix(y_test, test_predictions)

np.save(
    os.path.join(RESULT_PATH, "confusion_matrix.npy"),
    matrix
)

metrics = {
    "training_accuracy": float(train_accuracy),
    "training_log_loss": float(train_loss),
    "test_accuracy": float(test_accuracy),
    "test_log_loss": float(test_loss),
    "precision_weighted": float(test_precision),
    "recall_weighted": float(test_recall),
    "f1_weighted": float(test_f1),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test))
}

with open(os.path.join(RESULT_PATH, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

print("\nResults saved in:", RESULT_PATH)
