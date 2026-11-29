
import os
import joblib
import numpy as np

class KeyPointClassifier:
    def __init__(self):
        model_path = os.path.join(
            os.path.dirname(__file__),
            "classifier.pkl"
        )
        self.model = joblib.load(model_path)

    def __call__(self, landmark_list):
        landmarks = np.asarray(landmark_list, dtype=np.float32).reshape(1, -1)
        prediction = self.model.predict(landmarks)
        return int(prediction[0])
