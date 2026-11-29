# Indian Sign Language (ISL) Recognition System

## 1. Project Description

The Indian Sign Language (ISL) Recognition System is a Machine Learning and Deep Learning-based application designed to recognize hand gestures representing English alphabets (A–Z) and digits (1–9).

The project implements and compares three classification models:

- **Convolutional Neural Network (CNN):** Recognizes hand gestures using image-based inputs.
- **Multi-Layer Perceptron (MLP):** Classifies gestures using extracted hand landmark features.
- **Random Forest (RF):** Performs gesture classification using hand landmark features.

MediaPipe is used for hand detection and landmark extraction, while OpenCV is used for image processing and real-time webcam recognition.

The system supports 35 gesture classes and displays the predicted sign along with its confidence score during webcam recognition.

## 2. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| TensorFlow 2.16.2 | CNN and MLP implementation |
| MediaPipe 0.10.21 | Hand detection and landmark extraction |
| OpenCV 4.11 | Image processing and webcam access |
| NumPy 1.26.4 | Numerical computations |
| Scikit-learn | Machine Learning and model evaluation |
| Matplotlib | Graphs and result visualization |
| Joblib | Saving and loading the Random Forest model |

## 3. System Requirements

- Python 3.11
- Minimum 8 GB RAM recommended
- Webcam for real-time recognition
- macOS, Windows or Linux
- Sufficient disk space for the dataset and trained models
- Internet connection for installing dependencies and obtaining the dataset

## 4. Installation and Setup

### Step 1: Prepare the Project Folder

Place the complete project folder on your computer.

Open a terminal and navigate to the project directory:

```bash
cd path/to/Sign_langunage_dectector-main
```

Replace the path with the actual location of the project folder.

### Step 2: Create a Virtual Environment

Create an isolated Python environment:

```bash
python3.11 -m venv venv
```

Activate the environment.

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### Step 3: Install Required Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Verify the installation:

```bash
python --version
pip list
```

## 5. Dataset Setup

The project uses an ISL image dataset containing approximately 42,000 images across 35 classes.

The classes include:

- Digits: 1–9
- English alphabets: A–Z
- Image dimensions: 128 × 128 pixels
- Image format: JPEG
- Images per class: approximately 1,200

Obtain the dataset separately and place it inside the project directory in the following structure:

```text
raw/
├── 1/
├── 2/
├── 3/
├── ...
├── 9/
├── A/
├── B/
├── C/
├── ...
└── Z/
```

Each folder must contain the corresponding gesture images.

The dataset must be available before running CNN training or landmark extraction.

## 6. Training the Models

Activate the virtual environment before executing the training scripts.

### A. CNN Training

Run:

```bash
python training/train_cnn_v2.py
```

This script performs image preprocessing, hand detection, model training and evaluation.

The trained model and evaluation results are saved in the respective `model/` and `results/` directories.

### B. Landmark Extraction

For MLP and Random Forest, the landmark dataset must be generated first.

Run:

```bash
python training/extract_landmarks.py
```

This generates the landmark dataset:

```text
training/landmarks.csv
```

### C. MLP Training

Run:

```bash
python training/train_mlp_history.py
```

This script trains the MLP model, evaluates its performance and saves the trained model and evaluation results.

### D. Random Forest Training

Run:

```bash
python training/train_classifier.py
```

This trains the Random Forest classifier using the extracted hand landmark features.

## 7. Real-Time Webcam Recognition

After training the models, execute the corresponding webcam script.

### CNN V2 Recognition

```bash
python training/test_cnn_v2_webcam.py
```

### MLP Recognition

```bash
python training/test_mlp_webcam.py
```

### Random Forest Recognition

```bash
python training/test_webcam.py
```

**Instructions:**

1. Allow webcam access when prompted.
2. Position your hand or hands clearly in front of the camera.
3. Perform an ISL gesture.
4. View the predicted class and confidence score.
5. Press `Q` to close the webcam window.

The required trained model files must be available before running webcam recognition.

## 8. Model Evaluation

The Random Forest evaluation script can be executed using:

```bash
python training/evaluate_rf.py
```

The combined model evaluation script can be executed using:

```bash
python training/evaluate_models.py
```

The evaluation includes:

- Test accuracy
- Test loss
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

## 9. Project Folder Structure

```text
Sign_langunage_dectector-main/
│
├── raw/
│   ├── 1/
│   ├── 2/
│   ├── ...
│   └── Z/
│
├── model/
│   ├── cnn_classifier_v2/
│   ├── mlp_classifier/
│   └── keypoint_classifier/
│
├── training/
│   ├── train_cnn_v2.py
│   ├── train_mlp.py
│   ├── train_mlp_history.py
│   ├── train_classifier.py
│   ├── extract_landmarks.py
│   ├── test_cnn_v2_webcam.py
│   ├── test_mlp_webcam.py
│   ├── test_webcam.py
│   ├── evaluate_rf.py
│   └── landmarks.csv
│
├── results/
│   ├── cnn/
│   ├── cnn_v2/
│   ├── mlp/
│   └── rf/
│
├── requirements.txt
└── README.md
```

## 10. Main Project Files

| File | Description |
|---|---|
| `train_cnn_v2.py` | Trains the CNN model |
| `train_mlp_history.py` | Trains the MLP model and saves training results |
| `train_classifier.py` | Trains the Random Forest model |
| `extract_landmarks.py` | Extracts hand landmark features |
| `test_cnn_v2_webcam.py` | Performs CNN-based webcam recognition |
| `test_mlp_webcam.py` | Performs MLP-based webcam recognition |
| `test_webcam.py` | Performs Random Forest webcam recognition |
| `evaluate_rf.py` | Evaluates the Random Forest model |
| `evaluate_models.py` | Evaluates the available models |

## 11. Experimental Results

The models were evaluated using the same reported test metrics from the project experiments.

| Model | Test Accuracy |
|---|---:|
| CNN V2 | 98.65% |
| MLP | 99.93% |
| Random Forest | 99.98% |

Random Forest achieved the highest test accuracy, followed by MLP and CNN V2.

## 12. Running the Application

To run the complete project on another system:

1. Prepare the project folder.
2. Install Python 3.11.
3. Create and activate a virtual environment.
4. Install dependencies using `requirements.txt`.
5. Place the dataset in the required directory.
6. Extract hand landmarks for MLP and Random Forest.
7. Train the required models or place the existing trained model files in their respective directories.
8. Run the corresponding webcam recognition script.

**Note:** The dataset and trained model files must be provided separately if they are not included in the project folder. Webcam recognition requires the appropriate pretrained model files.
