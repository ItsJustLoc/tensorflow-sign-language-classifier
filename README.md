# TensorFlow Sign Language Classifier

A modular TensorFlow machine learning project that trains a neural network to classify hand sign images into six categories. The project demonstrates a complete ML pipeline including data loading, preprocessing, model training, evaluation, prediction, and visualization of training behavior.

---

## Project Overview

This project builds a neural network classifier for a **6-class hand sign image dataset** using TensorFlow and Keras. The repository is structured like a production-style ML project rather than a Jupyter notebook experiment.

The pipeline includes:

* Dataset loading from HDF5
* Image normalization and preprocessing
* Neural network training
* Early stopping to prevent overfitting
* Model evaluation on a test dataset
* Image prediction for new samples
* Visualization of training and validation curves

The trained model achieves approximately:

**Test Accuracy: ~82.5%**

![Training Curves](outputs/training_curves.png)

---

## Repository Structure

```
tensorflow-sign-language-classifier
│
├── assets/
│   └── my.png                # Example image for prediction
│
├── data/
│   ├── train_signs.h5
│   └── test_signs.h5
│
├── outputs/
│   ├── sign_model.keras
│   └── training_curves.png
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── plot_utils.py
│
├── requirements.txt
└── README.md
```

---

## Model Architecture

The model is a feedforward neural network implemented using TensorFlow Keras:

```
Input Layer (flattened image)

Dense (128 units, ReLU)
Dense (64 units, ReLU)
Dense (6 units, Softmax)
```

The network is trained using:

* **Optimizer:** Adam
* **Loss:** Categorical Cross Entropy
* **Batch size:** 32
* **Early stopping:** enabled to prevent overfitting

---

## Training Behavior

The training process is visualized using accuracy and loss curves.

![Training Curves](outputs/training_curves.png)

Observations:

* The model learns quickly during the first 20–30 epochs.
* Validation accuracy stabilizes around **75–82%**.
* After ~30 epochs, validation loss begins fluctuating while training loss continues to decrease, indicating the start of overfitting.
* Early stopping restores the best-performing model.

---

## Results

| Metric           | Value      |
| ---------------- | ---------- |
| Test Accuracy    | **~82.5%** |
| Test Loss        | ~0.49      |
| Classes          | 6          |
| Training Samples | 1080       |

This performance is typical for a fully-connected network trained on flattened images. Convolutional neural networks can typically reach higher accuracy on this dataset.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/ItsJustLoc/tensorflow-sign-language-classifier.git
cd tensorflow-sign-language-classifier
```

Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training the Model

Train the neural network:

```bash
python src/train.py
```

Outputs generated:

```
outputs/sign_model.keras
outputs/training_curves.png
```

---

## Evaluating the Model

Evaluate performance on the test dataset:

```bash
python src/evaluate.py
```

Example output:

```
Test loss: 0.487
Test accuracy: 0.825
```

---

## Running a Prediction

Run inference on a new image:

```bash
python src/predict.py
```

Example output:

```
Predicted class: 2
Confidence: 0.94
```

---

## Key Machine Learning Concepts Demonstrated

* Data preprocessing and normalization
* One-hot encoding for classification
* Neural network training with TensorFlow/Keras
* Early stopping to prevent overfitting
* Model serialization and loading
* Evaluation on unseen test data
* Visualization of training dynamics

---

## Possible Improvements

Future improvements could include:

* Convolutional Neural Networks (CNNs) for spatial feature extraction
* Data augmentation
* Optimizer comparison experiments (SGD vs Momentum vs Adam)
* Hyperparameter tuning
* TensorBoard experiment tracking

---

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Matplotlib
* HDF5 (h5py)

