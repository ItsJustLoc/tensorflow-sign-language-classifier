import os
import random
import numpy as np
import tensorflow as tf

from tensorflow.keras.callbacks import EarlyStopping

from data_loader import load_dataset
from preprocessing import normalize_images, one_hot_encode
from model import build_model
from plot_utils import plot_training_curves

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

def train():
    os.makedirs("outputs", exist_ok=True)

    X_train, Y_train, X_test, Y_test, classes = load_dataset()

    X_train = normalize_images(X_train)
    X_test = normalize_images(X_test)

    Y_train = one_hot_encode(Y_train, len(classes))
    Y_test = one_hot_encode(Y_test, len(classes))

    input_dim = X_train.shape[0]

    model = build_model(input_dim, len(classes))

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=30,
        restore_best_weights=True
        )

    history = model.fit(
            X_train.T,
            Y_train.T,
            epochs=300,
            batch_size=32,
            validation_data=(X_test.T, Y_test.T),
            callbacks=[early_stopping],
            verbose=1,
            )

    model.save("outputs/sign_model.keras")
    print("Saved model to outputs/sign_model.keras")

    plot_training_curves(history, "outputs/training_curves.png")


if __name__ == "__main__":
    train()
