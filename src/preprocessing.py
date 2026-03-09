import numpy as np

def normalize_images(X):
    """
    Normalizes images to [0,1]
    """

    X_flat = X.reshape(X.shape[0], -1).T
    X_norm = X_flat / 255.0

    return X_norm

def one_hot_encode(Y, num_classes):
    """
    Converts labels to one-hot vectors.
    """

    return np.eye(num_classes)[Y.reshape(-1)].T
