import h5py
import numpy as np


def load_dataset(train_path="data/train_signs.h5", test_path="data/test_signs.h5"):
    """
    Loads the hand sign dataset from HDF5 files.
    """

    with h5py.File(train_path, "r") as train_dataset:
        X_train = np.array(train_dataset["train_set_x"][:])
        Y_train = np.array(train_dataset["train_set_y"][:])

    with h5py.File(test_path, "r") as test_dataset:
        X_test = np.array(test_dataset["test_set_x"][:])
        Y_test = np.array(test_dataset["test_set_y"][:])
        classes = np.array(test_dataset["list_classes"][:])

    Y_train = Y_train.reshape((1, Y_train.shape[0]))
    Y_test = Y_test.reshape((1, Y_test.shape[0]))

    return X_train, Y_train, X_test, Y_test, classes
