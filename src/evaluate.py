from tensorflow.keras.models import load_model
from data_loader import load_dataset
from preprocessing import normalize_images, one_hot_encode

def evaluate():

    model = load_model("outputs/sign_model.keras")

    X_train, Y_train, X_test, Y_test, classes = load_dataset()

    X_test = normalize_images(X_test)
    Y_test = one_hot_encode(Y_test, len(classes))

    loss, accuracy = model.evaluate(X_test.T, Y_test.T)
    
    print("Test loss:", loss)
    print("Test accuracy:", accuracy)

if __name__ == "__main__":
    evaluate()
