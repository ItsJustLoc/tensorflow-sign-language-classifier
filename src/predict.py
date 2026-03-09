import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

def preprocess_image(image_path):

    img = Image.open(image_path).resize((64, 64))
    img = np.array(img)

    img = img.reshape(1, -1) / 255.0

    return img

def predict(image_path):

    model = load_model("outputs/sign_model.keras")

    img = preprocess_image(image_path)

    prediction = model.predict(img)

    predicted_class = np.argmax(prediction)
    confidence = prediction[0][predicted_class]

    print("Predicted class:", predicted_class)
    print("Confidence:", round(float(confidence), 4))

if __name__ == "__main__":
    predict("assets/thumbs_up.jpg")

