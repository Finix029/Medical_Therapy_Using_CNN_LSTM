import sys
import os
import numpy as np
import tensorflow as tf
from PIL import Image

# Path to the model (adjust if needed)
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../public/Emo0.1.h5'))

# Example usage: python test_model.py path_to_image.jpg

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        sys.exit(1)
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    return model

def preprocess_image(image_path):
    img = Image.open(image_path).convert('L')  # grayscale
    img = img.resize((48, 48))
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1, 48, 48, 1)
    return arr

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_model.py path_to_image.jpg")
        sys.exit(1)
    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        sys.exit(1)
    model = load_model()
    arr = preprocess_image(image_path)
    preds = model.predict(arr)
    print("Raw model output:", preds)
    emotion_labels = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
    idx = int(np.argmax(preds[0]))
    print(f"Predicted emotion: {emotion_labels[idx]} (index {idx})")
    print("Probabilities:")
    for i, label in enumerate(emotion_labels):
        print(f"  {label}: {preds[0][i]:.4f}")

if __name__ == "__main__":
    main()
