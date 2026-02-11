import sys
import os
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2

# Path to the model in the public folder
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../public/Emo0.1.h5'))

# Emotion labels (adjust if your model uses different order)
emotion_labels = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        sys.exit(1)
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    return model

def preprocess_image(img):
    # img: numpy array, BGR (from OpenCV)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (48, 48))
    arr = img.astype('float32') / 255.0
    arr = arr.reshape(1, 48, 48, 1)
    return arr

def main():
    print("Opening webcam. Press SPACE to capture, ESC to exit.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        sys.exit(1)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break
        cv2.imshow('Press SPACE to capture', frame)
        key = cv2.waitKey(1)
        if key % 256 == 27:  # ESC
            print("Escape hit, closing...")
            break
        elif key % 256 == 32:  # SPACE
            img = frame
            break
    cap.release()
    cv2.destroyAllWindows()
    if 'img' not in locals():
        print("No image captured.")
        sys.exit(1)
    model = load_model()
    arr = preprocess_image(img)
    preds = model.predict(arr)
    print("Raw model output:", preds)
    idx = int(np.argmax(preds[0]))
    print(f"Predicted emotion: {emotion_labels[idx]} (index {idx})")
    print("Probabilities:")
    for i, label in enumerate(emotion_labels):
        print(f"  {label}: {preds[0][i]:.4f}")

if __name__ == "__main__":
    try:
        import cv2
    except ImportError:
        print("You need opencv-python installed. Run: pip install opencv-python")
        sys.exit(1)
    main()
