"""
Real-time Face Mask Detection using Webcam Feed
Deployed model for real-time detection using OpenCV
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from data_preprocessing import DataPreprocessor
import time

class RealtimeFaceMaskDetector:
    def __init__(self, model_path, confidence_threshold=0.5):
        """
        Initialize real-time face mask detector

        Args:
            model_path: Path to trained model
            confidence_threshold: Minimum confidence for predictions
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.preprocessor = DataPreprocessor(img_size=(224, 224))
        self.class_labels = ['with_mask', 'without_mask']
        self.colors = {
            'with_mask': (0, 255, 0),  # Green
            'without_mask': (0, 0, 255)  # Red
        }

        # Load face detection cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # Performance metrics
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()

    def load_model(self):
        """
        Load the trained model
        """
        try:
            self.model = load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False

    def detect_faces(self, frame):
        """
        Detect faces in the frame using Haar Cascade

        Args:
            frame: Input video frame

        Returns:
            List of face bounding boxes
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces

    def predict_mask(self, face_frame):
        """
        Predict if face has mask

        Args:
            face_frame: Cropped face region

        Returns:
            label, confidence
        """
        # Preprocess face frame
        face_preprocessed = self.preprocessor.preprocess_frame(face_frame)

        # Make prediction
        predictions = self.model.predict(face_preprocessed, verbose=0)[0]
        max_idx = np.argmax(predictions)
        label = self.class_labels[max_idx]
        confidence = predictions[max_idx]

        return label, confidence

    def draw_prediction(self, frame, x, y, w, h, label, confidence):
        """
        Draw bounding box and prediction on frame

        Args:
            frame: Video frame
            x, y, w, h: Bounding box coordinates
            label: Prediction label
            confidence: Prediction confidence
        """
        # Choose color based on label
        color = self.colors.get(label, (255, 255, 255))

        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Prepare label text
        text = f"{label}: {confidence*100:.2f}%"

        # Calculate text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )

        # Draw background rectangle for text
        cv2.rectangle(
            frame,
            (x, y - text_height - 10),
            (x + text_width, y),
            color,
            -1
        )

        # Draw text
        cv2.putText(
            frame,
            text,
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    def calculate_fps(self):
        """
        Calculate current FPS
        """
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time

        if elapsed_time > 1:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()

    def draw_info_panel(self, frame):
        """
        Draw information panel on frame

        Args:
            frame: Video frame
        """
        # Panel background
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 80), (255, 255, 255), 2)

        # FPS
        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Instructions
        cv2.putText(
            frame,
            "Press 'q' to quit",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    def run(self, camera_index=0, frame_width=640, frame_height=480):
        """
        Run real-time detection

        Args:
            camera_index: Camera device index
            frame_width: Frame width
            frame_height: Frame height
        """
        # Load model
        if not self.load_model():
            return

        # Initialize webcam
        print(f"Initializing camera (index: {camera_index})...")
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

        print("=" * 60)
        print("Real-time Face Mask Detection")
        print("=" * 60)
        print("Press 'q' to quit")
        print("=" * 60)

        while True:
            # Read frame
            ret, frame = cap.read()

            if not ret:
                print("Error: Failed to capture frame")
                break

            # Detect faces
            faces = self.detect_faces(frame)

            # Process each detected face
            for (x, y, w, h) in faces:
                # Extract face region
                face_frame = frame[y:y+h, x:x+w]

                # Predict mask
                label, confidence = self.predict_mask(face_frame)

                # Draw prediction if confidence is above threshold
                if confidence >= self.confidence_threshold:
                    self.draw_prediction(frame, x, y, w, h, label, confidence)

            # Calculate and display FPS
            self.calculate_fps()
            self.draw_info_panel(frame)

            # Display frame
            cv2.imshow('Face Mask Detection', frame)

            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\nDetection stopped")

def main():
    """
    Main function
    """
    import os
    import sys

    # Model path
    model_path = 'saved_models/mask_detector_final.h5'

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("\nPlease train the model first by running:")
        print("  python train.py")
        sys.exit(1)

    # Configuration
    CAMERA_INDEX = 0
    CONFIDENCE_THRESHOLD = 0.5
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480

    # Initialize detector
    detector = RealtimeFaceMaskDetector(
        model_path=model_path,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )

    # Run detection
    detector.run(
        camera_index=CAMERA_INDEX,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT
    )

if __name__ == "__main__":
    main()
