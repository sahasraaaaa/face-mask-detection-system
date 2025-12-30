"""
Face Mask Detection on Static Images
Deployed model for detection on static images using OpenCV
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from data_preprocessing import DataPreprocessor
import os
import sys
import argparse

class ImageFaceMaskDetector:
    def __init__(self, model_path, confidence_threshold=0.5):
        """
        Initialize image face mask detector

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

    def detect_faces(self, image):
        """
        Detect faces in the image using Haar Cascade

        Args:
            image: Input image

        Returns:
            List of face bounding boxes
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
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

    def draw_prediction(self, image, x, y, w, h, label, confidence):
        """
        Draw bounding box and prediction on image

        Args:
            image: Input image
            x, y, w, h: Bounding box coordinates
            label: Prediction label
            confidence: Prediction confidence
        """
        # Choose color based on label
        color = self.colors.get(label, (255, 255, 255))

        # Draw bounding box
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)

        # Prepare label text
        text = f"{label}: {confidence*100:.2f}%"

        # Calculate text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )

        # Draw background rectangle for text
        cv2.rectangle(
            image,
            (x, y - text_height - 15),
            (x + text_width, y),
            color,
            -1
        )

        # Draw text
        cv2.putText(
            image,
            text,
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    def process_image(self, image_path, output_path=None, display=True):
        """
        Process a single image

        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
            display: Whether to display the result

        Returns:
            Processed image, number of faces detected
        """
        # Load image
        image = cv2.imread(image_path)

        if image is None:
            print(f"Error: Could not load image from {image_path}")
            return None, 0

        print(f"\nProcessing: {image_path}")
        print(f"Image size: {image.shape[1]}x{image.shape[0]}")

        # Detect faces
        faces = self.detect_faces(image)
        num_faces = len(faces)

        print(f"Faces detected: {num_faces}")

        # Process each detected face
        results = []
        for i, (x, y, w, h) in enumerate(faces):
            # Extract face region
            face_frame = image[y:y+h, x:x+w]

            # Predict mask
            label, confidence = self.predict_mask(face_frame)

            print(f"  Face {i+1}: {label} ({confidence*100:.2f}%)")
            results.append((label, confidence))

            # Draw prediction if confidence is above threshold
            if confidence >= self.confidence_threshold:
                self.draw_prediction(image, x, y, w, h, label, confidence)

        # Save output image
        if output_path:
            cv2.imwrite(output_path, image)
            print(f"Output saved to: {output_path}")

        # Display image
        if display:
            # Resize for display if image is too large
            max_width = 1200
            height, width = image.shape[:2]

            if width > max_width:
                ratio = max_width / width
                new_width = max_width
                new_height = int(height * ratio)
                image_display = cv2.resize(image, (new_width, new_height))
            else:
                image_display = image

            cv2.imshow('Face Mask Detection', image_display)
            print("\nPress any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return image, num_faces

    def process_directory(self, input_dir, output_dir=None):
        """
        Process all images in a directory

        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save output images (optional)
        """
        # Create output directory if specified
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Get list of image files
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [
            f for f in os.listdir(input_dir)
            if os.path.splitext(f)[1].lower() in valid_extensions
        ]

        if not image_files:
            print(f"No images found in {input_dir}")
            return

        print(f"\nFound {len(image_files)} images to process")
        print("=" * 60)

        total_faces = 0
        processed_images = 0

        for img_file in image_files:
            input_path = os.path.join(input_dir, img_file)
            output_path = None

            if output_dir:
                output_path = os.path.join(output_dir, f"detected_{img_file}")

            _, num_faces = self.process_image(
                input_path,
                output_path,
                display=False
            )

            if num_faces is not None:
                total_faces += num_faces
                processed_images += 1

        print("=" * 60)
        print(f"\nProcessing complete!")
        print(f"Images processed: {processed_images}")
        print(f"Total faces detected: {total_faces}")

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(
        description='Face Mask Detection on Static Images'
    )
    parser.add_argument(
        '--image',
        type=str,
        help='Path to input image'
    )
    parser.add_argument(
        '--dir',
        type=str,
        help='Path to directory containing images'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Path to save output (file or directory)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='saved_models/mask_detector_final.h5',
        help='Path to trained model'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.5,
        help='Confidence threshold (0.0-1.0)'
    )
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Do not display results'
    )

    args = parser.parse_args()

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        print("\nPlease train the model first by running:")
        print("  python train.py")
        sys.exit(1)

    # Initialize detector
    print("=" * 60)
    print("Face Mask Detection - Static Images")
    print("=" * 60)

    detector = ImageFaceMaskDetector(
        model_path=args.model,
        confidence_threshold=args.confidence
    )

    # Load model
    if not detector.load_model():
        sys.exit(1)

    # Process image or directory
    if args.image:
        detector.process_image(
            args.image,
            args.output,
            display=not args.no_display
        )
    elif args.dir:
        detector.process_directory(args.dir, args.output)
    else:
        print("\nError: Please specify --image or --dir")
        print("\nExamples:")
        print("  python detect_image.py --image path/to/image.jpg")
        print("  python detect_image.py --image path/to/image.jpg --output result.jpg")
        print("  python detect_image.py --dir path/to/images --output path/to/output")
        sys.exit(1)

if __name__ == "__main__":
    main()
