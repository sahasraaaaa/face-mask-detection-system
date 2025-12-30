"""
Data Preprocessing and Augmentation Pipeline for Face Mask Detection
Handles image preprocessing with data augmentation for varying lighting and face orientations
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import cv2
import os

class DataPreprocessor:
    def __init__(self, img_size=(224, 224), batch_size=32):
        """
        Initialize data preprocessor with image size and batch size

        Args:
            img_size: Target image dimensions (width, height)
            batch_size: Number of images per batch
        """
        self.img_size = img_size
        self.batch_size = batch_size

    def create_data_generators(self, train_dir, validation_split=0.2):
        """
        Create data generators with augmentation for training

        Args:
            train_dir: Directory containing training data
            validation_split: Fraction of data to use for validation

        Returns:
            train_generator, validation_generator
        """
        # Data augmentation for training - handles varying lighting and orientations
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=20,
            zoom_range=0.15,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            horizontal_flip=True,
            fill_mode="nearest",
            validation_split=validation_split,
            brightness_range=[0.8, 1.2]  # Handle varying lighting conditions
        )

        # Training data generator
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )

        # Validation data generator
        validation_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )

        return train_generator, validation_generator

    def preprocess_image(self, image_path):
        """
        Preprocess a single image for prediction

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed image array
        """
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)
        return img

    def preprocess_frame(self, frame):
        """
        Preprocess a video frame for real-time detection

        Args:
            frame: Video frame from webcam

        Returns:
            Preprocessed frame array
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, self.img_size)
        frame_preprocessed = preprocess_input(frame_resized)
        frame_preprocessed = np.expand_dims(frame_preprocessed, axis=0)
        return frame_preprocessed

    def load_and_preprocess_dataset(self, data_dir):
        """
        Load and preprocess entire dataset

        Args:
            data_dir: Directory containing dataset

        Returns:
            X_train, y_train arrays
        """
        images = []
        labels = []

        # Get class names from directory structure
        class_names = sorted(os.listdir(data_dir))

        for label, class_name in enumerate(class_names):
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                try:
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, self.img_size)
                    img = preprocess_input(img)

                    images.append(img)
                    labels.append(label)
                except Exception as e:
                    print(f"Error loading {img_path}: {str(e)}")

        X = np.array(images)
        y = tf.keras.utils.to_categorical(labels, num_classes=len(class_names))

        return X, y, class_names

if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor(img_size=(224, 224), batch_size=32)

    # Check if dataset directory exists
    if os.path.exists('dataset'):
        print("Dataset directory found")
        train_gen, val_gen = preprocessor.create_data_generators('dataset')
        print(f"Training samples: {train_gen.samples}")
        print(f"Validation samples: {val_gen.samples}")
        print(f"Classes: {train_gen.class_indices}")
    else:
        print("Please add your dataset to the 'dataset' directory")
        print("Structure: dataset/with_mask/ and dataset/without_mask/")
