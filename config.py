"""
Configuration file for Face Mask Detection System
Centralized configuration for easy parameter tuning
"""

import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
SAVED_MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')

# Model Configuration
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_WIDTH, IMG_HEIGHT)
NUM_CLASSES = 2
CLASS_LABELS = ['with_mask', 'without_mask']

# Training Configuration
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2

# Fine-tuning Configuration
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LEARNING_RATE = 1e-5
UNFREEZE_LAYERS = 100

# Data Augmentation Parameters
ROTATION_RANGE = 20
ZOOM_RANGE = 0.15
WIDTH_SHIFT_RANGE = 0.2
HEIGHT_SHIFT_RANGE = 0.2
SHEAR_RANGE = 0.15
BRIGHTNESS_RANGE = [0.8, 1.2]
HORIZONTAL_FLIP = True

# Detection Configuration
CONFIDENCE_THRESHOLD = 0.5
FACE_DETECTION_SCALE_FACTOR = 1.1
FACE_DETECTION_MIN_NEIGHBORS = 5
FACE_DETECTION_MIN_SIZE = (60, 60)

# Webcam Configuration
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Colors (BGR format for OpenCV)
COLOR_WITH_MASK = (0, 255, 0)  # Green
COLOR_WITHOUT_MASK = (0, 0, 255)  # Red
COLOR_TEXT_BG = (0, 0, 0)  # Black
COLOR_TEXT = (255, 255, 255)  # White

# Model Paths
MODEL_CHECKPOINT_PATH = os.path.join(SAVED_MODELS_DIR, 'mask_detector.h5')
MODEL_FINAL_PATH = os.path.join(SAVED_MODELS_DIR, 'mask_detector_final.h5')
MODEL_FINETUNED_PATH = os.path.join(SAVED_MODELS_DIR, 'mask_detector_finetuned.h5')

# Create directories if they don't exist
for directory in [DATASET_DIR, MODELS_DIR, SAVED_MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)
