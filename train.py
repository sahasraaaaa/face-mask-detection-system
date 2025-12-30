"""
Training Script for Face Mask Detection Model
Combines data preprocessing and model architecture for training
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from data_preprocessing import DataPreprocessor
from model import FaceMaskDetector

def plot_training_history(history, save_path='models/training_history.png'):
    """
    Plot and save training history

    Args:
        history: Training history object
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Plot loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()

def main():
    """
    Main training function
    """
    print("=" * 60)
    print("Face Mask Detection Training Pipeline")
    print("=" * 60)

    # Configuration
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 1e-4
    VALIDATION_SPLIT = 0.2
    DATASET_DIR = 'dataset'

    # Check if dataset exists
    if not os.path.exists(DATASET_DIR):
        print(f"\nError: Dataset directory '{DATASET_DIR}' not found!")
        print("\nPlease organize your dataset as follows:")
        print(f"  {DATASET_DIR}/")
        print("    ├── with_mask/")
        print("    │   ├── image1.jpg")
        print("    │   ├── image2.jpg")
        print("    │   └── ...")
        print("    └── without_mask/")
        print("        ├── image1.jpg")
        print("        ├── image2.jpg")
        print("        └── ...")
        return

    # Initialize data preprocessor
    print("\n[1/5] Initializing data preprocessor...")
    preprocessor = DataPreprocessor(img_size=IMG_SIZE, batch_size=BATCH_SIZE)

    # Create data generators
    print("\n[2/5] Creating data generators with augmentation...")
    train_gen, val_gen = preprocessor.create_data_generators(
        DATASET_DIR,
        validation_split=VALIDATION_SPLIT
    )

    print(f"\nDataset Information:")
    print(f"  Training samples: {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")
    print(f"  Classes: {train_gen.class_indices}")
    print(f"  Batch size: {BATCH_SIZE}")

    # Build model
    print("\n[3/5] Building Face Mask Detection model...")
    detector = FaceMaskDetector(img_size=IMG_SIZE, num_classes=2)
    model = detector.build_model(learning_rate=LEARNING_RATE)

    print("\nModel Architecture:")
    print(f"  Base Model: MobileNetV2 (Transfer Learning)")
    print(f"  Input Shape: {IMG_SIZE + (3,)}")
    print(f"  Output Classes: {len(train_gen.class_indices)}")
    print(f"  Total Parameters: {model.count_params():,}")

    # Train model
    print(f"\n[4/5] Training model for {EPOCHS} epochs...")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Optimizer: Adam")
    print(f"  Loss Function: Categorical Crossentropy")
    print("\nTraining started at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("-" * 60)

    history = detector.train(
        train_gen,
        val_gen,
        epochs=EPOCHS
    )

    print("\nTraining completed at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # Evaluate final performance
    print("\n[5/5] Evaluating model performance...")
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]

    print("\nFinal Performance Metrics:")
    print(f"  Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
    print(f"  Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
    print(f"  Training Loss: {final_train_loss:.4f}")
    print(f"  Validation Loss: {final_val_loss:.4f}")

    # Save final model
    final_model_path = 'saved_models/mask_detector_final.h5'
    detector.save_model(final_model_path)

    # Plot and save training history
    plot_training_history(history)

    # Optional: Fine-tuning
    print("\n" + "=" * 60)
    response = input("\nDo you want to perform fine-tuning? (y/n): ").lower()

    if response == 'y':
        FINE_TUNE_EPOCHS = 10
        print(f"\nFine-tuning model for {FINE_TUNE_EPOCHS} additional epochs...")

        history_fine = detector.fine_tune(
            train_gen,
            val_gen,
            epochs=FINE_TUNE_EPOCHS
        )

        # Plot fine-tuning history
        plot_training_history(history_fine, 'models/finetuning_history.png')

        # Final evaluation after fine-tuning
        final_val_acc_ft = history_fine.history['val_accuracy'][-1]
        print(f"\nFinal Validation Accuracy (after fine-tuning): {final_val_acc_ft:.4f} ({final_val_acc_ft*100:.2f}%)")

    print("\n" + "=" * 60)
    print("Training Pipeline Completed Successfully!")
    print("=" * 60)
    print(f"\nModel saved at: {final_model_path}")
    print("\nNext Steps:")
    print("  1. Run 'python detect_image.py' to test on static images")
    print("  2. Run 'python detect_webcam.py' for real-time detection")
    print("=" * 60)

if __name__ == "__main__":
    main()
