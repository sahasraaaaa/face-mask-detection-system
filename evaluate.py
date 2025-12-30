"""
Model Evaluation Script
Evaluate trained model performance on test dataset
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import DataPreprocessor
import os
import sys

class ModelEvaluator:
    def __init__(self, model_path):
        """
        Initialize model evaluator

        Args:
            model_path: Path to trained model
        """
        self.model_path = model_path
        self.model = None
        self.class_labels = ['with_mask', 'without_mask']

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

    def evaluate_on_generator(self, data_generator):
        """
        Evaluate model on data generator

        Args:
            data_generator: Data generator for evaluation

        Returns:
            loss, accuracy, predictions, true_labels
        """
        print("\nEvaluating model...")

        # Get predictions
        predictions = self.model.predict(data_generator, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)

        # Get true labels
        true_classes = data_generator.classes

        # Evaluate
        loss, accuracy = self.model.evaluate(data_generator, verbose=0)

        return loss, accuracy, predicted_classes, true_classes

    def plot_confusion_matrix(self, true_labels, predicted_labels,
                              save_path='models/confusion_matrix.png'):
        """
        Plot and save confusion matrix

        Args:
            true_labels: True class labels
            predicted_labels: Predicted class labels
            save_path: Path to save plot
        """
        # Compute confusion matrix
        cm = confusion_matrix(true_labels, predicted_labels)

        # Plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_labels,
            yticklabels=self.class_labels
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
        plt.close()

        return cm

    def generate_classification_report(self, true_labels, predicted_labels):
        """
        Generate detailed classification report

        Args:
            true_labels: True class labels
            predicted_labels: Predicted class labels

        Returns:
            Classification report string
        """
        report = classification_report(
            true_labels,
            predicted_labels,
            target_names=self.class_labels,
            digits=4
        )
        return report

    def calculate_metrics(self, cm):
        """
        Calculate additional metrics from confusion matrix

        Args:
            cm: Confusion matrix

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        for i, class_name in enumerate(self.class_labels):
            TP = cm[i, i]
            FP = cm[:, i].sum() - TP
            FN = cm[i, :].sum() - TP
            TN = cm.sum() - TP - FP - FN

            # Calculate metrics
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

            metrics[class_name] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'specificity': specificity
            }

        return metrics

    def evaluate_model(self, test_dir, save_results=True):
        """
        Complete evaluation pipeline

        Args:
            test_dir: Directory containing test data
            save_results: Whether to save results to file

        Returns:
            Dictionary containing all evaluation metrics
        """
        print("=" * 60)
        print("Model Evaluation")
        print("=" * 60)

        # Load model
        if not self.load_model():
            return None

        # Create test data generator
        print("\nLoading test data...")
        preprocessor = DataPreprocessor(img_size=(224, 224), batch_size=32)

        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )

        print(f"Test samples: {test_generator.samples}")
        print(f"Classes: {test_generator.class_indices}")

        # Evaluate
        loss, accuracy, predicted_labels, true_labels = self.evaluate_on_generator(
            test_generator
        )

        # Results
        print("\n" + "=" * 60)
        print("Evaluation Results")
        print("=" * 60)
        print(f"Loss: {loss:.4f}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

        # Confusion matrix
        print("\nGenerating confusion matrix...")
        cm = self.plot_confusion_matrix(true_labels, predicted_labels)

        # Classification report
        print("\nClassification Report:")
        print("-" * 60)
        report = self.generate_classification_report(true_labels, predicted_labels)
        print(report)

        # Additional metrics
        print("\nDetailed Metrics:")
        print("-" * 60)
        metrics = self.calculate_metrics(cm)

        for class_name, class_metrics in metrics.items():
            print(f"\n{class_name}:")
            for metric_name, metric_value in class_metrics.items():
                print(f"  {metric_name}: {metric_value:.4f}")

        # Save results
        if save_results:
            results_path = 'models/evaluation_results.txt'
            with open(results_path, 'w') as f:
                f.write("=" * 60 + "\n")
                f.write("Model Evaluation Results\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Model: {self.model_path}\n")
                f.write(f"Test Dataset: {test_dir}\n")
                f.write(f"Test Samples: {test_generator.samples}\n\n")
                f.write(f"Loss: {loss:.4f}\n")
                f.write(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
                f.write("Classification Report:\n")
                f.write("-" * 60 + "\n")
                f.write(report + "\n\n")
                f.write("Detailed Metrics:\n")
                f.write("-" * 60 + "\n")

                for class_name, class_metrics in metrics.items():
                    f.write(f"\n{class_name}:\n")
                    for metric_name, metric_value in class_metrics.items():
                        f.write(f"  {metric_name}: {metric_value:.4f}\n")

            print(f"\nResults saved to {results_path}")

        print("\n" + "=" * 60)

        return {
            'loss': loss,
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'classification_report': report,
            'metrics': metrics
        }

def main():
    """
    Main function
    """
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate Face Mask Detection Model')
    parser.add_argument(
        '--model',
        type=str,
        default='saved_models/mask_detector_final.h5',
        help='Path to trained model'
    )
    parser.add_argument(
        '--test-dir',
        type=str,
        required=True,
        help='Path to test dataset directory'
    )

    args = parser.parse_args()

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        sys.exit(1)

    # Check if test directory exists
    if not os.path.exists(args.test_dir):
        print(f"Error: Test directory not found at {args.test_dir}")
        sys.exit(1)

    # Evaluate
    evaluator = ModelEvaluator(args.model)
    results = evaluator.evaluate_model(args.test_dir)

if __name__ == "__main__":
    main()
