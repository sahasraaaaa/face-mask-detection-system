"""
Data Visualization Utility
Visualize dataset distribution and sample images
"""

import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

def visualize_dataset(dataset_dir='dataset'):
    """
    Visualize dataset statistics and sample images

    Args:
        dataset_dir: Path to dataset directory
    """
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found")
        return

    print("=" * 60)
    print("Dataset Visualization")
    print("=" * 60)

    # Get class directories
    class_dirs = [d for d in os.listdir(dataset_dir)
                  if os.path.isdir(os.path.join(dataset_dir, d))]

    if not class_dirs:
        print("No class directories found in dataset")
        return

    print(f"\nClasses found: {class_dirs}")

    # Count images per class
    class_counts = {}
    sample_images = {}

    for class_name in class_dirs:
        class_path = os.path.join(dataset_dir, class_name)
        image_files = [f for f in os.listdir(class_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        class_counts[class_name] = len(image_files)

        # Get sample images
        sample_images[class_name] = []
        for img_file in image_files[:6]:  # Get up to 6 samples
            img_path = os.path.join(class_path, img_file)
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    sample_images[class_name].append(img)
            except Exception as e:
                print(f"Error loading {img_path}: {str(e)}")

    # Print statistics
    print("\nDataset Statistics:")
    print("-" * 60)
    total_images = sum(class_counts.values())

    for class_name, count in class_counts.items():
        percentage = (count / total_images) * 100
        print(f"  {class_name}: {count} images ({percentage:.2f}%)")

    print(f"\nTotal images: {total_images}")

    # Check balance
    if len(class_counts) == 2:
        counts = list(class_counts.values())
        ratio = max(counts) / min(counts) if min(counts) > 0 else float('inf')

        print(f"\nClass balance ratio: {ratio:.2f}:1")

        if ratio > 1.5:
            print("⚠ Warning: Dataset is imbalanced!")
            print("  Recommendation: Balance classes for better performance")
        else:
            print("✓ Dataset is reasonably balanced")

    # Visualization
    fig = plt.figure(figsize=(16, 10))

    # Plot 1: Class distribution
    ax1 = plt.subplot(2, 1, 1)
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
    bars = ax1.bar(class_counts.keys(), class_counts.values(),
                   color=colors[:len(class_counts)])
    ax1.set_title('Dataset Class Distribution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Class', fontsize=12)
    ax1.set_ylabel('Number of Images', fontsize=12)
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Plot 2: Sample images
    num_classes = len(class_dirs)
    rows = num_classes
    cols = 6

    for i, (class_name, images) in enumerate(sample_images.items()):
        for j, img in enumerate(images[:6]):
            ax = plt.subplot(rows + 1, cols, (i + 1) * cols + j + 1)
            ax.imshow(img)
            ax.axis('off')

            if j == 0:
                ax.set_title(f'{class_name}', fontsize=10, fontweight='bold')

    plt.tight_layout()

    # Save plot
    output_path = 'models/dataset_visualization.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")

    # Show plot
    plt.show()

    print("=" * 60)

def analyze_image_properties(dataset_dir='dataset'):
    """
    Analyze image properties (size, aspect ratio, etc.)

    Args:
        dataset_dir: Path to dataset directory
    """
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found")
        return

    print("\n" + "=" * 60)
    print("Image Properties Analysis")
    print("=" * 60)

    widths = []
    heights = []
    aspect_ratios = []

    class_dirs = [d for d in os.listdir(dataset_dir)
                  if os.path.isdir(os.path.join(dataset_dir, d))]

    for class_name in class_dirs:
        class_path = os.path.join(dataset_dir, class_name)
        image_files = [f for f in os.listdir(class_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        for img_file in image_files:
            img_path = os.path.join(class_path, img_file)
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    h, w = img.shape[:2]
                    widths.append(w)
                    heights.append(h)
                    aspect_ratios.append(w / h)
            except Exception as e:
                continue

    if widths:
        print(f"\nImage Dimensions:")
        print(f"  Width  - Min: {min(widths)}px, Max: {max(widths)}px, Avg: {np.mean(widths):.0f}px")
        print(f"  Height - Min: {min(heights)}px, Max: {max(heights)}px, Avg: {np.mean(heights):.0f}px")
        print(f"\nAspect Ratios:")
        print(f"  Min: {min(aspect_ratios):.2f}, Max: {max(aspect_ratios):.2f}, Avg: {np.mean(aspect_ratios):.2f}")

        # Common aspect ratios
        most_common_ratio = Counter([f"{ar:.2f}" for ar in aspect_ratios]).most_common(1)[0]
        print(f"  Most common: {most_common_ratio[0]} ({most_common_ratio[1]} images)")

        print(f"\nTarget size for model: 224x224 (aspect ratio: 1.0)")

        if abs(np.mean(aspect_ratios) - 1.0) > 0.2:
            print("⚠ Note: Images will be resized and may be distorted")
            print("  Consider cropping to square before training for better results")
        else:
            print("✓ Images have aspect ratio close to target")

    print("=" * 60)

def main():
    """
    Main function
    """
    import argparse

    parser = argparse.ArgumentParser(description='Visualize Face Mask Dataset')
    parser.add_argument(
        '--dataset',
        type=str,
        default='dataset',
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--analyze',
        action='store_true',
        help='Analyze image properties'
    )

    args = parser.parse_args()

    # Visualize dataset
    visualize_dataset(args.dataset)

    # Analyze properties if requested
    if args.analyze:
        analyze_image_properties(args.dataset)

if __name__ == "__main__":
    main()
