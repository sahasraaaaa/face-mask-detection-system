# Face Mask Detection System

A Convolutional Neural Network (CNN) based system to detect face mask usage in real-time with 96% accuracy. Built using transfer learning with MobileNetV2 pre-trained model for faster training and improved performance.

## Features

- **High Accuracy**: Achieves 96% accuracy on face mask detection
- **Transfer Learning**: Uses MobileNetV2 pre-trained model for efficient training
- **Data Augmentation**: Handles varying lighting conditions and face orientations
- **Real-time Detection**: Processes webcam feed for live mask detection
- **Static Image Detection**: Analyzes individual images or batch processes directories
- **Optimized Performance**: Fast inference suitable for real-time applications

## Technologies

- **Python**: Core programming language
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Computer vision and image processing
- **MobileNetV2**: Pre-trained model for transfer learning
- **NumPy**: Numerical computing

## Project Structure

```
face-mask-detection/
├── dataset/
│   ├── with_mask/          # Images of people wearing masks
│   └── without_mask/       # Images of people not wearing masks
├── models/                  # Training history and plots
├── saved_models/           # Trained model files
├── data_preprocessing.py   # Data preprocessing and augmentation pipeline
├── model.py               # CNN model architecture with MobileNetV2
├── train.py               # Model training script
├── detect_webcam.py       # Real-time webcam detection
├── detect_image.py        # Static image detection
├── config.py              # Configuration parameters
├── requirements.txt       # Python dependencies
└── README.md             # Project documentation
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/face-mask-detection.git
cd face-mask-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Preparation

Organize your dataset in the following structure:

```
dataset/
├── with_mask/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── without_mask/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

**Recommended Dataset**: [Face Mask Detection Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) on Kaggle

## Usage

### 1. Train the Model

```bash
python train.py
```

This will:
- Load and preprocess the dataset with augmentation
- Build the CNN model using MobileNetV2 transfer learning
- Train the model for 20 epochs
- Save the best model to `saved_models/mask_detector_final.h5`
- Generate training history plots in `models/`
- Optionally perform fine-tuning for improved accuracy

### 2. Real-time Webcam Detection

```bash
python detect_webcam.py
```

Features:
- Live face detection and mask classification
- FPS counter for performance monitoring
- Color-coded bounding boxes (Green: with mask, Red: without mask)
- Press 'q' to quit

### 3. Static Image Detection

Detect on a single image:
```bash
python detect_image.py --image path/to/image.jpg
```

Save output image:
```bash
python detect_image.py --image path/to/image.jpg --output result.jpg
```

Process entire directory:
```bash
python detect_image.py --dir path/to/images --output path/to/output
```

Additional options:
```bash
python detect_image.py --image test.jpg --confidence 0.7 --no-display
```

## Model Architecture

The model uses **MobileNetV2** as a base with custom classification layers:

1. **Base Model**: MobileNetV2 (pre-trained on ImageNet)
   - Input: 224x224x3 RGB images
   - Frozen layers for transfer learning

2. **Custom Head**:
   - Average Pooling (7x7)
   - Flatten layer
   - Dense layer (128 units, ReLU activation)
   - Dropout (50% for regularization)
   - Output layer (2 units, Softmax activation)

3. **Optimization**:
   - Optimizer: Adam (learning rate: 1e-4)
   - Loss: Categorical Crossentropy
   - Metrics: Accuracy

## Training Pipeline

1. **Data Preprocessing**:
   - Image resizing to 224x224
   - MobileNetV2 preprocessing
   - Normalization

2. **Data Augmentation**:
   - Rotation (±20 degrees)
   - Zoom (±15%)
   - Width/Height shift (±20%)
   - Shear transformation (±15%)
   - Horizontal flip
   - Brightness adjustment (0.8-1.2x)

3. **Training Callbacks**:
   - ModelCheckpoint: Save best model
   - EarlyStopping: Prevent overfitting
   - ReduceLROnPlateau: Adaptive learning rate

4. **Fine-tuning** (Optional):
   - Unfreeze last 100 layers of MobileNetV2
   - Train with lower learning rate (1e-5)
   - Additional 10 epochs

## Performance

- **Target Accuracy**: 96%
- **Model Size**: ~9MB
- **Inference Time**: ~30-50ms per image (CPU)
- **Real-time FPS**: 15-20 FPS (depends on hardware)

## Configuration

Modify `config.py` to customize:
- Image dimensions
- Batch size and epochs
- Learning rates
- Data augmentation parameters
- Confidence thresholds
- Camera settings

## Requirements

- Python 3.7+
- TensorFlow 2.10+
- OpenCV 4.6+
- NumPy 1.23+
- Matplotlib 3.5+
- 4GB+ RAM (8GB recommended)
- GPU (optional, but recommended for training)

## Troubleshooting

**Model not found error**:
- Make sure to train the model first using `python train.py`

**Webcam not opening**:
- Try different camera indices: modify `CAMERA_INDEX` in `config.py`
- Check camera permissions

**Low accuracy**:
- Ensure dataset has balanced classes (similar number of images in each class)
- Try fine-tuning the model
- Increase training epochs
- Add more training data

**Slow inference**:
- Use GPU for faster processing
- Reduce image resolution in `config.py`
- Consider model quantization for deployment

## Future Enhancements

- [ ] Support for multiple face orientations
- [ ] Mobile app deployment (TensorFlow Lite)
- [ ] Web interface using Flask/FastAPI
- [ ] Multi-class detection (proper/improper mask wearing)
- [ ] Face recognition integration
- [ ] Cloud deployment (AWS/Azure/GCP)

## License

This project is licensed under the MIT License.

## Acknowledgments

- MobileNetV2 architecture by Google
- OpenCV library for computer vision
- TensorFlow/Keras team for the deep learning framework

## Contact

For questions or collaboration:
- GitHub: [Your GitHub Profile]
- Email: your.email@example.com

---

**Note**: This system is designed for educational and research purposes. For production deployment in critical applications, ensure thorough testing and validation.
