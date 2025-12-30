# Quick Start Guide

## Installation (5 minutes)

1. **Install Python Dependencies**
```bash
pip install -r requirements.txt
```

2. **Verify Installation**
```bash
python -c "import tensorflow as tf; import cv2; print('TensorFlow:', tf.__version__); print('OpenCV:', cv2.__version__)"
```

## Get Started Immediately

### Option 1: Use Pre-trained Model (Recommended for Testing)

If you have a pre-trained model, skip to testing:

```bash
# Test on webcam
python detect_webcam.py

# Test on image
python detect_image.py --image path/to/test_image.jpg
```

### Option 2: Train Your Own Model

**Step 1: Prepare Dataset**

Download a face mask dataset (e.g., from Kaggle) and organize:

```
dataset/
├── with_mask/       # Add images of people wearing masks
└── without_mask/    # Add images of people without masks
```

**Step 2: Train**

```bash
python train.py
```

Training takes approximately 15-30 minutes depending on:
- Dataset size (recommended: 1000+ images per class)
- Hardware (GPU recommended)
- Epochs (default: 20)

**Step 3: Test**

Real-time webcam:
```bash
python detect_webcam.py
```

Single image:
```bash
python detect_image.py --image test.jpg
```

Multiple images:
```bash
python detect_image.py --dir test_images/ --output results/
```

## Expected Results

- **Training Accuracy**: 95-98%
- **Validation Accuracy**: 93-96%
- **Real-time FPS**: 15-20 FPS (CPU), 30-60 FPS (GPU)
- **Inference Time**: 30-50ms per image

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Model not found` | Run `python train.py` first |
| `Webcam not opening` | Check camera permissions or try different camera index |
| `Low accuracy` | Add more training data or increase epochs |
| `Slow training` | Use GPU or reduce batch size |

## Next Steps

1. **Improve Accuracy**: Fine-tune the model after initial training
2. **Evaluate Performance**: Run `python evaluate.py --test-dir path/to/test/data`
3. **Customize**: Modify `config.py` for your specific needs
4. **Deploy**: Integrate into your application

## Quick Commands Reference

```bash
# Training
python train.py

# Webcam detection
python detect_webcam.py

# Image detection
python detect_image.py --image photo.jpg --output result.jpg

# Batch processing
python detect_image.py --dir images/ --output results/

# Model evaluation
python evaluate.py --test-dir test_dataset/

# Help
python detect_image.py --help
```

## Dataset Recommendations

**Public Datasets:**
1. [Face Mask Detection - Kaggle](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) - 7,553 images
2. [Face Mask ~12K Images Dataset - Kaggle](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset)
3. [Real World Masked Face Dataset (RMFD)](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset)

**Minimum Requirements:**
- At least 500 images per class
- Balanced classes (similar number of images)
- Diverse conditions (lighting, angles, backgrounds)
- Various face orientations and distances

## Performance Tips

1. **Use GPU**: Significantly faster training (5-10x speedup)
2. **Batch Size**: Increase if you have more RAM/VRAM
3. **Data Augmentation**: Already enabled for better generalization
4. **Fine-tuning**: Use after initial training for 1-2% accuracy boost
5. **Model Optimization**: Consider TensorFlow Lite for mobile deployment

## Support

- Check `README.md` for detailed documentation
- Review code comments for implementation details
- Modify `config.py` for customization

---

**Ready to start?** Run `python train.py` after adding your dataset!
