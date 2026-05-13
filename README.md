# Traffic Sign Recognition

A deep learning project that recognizes and classifies traffic signs using Convolutional Neural Networks (CNN) with TensorFlow/Keras.

## Project Overview

This project implements an automated traffic sign recognition system that can:
- Train a CNN model on a dataset of traffic sign images (43 different classes)
- Test the trained model in real-time using webcam input
- Classify traffic signs with high accuracy

## Features

- **43 Traffic Sign Classes** - Covers major European traffic signs including:
  - Speed limit signs (20-120 km/h)
  - No passing restrictions
  - Priority and yield signs
  - Pedestrian crossings
  - One-way streets
  - And more...

- **Real-time Detection** - Uses webcam feed to detect and classify traffic signs
- **Optimized Model** - CNN architecture with dropout and MaxPooling for better generalization
- **Data Augmentation** - ImageDataGenerator for training robustness

## Project Structure

```
sign/
├── TrafficSign_Main.py      # Training script for the CNN model
├── TrafficSign_Test.py      # Real-time testing with webcam
├── labels.csv               # Traffic sign class definitions
├── myData/                  # Dataset directory (43 subdirectories for each class)
│   ├── 0/                   # Speed limit (20km/h) images
│   ├── 1/                   # Speed limit (30km/h) images
│   └── ... (2-42)           # Additional traffic sign classes
└── model_trained.p          # Trained model file (generated after training)
```

## Requirements

- Python 3.7+
- numpy
- opencv-python (cv2)
- pandas
- tensorflow
- scikit-learn
- matplotlib (for visualization)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/traffic-sign-recognition.git
cd traffic-sign-recognition
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the training script to train the CNN on the traffic sign dataset:

```bash
python TrafficSign_Main.py
```

**Parameters** (in TrafficSign_Main.py):
- `batch_size_val`: Number of images processed together (default: 50)
- `epochs_val`: Number of training epochs (default: 50)
- `steps_per_epoch_val`: Steps per epoch (default: 2000)
- `testRatio`: Percentage of data for testing (default: 20%)
- `validationRatio`: Percentage of data for validation (default: 20%)
- `imageDimensions`: Input image size (default: 32x32x3)

### Testing with Webcam

After training, run the test script for real-time traffic sign detection:

```bash
python TrafficSign_Test.py
```

**Controls:**
- Displays real-time webcam feed with detected traffic signs
- Shows sign classification and confidence threshold
- Press 'q' or ESC to exit

## Model Architecture

The CNN model consists of:
- **Convolutional layers** with ReLU activation for feature extraction
- **MaxPooling layers** for dimensionality reduction
- **Dropout layers** (20% rate) for regularization to prevent overfitting
- **Dense layers** for classification
- **Adam optimizer** for efficient training

**Model Configuration:**
- Input shape: 32×32×3 (RGB images)
- Output classes: 43 (one for each traffic sign type)
- Loss function: Categorical Cross-entropy
- Metrics: Accuracy

## Dataset

The project uses the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset format with 43 different traffic sign classes. Each class has a dedicated folder in the `myData/` directory containing example images.

**Traffic Sign Classes:**
- Speed limits (20, 30, 50, 60, 70, 80, 100, 120 km/h)
- No passing signs
- Yield and priority signs
- Pedestrian crossing
- And 34 more official traffic signs

## Performance

- Training time: Depends on hardware (GPU recommended)
- Model accuracy: Typically 95%+ on test set
- Real-time inference: ~30-60 FPS (with GPU)

## Output Files

After training, the following file is generated:
- `model_trained.p` - Serialized trained model used for real-time testing

## Troubleshooting

1. **"model_trained.p not found"**: Run TrafficSign_Main.py to train the model first
2. **Webcam not working**: Check camera permissions and ensure no other application is using the camera
3. **Low accuracy**: Ensure sufficient training data and adjust `epochs_val` parameter
4. **GPU not detected**: Install CUDA and cuDNN for GPU acceleration

## Future Improvements

- [ ] Implement object detection (YOLO) for multiple signs in one image
- [ ] Add confidence score filtering
- [ ] Deploy as web service
- [ ] Add support for additional traffic signs from other countries
- [ ] Implement edge deployment on embedded devices

## License

This project is open source and available under the MIT License.

## Author

**SRIKANTH M**  
USN: IJT22CS156

## Acknowledgments

- German Traffic Sign Recognition Benchmark (GTSRB) dataset
- TensorFlow/Keras community
- OpenCV for image processing

---

**Note**: This project is for educational and research purposes. Ensure compliance with local regulations when deploying in production environments.
