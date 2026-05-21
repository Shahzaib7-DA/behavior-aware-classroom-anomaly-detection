# Behavior-Aware Classroom Anomaly Detection

## Project Overview

An AI-powered smart classroom surveillance system that combines behavior-aware anomaly detection, automated attendance monitoring, and real-time CCTV analysis using computer vision and machine learning. This system leverages YOLOv8 for human detection and advanced ML models to identify suspicious behavior patterns in educational environments.

## 🎯 Features

- **Real-Time Human Detection**: YOLOv8-based human detection and tracking in video streams
- **Behavior-Aware Anomaly Detection**: Machine learning models trained to identify anomalous student behaviors
- **Multi-Modal Analysis**: Processes video frames to extract behavioral features and patterns
- **Automated Attendance Monitoring**: Tracks student presence in classroom settings
- **Batch Processing**: Extract and preprocess frames from video datasets efficiently
- **Model Evaluation**: Comprehensive testing and validation of detection models
- **Real-Time Detection Pipeline**: Live anomaly detection from webcam or video sources

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Object Detection** | YOLOv8 (Nano) |
| **Computer Vision** | OpenCV 4.13.0 |
| **ML Frameworks** | Scikit-learn 1.7.2 |
| **Numerical Computing** | NumPy 2.2.6, SciPy 1.15.3 |
| **Data Visualization** | Matplotlib 3.10.9 |
| **Language** | Python 3.x |

## 📁 Project Architecture

```
behavior-aware-classroom-anomaly-detection/
├── src/
│   ├── yolo_human_detection.py           # YOLOv8 human detection module
│   ├── extract_frames.py                 # Extract frames from videos
│   ├── extract_features.py               # Extract ML features from frames
│   ├── extract_behavior_features.py      # Extract behavior-specific features
│   ├── preprocess_frames.py              # Image preprocessing pipeline
│   ├── train_model.py                    # Train anomaly detection model
│   ├── train_behavior_model.py           # Train behavior model
│   ├── test_model.py                     # Model evaluation and testing
│   ├── test_behavior_model.py            # Behavior model testing
│   ├── realtime_behavior_detection.py    # Real-time detection from webcam/video
│   └── yolov8n.pt                        # Pre-trained YOLOv8 Nano model
│
├── models/
│   ├── behavior_features.npy             # Extracted behavior features
│   ├── behavior_scaler.pkl               # Feature scaler for normalization
│   ├── behavior_anomaly_model.pkl        # Trained behavior anomaly model
│   ├── features.npy                      # Extracted general features
│   ├── scaler.pkl                        # Feature scaler
│   └── anomaly_model.pkl                 # Trained anomaly detection model
│
├── requirements.txt                      # Python dependencies
├── README.md                             # Project documentation
└── .gitignore                            # Git ignore rules

Note: dataset/, extracted_frames/, and outputs/ are in .gitignore (local-only)
```

## 💻 Installation

### Prerequisites
- Python 3.8 or higher
- Git
- CUDA (optional, for GPU acceleration)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/behavior-aware-classroom-anomaly-detection.git
   cd behavior-aware-classroom-anomaly-detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained models** (if not already included)
   ```bash
   # YOLOv8 model will be auto-downloaded on first use
   python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
   ```

## 🚀 Usage

### 1. Extract Frames from Videos
```bash
python src/extract_frames.py --video_path path/to/video.mp4 --output_dir extracted_frames/
```

### 2. Preprocess Extracted Frames
```bash
python src/preprocess_frames.py --input_dir extracted_frames/ --output_dir extracted_frames_preprocessed/
```

### 3. Extract Features
```bash
# Extract general features
python src/extract_features.py --frame_dir extracted_frames_preprocessed/ --output models/features.npy

# Extract behavior-specific features
python src/extract_behavior_features.py --frame_dir extracted_frames_preprocessed/ --output models/behavior_features.npy
```

### 4. Train Models
```bash
# Train anomaly detection model
python src/train_model.py --features models/features.npy

# Train behavior detection model
python src/train_behavior_model.py --features models/behavior_features.npy
```

### 5. Test Models
```bash
# Test general anomaly model
python src/test_model.py --model models/anomaly_model.pkl --test_data extracted_frames_preprocessed/

# Test behavior model
python src/test_behavior_model.py --model models/behavior_anomaly_model.pkl --test_data extracted_frames_preprocessed/
```

### 6. Real-Time Detection
```bash
# Detect anomalies from webcam
python src/realtime_behavior_detection.py --source 0

# Detect anomalies from video file
python src/realtime_behavior_detection.py --source path/to/video.mp4

# Detect anomalies from CCTV stream
python src/realtime_behavior_detection.py --source rtsp://camera-url
```

## 📊 Sample Workflow

```bash
# 1. Activate virtual environment
source venv/bin/activate  # or venv\Scripts\activate on Windows

# 2. Process raw video
python src/extract_frames.py --video_path classroom_footage.mp4

# 3. Preprocess frames
python src/preprocess_frames.py --input_dir extracted_frames/ --output_dir extracted_frames_preprocessed/

# 4. Extract features
python src/extract_features.py --frame_dir extracted_frames_preprocessed/
python src/extract_behavior_features.py --frame_dir extracted_frames_preprocessed/

# 5. Train models
python src/train_model.py
python src/train_behavior_model.py

# 6. Evaluate performance
python src/test_model.py
python src/test_behavior_model.py

# 7. Run on live feed
python src/realtime_behavior_detection.py --source 0
```

## 🔍 How It Works

### Detection Pipeline

1. **Frame Extraction**: Video files are converted to individual frames
2. **Human Detection**: YOLOv8 identifies all humans in each frame
3. **Feature Extraction**: Behavioral and visual features are extracted from detected humans
4. **Anomaly Detection**: ML models (Isolation Forest / One-Class SVM) identify anomalous behaviors
5. **Real-Time Visualization**: Results are displayed with bounding boxes and annotations

### Anomaly Detection Models

- **General Anomaly Model**: Detects unusual spatial patterns or movements
- **Behavior Model**: Identifies abnormal behavioral patterns specific to classroom settings

## 📈 Future Improvements

- [ ] Multi-person interaction analysis
- [ ] Emotion recognition integration
- [ ] Attendance report generation
- [ ] Web-based dashboard
- [ ] REST API for integration
- [ ] GPU optimization for faster processing
- [ ] Edge deployment support (NVIDIA Jetson, etc.)
- [ ] Federated learning for privacy-preserving training
- [ ] Alert notification system (email, SMS, Slack)
- [ ] Database integration for historical tracking
- [ ] Advanced pose estimation for better behavior analysis
- [ ] Transfer learning with domain adaptation

## 📝 Project Workflow

### Data Preparation Phase
- Collect classroom video footage
- Extract frames at specific intervals
- Preprocess and normalize frames
- Label anomalous vs. normal behaviors

### Model Training Phase
- Train feature extraction models
- Train anomaly detection models
- Validate on test datasets
- Fine-tune hyperparameters

### Deployment Phase
- Deploy models to production
- Monitor real-time performance
- Generate insights and reports
- Continuous model improvement

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## ⚙️ Configuration

Key parameters can be adjusted in each script:

- **Detection Confidence**: YOLOv8 confidence threshold
- **Anomaly Threshold**: Sensitivity for anomaly detection
- **Frame Extraction Rate**: Frames per second to extract
- **Model Parameters**: Hyperparameters in training scripts

## 📋 Requirements

See `requirements.txt` for complete dependencies. Core packages:

- opencv-python: Video/image processing
- ultralytics: YOLOv8 implementation
- scikit-learn: ML models and preprocessing
- numpy: Numerical operations
- matplotlib: Data visualization

## ⚠️ Limitations

- Currently optimized for indoor classroom environments
- Requires GPU for real-time processing (CPU slower)
- Model performance depends on training data quality and diversity
- Privacy considerations for surveillance systems

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)

## 📞 Support

For issues or questions:
- Open an issue on GitHub
- Email: your.email@example.com
- Check existing documentation

## 🙏 Acknowledgments

- YOLOv8 by Ultralytics
- OpenCV community
- Scikit-learn team
- Inspired by smart classroom surveillance research

---

**Last Updated**: May 2026
**Status**: Active Development
