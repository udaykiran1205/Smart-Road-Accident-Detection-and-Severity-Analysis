# Smart Highway Accident Response System

A real-time AI-powered accident detection and emergency response system that monitors traffic using computer vision and machine learning to automatically detect accidents and send emergency alerts.

## 🚀 Features

- **Real-time Detection**: Uses YOLOv8 for vehicle detection and custom CNN models for accident classification
- **Severity Classification**: Automatically categorizes accidents as MINOR, MODERATE, or MAJOR
- **Emergency Alerts**: Sends instant email notifications for major accidents
- **Dual Monitoring Modes**: Live webcam monitoring and video file analysis
- **Automatic Logging**: Records all detected incidents with timestamps and confidence scores
- **Web Interface**: User-friendly Gradio dashboard for easy operation

## 🛠️ Technology Stack

- **Computer Vision**: OpenCV, YOLOv8
- **Machine Learning**: TensorFlow/Keras (Custom CNN models)
- **Web Framework**: Gradio
- **Programming Language**: Python 3.8+

## 📋 Prerequisites

- Python 3.8 or higher
- Webcam (for live monitoring) or video files
- Gmail account (for email alerts - requires app password)

## 🔧 Installation

1. **Clone the repository** (if applicable) or navigate to the project directory

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**:
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📁 Project Structure

```
.
├── app.py                          # Main application file
├── accident_detector_model1.keras  # Accident detection model
├── severity_classifier_model2.keras # Severity classification model
├── yolov8n.pt                      # YOLOv8 model weights
├── accident_logs.csv               # Incident log file (generated)
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── .gitignore                      # Git ignore rules
└── README.md                       # This file
```

## ⚙️ Configuration

Before running the application, set up the email configuration using environment variables:

### Setting Environment Variables

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` with your actual credentials:
   ```bash
   SENDER_EMAIL=your-email@gmail.com
   SENDER_PASSWORD=your-16-character-app-password
   RECEIVER_EMAIL=emergency-contact@email.com
   ```

**Note:** The `.env` file is ignored by Git for security. Never commit actual credentials to the repository.

### Setting up Gmail App Password

1. Go to your Google Account settings
2. Enable 2-factor authentication
3. Generate an App Password for this application
4. Use the 16-character password as `SENDER_PASSWORD`

## 🚀 Usage

1. **Activate the virtual environment** (if not already activated)

2. **Run the application**:
   ```bash
   python app.py
   ```

3. **Open the web interface** in your browser (Gradio will provide the local URL)

4. **Choose monitoring mode**:
   - **Live Webcam Monitor**: Use your webcam for real-time monitoring
   - **Instant Video Analysis**: Upload a traffic video file for analysis

## 📊 How It Works

1. **Vehicle Detection**: YOLOv8 identifies vehicles in the video feed
2. **Accident Detection**: Custom CNN model analyzes vehicle crops to detect accidents
3. **Severity Assessment**: Second CNN model classifies accident severity (MINOR/MODERATE/MAJOR)
4. **Alert System**: Major accidents trigger immediate email alerts
5. **Logging**: All incidents are recorded in CSV format with timestamps

## 🔍 Model Details

- **accident_detector_model1.keras**: Binary classification (accident/no accident)
- **severity_classifier_model2.keras**: Multi-class classification (MINOR/MODERATE/MAJOR)
- **Input Size**: 224x224 RGB images
- **YOLOv8**: Pre-trained on COCO dataset, fine-tuned for vehicle detection

## 📈 Performance

- Real-time processing capability
- High accuracy accident detection
- Instant alert response for critical incidents
- Minimal false positive rate through dual-model verification

## 🛡️ Safety Features

- Alert cooldown system prevents email spam
- Confidence thresholding for reliable detection
- Visual feedback with color-coded severity levels
- Comprehensive logging for incident analysis

## 📝 Logs

All detected incidents are automatically logged to `accident_logs.csv` with:
- Timestamp
- Severity level
- Confidence score

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please ensure compliance with local laws and regulations regarding surveillance and emergency response systems.

## ⚠️ Disclaimer

This system is designed for demonstration and research purposes. It should not be used as a substitute for professional emergency response systems or human monitoring in real-world applications.

## 📞 Support

For questions or issues, please check the code comments or create an issue in the repository.