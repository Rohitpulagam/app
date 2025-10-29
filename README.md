# Facial Emotion Recognition Web Application

A modern, responsive web application for real-time facial emotion detection using three state-of-the-art deep learning models: **MobileNetV3-Large**, **ResNet-50**, and **EfficientNet-B0**.

## Features

- **Multi-Model Inference**: Predictions from 3 pretrained PyTorch models
- **Ensemble Prediction**: Combined prediction using averaged softmax probabilities
- **Dual Input Modes**:
  - Upload images for static analysis
  - Real-time webcam detection (updates every 2 seconds)
- **Modern UI**: Beautiful blue-themed dark interface with smooth animations
- **Confidence Visualization**: Bar charts showing probability distribution across emotions
- **GPU/CPU Auto-Detection**: Automatically uses CUDA if available

## Emotion Classes

The models detect 7 emotions:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Tech Stack

**Backend:**
- FastAPI (Python 3.11)
- PyTorch 2.9.0 + TorchVision 0.24.0
- OpenCV for image processing
- Motor (Async MongoDB driver)

**Frontend:**
- React 19
- Tailwind CSS + Shadcn/UI components
- Axios for API calls
- Sonner for toast notifications

## Setup Instructions

### 1. Copy Model Files

Copy your pretrained model files to the backend models directory:

```bash
cp /home/rohit-pulagam/Downloads/AI_project/mobilenetv3_emotion_best.pth /app/backend/models/
cp /home/rohit-pulagam/Downloads/AI_project/resnet_best.pth /app/backend/models/
cp /home/rohit-pulagam/Downloads/AI_project/efficientnet_best.pth /app/backend/models/
```

### 2. Restart Backend

After copying the model files, restart the backend to load them:

```bash
sudo supervisorctl restart backend
```

### 3. Verify Model Loading

Check that all 3 models are loaded:

```bash
tail -n 20 /var/log/supervisor/backend.err.log
```

You should see:
```
✓ MobileNetV3 loaded successfully
✓ ResNet-50 loaded successfully
✓ EfficientNet-B0 loaded successfully
```

### 4. Access the Application

The application should now be running and accessible through your browser.

## Model Architecture Details

### MobileNetV3-Large
- **File**: `mobilenetv3_emotion_best.pth`
- **Base**: `torchvision.models.mobilenet_v3_large`
- **Modified**: `model.classifier[3] = nn.Linear(in_features, 7)`

### ResNet-50
- **File**: `resnet_best.pth`
- **Base**: `torchvision.models.resnet50`
- **Modified**: `model.fc = nn.Linear(in_features, 7)`

### EfficientNet-B0
- **File**: `efficientnet_best.pth`
- **Base**: `torchvision.models.efficientnet_b0`
- **Modified**: `model.classifier[1] = nn.Linear(in_features, 7)`

## Image Preprocessing

All models expect RGB images with the following preprocessing:

```python
transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

## API Endpoints

### GET `/api/`
Health check endpoint
- Returns: API status, device info, and number of loaded models

### POST `/api/predict-image`
Upload image for emotion prediction
- Input: Multipart form data with image file
- Returns: Predictions from all models + ensemble

### POST `/api/predict-frame`
Predict emotion from base64 encoded frame (for webcam)
- Input: JSON with base64 encoded image
- Returns: Predictions from all models + ensemble

### GET `/api/models-status`
Check which models are loaded
- Returns: Device info, loaded models list, total count

## Usage Guide

### Image Upload
1. Click the "Upload Image" tab
2. Click the dropzone or drag & drop an image
3. View predictions from all 3 models + ensemble result
4. Each prediction shows the detected emotion, confidence, and probability distribution

### Live Webcam
1. Click the "Live Webcam" tab
2. Click "Start Webcam" button
3. Allow camera permissions in your browser
4. Real-time predictions update every 2 seconds
5. Click "Stop Webcam" to end the session

## Performance Notes

- **Training Accuracy**: ~93.8% (RAF-DB dataset)
- **Cross-dataset Performance**: ~48.6% (FER-2013)
- **Best Results**: Clear, frontal, well-lit facial images
- **Inference Speed**: CPU ~200-300ms per image, GPU ~50-100ms per image

## Troubleshooting

### Models Not Loading
- Verify model files are in `/app/backend/models/`
- Check file names match exactly
- Restart backend: `sudo supervisorctl restart backend`
- Check logs: `tail -n 50 /var/log/supervisor/backend.err.log`

### Webcam Not Working
- Ensure browser has camera permissions
- Use HTTPS or localhost (required by browsers)
- Check browser console for errors

### Low Prediction Confidence
- Ensure face is clearly visible and well-lit
- Face should be frontal (not profile view)
- Models trained on RAF-DB may perform differently on other datasets

## Project Structure

```
/app/
├── backend/
│   ├── server.py              # FastAPI application
│   ├── requirements.txt       # Python dependencies
│   ├── .env                   # Environment variables
│   └── models/                # Model files directory
│       ├── README.md
│       ├── mobilenetv3_emotion_best.pth
│       ├── resnet_best.pth
│       └── efficientnet_best.pth
├── frontend/
│   ├── src/
│   │   ├── App.js            # Main React component
│   │   ├── App.css           # Styling
│   │   ├── index.js          # Entry point
│   │   └── components/ui/    # Shadcn UI components
│   ├── package.json
│   └── .env
└── README.md
```

## Dependencies

### Backend (requirements.txt)
- fastapi==0.110.1
- torch==2.9.0
- torchvision==0.24.0
- pillow==12.0.0
- opencv-python-headless==4.12.0.88
- python-multipart
- motor==3.3.1
- (other FastAPI dependencies)

### Frontend (package.json)
- react: ^19.0.0
- axios: ^1.8.4
- lucide-react: ^0.507.0
- sonner: ^2.0.3
- (Shadcn/UI and Tailwind dependencies)

## License & Training Details

- Models trained on RAF-DB dataset (RGB, 7 emotion classes)
- Training accuracy: ~93.8%
- Cross-dataset test (FER-2013): ~48.6%
- Intended for frontal, clear, well-lit facial images

## Support

For issues or questions:
1. Check backend logs: `tail -f /var/log/supervisor/backend.err.log`
2. Check frontend status: `sudo supervisorctl status frontend`
3. Restart services: `sudo supervisorctl restart backend frontend`
