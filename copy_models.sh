#!/bin/bash

# Script to copy model files from your local directory to the backend models folder

SOURCE_DIR="/home/rohit-pulagam/Downloads/AI_project"
DEST_DIR="/app/backend/models"

echo "========================================="
echo "Facial Emotion Recognition - Model Setup"
echo "========================================="
echo ""

# Check if source directory exists
if [ ! -d "$SOURCE_DIR" ]; then
    echo "ERROR: Source directory not found: $SOURCE_DIR"
    echo "Please update SOURCE_DIR in this script to match your model files location."
    exit 1
fi

echo "Copying model files..."
echo ""

# Copy MobileNetV3
if [ -f "$SOURCE_DIR/mobilenetv3_emotion_best.pth" ]; then
    cp "$SOURCE_DIR/mobilenetv3_emotion_best.pth" "$DEST_DIR/"
    echo "✓ MobileNetV3 model copied"
else
    echo "✗ MobileNetV3 model not found"
fi

# Copy ResNet
if [ -f "$SOURCE_DIR/resnet_best.pth" ]; then
    cp "$SOURCE_DIR/resnet_best.pth" "$DEST_DIR/"
    echo "✓ ResNet-50 model copied"
else
    echo "✗ ResNet model not found"
fi

# Copy EfficientNet
if [ -f "$SOURCE_DIR/efficientnet_best.pth" ]; then
    cp "$SOURCE_DIR/efficientnet_best.pth" "$DEST_DIR/"
    echo "✓ EfficientNet-B0 model copied"
else
    echo "✗ EfficientNet model not found"
fi

echo ""
echo "Checking copied files..."
ls -lh "$DEST_DIR"/*.pth 2>/dev/null || echo "No .pth files found in destination"

echo ""
echo "Restarting backend to load models..."
sudo supervisorctl restart backend

echo ""
echo "Waiting for backend to start..."
sleep 5

echo ""
echo "Checking model loading status..."
curl -s http://localhost:8001/api/models-status | python3 -c "import sys, json; data=json.load(sys.stdin); print(f\"Device: {data['device']}\"); print(f\"Models Loaded: {data['total_models']}/3\"); print(f\"Loaded: {', '.join(data['models_loaded']) if data['models_loaded'] else 'None'}\")"

echo ""
echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "If models are loaded successfully, you can now:"
echo "1. Access the web application in your browser"
echo "2. Upload images or use webcam for emotion detection"
echo ""
echo "If models failed to load, check logs:"
echo "  tail -n 50 /var/log/supervisor/backend.err.log"
