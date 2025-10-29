# Model Files Directory

Please copy your pretrained PyTorch model files to this directory:

1. **mobilenetv3_emotion_best.pth** - MobileNetV3-Large model
2. **resnet_best.pth** - ResNet-50 model  
3. **efficientnet_best.pth** - EfficientNet-B0 model

## How to Add Models

Copy your model files from your local machine to this directory:

```bash
cp /home/rohit-pulagam/Downloads/AI_project/mobilenetv3_emotion_best.pth /app/backend/models/
cp /home/rohit-pulagam/Downloads/AI_project/resnet_best.pth /app/backend/models/
cp /home/rohit-pulagam/Downloads/AI_project/efficientnet_best.pth /app/backend/models/
```

Once the models are in place, restart the backend:

```bash
sudo supervisorctl restart backend
```

The backend will automatically load all available models on startup.
