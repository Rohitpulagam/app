import { useState, useRef, useEffect } from "react";
import "@/App.css";
import axios from "axios";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Upload, Video, Camera, StopCircle, Sparkles } from "lucide-react";
import { toast } from "sonner";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const EMOTION_COLORS = {
  angry: '#ef4444',
  disgust: '#8b5cf6',
  fear: '#f59e0b',
  happy: '#22c55e',
  neutral: '#6b7280',
  sad: '#3b82f6',
  surprise: '#ec4899'
};

function App() {
  const [activeTab, setActiveTab] = useState("upload");
  const [predictions, setPredictions] = useState(null);
  const [loading, setLoading] = useState(false);
  const [webcamActive, setWebcamActive] = useState(false);
  const [uploadedImage, setUploadedImage] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);
  const intervalRef = useRef(null);

  useEffect(() => {
    checkModelStatus();
  }, []);

  const checkModelStatus = async () => {
    try {
      const response = await axios.get(`${API}/models-status`);
      setModelStatus(response.data);
      if (response.data.total_models === 0) {
        toast.error("No models loaded. Please add model files to /app/backend/models/");
      }
    } catch (e) {
      console.error("Error checking model status:", e);
    }
  };

  const handleImageUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    // Display uploaded image
    const reader = new FileReader();
    reader.onloadend = () => {
      setUploadedImage(reader.result);
    };
    reader.readAsDataURL(file);

    setLoading(true);
    setPredictions(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await axios.post(`${API}/predict-image`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      if (response.data.success) {
        setPredictions(response.data.predictions);
        toast.success("Emotion detected successfully!");
      }
    } catch (error) {
      console.error("Error predicting image:", error);
      toast.error(error.response?.data?.detail || "Error processing image. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { width: 640, height: 480 } 
      });
      videoRef.current.srcObject = stream;
      streamRef.current = stream;
      setWebcamActive(true);
      
      // Start continuous prediction
      intervalRef.current = setInterval(() => {
        captureAndPredict();
      }, 2000); // Predict every 2 seconds
      
      toast.success("Webcam started");
    } catch (error) {
      console.error("Error accessing webcam:", error);
      toast.error("Could not access webcam. Please check permissions.");
    }
  };

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    setWebcamActive(false);
    setPredictions(null);
    toast.info("Webcam stopped");
  };

  const captureAndPredict = async () => {
    if (!videoRef.current || !canvasRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const imageData = canvas.toDataURL('image/jpeg');

    try {
      const response = await axios.post(`${API}/predict-frame`, {
        image_data: imageData
      });

      if (response.data.success) {
        setPredictions(response.data.predictions);
      }
    } catch (error) {
      console.error("Error predicting frame:", error);
    }
  };

  const renderPredictionCard = (modelName, data) => {
    const isEnsemble = modelName === 'ensemble';
    const displayName = modelName === 'mobilenet' ? 'MobileNetV3' :
                       modelName === 'resnet' ? 'ResNet-50' :
                       modelName === 'efficientnet' ? 'EfficientNet-B0' :
                       'Ensemble Prediction';

    return (
      <Card 
        key={modelName} 
        className={`backdrop-blur-sm border-slate-700 transition-all hover:scale-[1.02] ${
          isEnsemble ? 'bg-gradient-to-br from-blue-950/40 to-indigo-950/40 border-blue-500/50' : 'bg-slate-900/60'
        }`}
        data-testid={`prediction-card-${modelName}`}
      >
        <CardHeader className="pb-3">
          <div className="flex items-center justify-between">
            <CardTitle className="text-lg font-semibold text-slate-100">
              {isEnsemble && <Sparkles className="inline mr-2 h-5 w-5 text-blue-400" />}
              {displayName}
            </CardTitle>
            <div className="text-right">
              <div className="text-2xl font-bold" style={{ color: EMOTION_COLORS[data.emotion] }}>
                {data.emotion}
              </div>
              <div className="text-xs text-slate-400">
                {(data.confidence * 100).toFixed(1)}% confident
              </div>
            </div>
          </div>
        </CardHeader>
        <CardContent>
          <div className="space-y-2">
            {Object.entries(data.probabilities).map(([emotion, prob]) => (
              <div key={emotion} className="space-y-1" data-testid={`probability-${modelName}-${emotion}`}>
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300 capitalize">{emotion}</span>
                  <span className="text-slate-400">{(prob * 100).toFixed(1)}%</span>
                </div>
                <Progress 
                  value={prob * 100} 
                  className="h-2 bg-slate-800"
                  style={{
                    '--progress-color': EMOTION_COLORS[emotion]
                  }}
                />
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    );
  };

  return (
    <div className="App min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-950">
      {/* Header */}
      <header className="border-b border-slate-800 backdrop-blur-sm bg-slate-950/50">
        <div className="container mx-auto px-4 py-6">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-3xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-indigo-400">
                Facial Emotion Recognition
              </h1>
              <p className="text-slate-400 mt-1 text-sm">
                Powered by MobileNetV3, ResNet-50 & EfficientNet-B0
              </p>
            </div>
            {modelStatus && (
              <div className="text-right" data-testid="model-status">
                <div className="text-sm text-slate-400">Models Loaded</div>
                <div className="text-2xl font-bold text-blue-400">{modelStatus.total_models}/3</div>
                <div className="text-xs text-slate-500">{modelStatus.device}</div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
          <TabsList className="grid w-full max-w-md mx-auto grid-cols-2 bg-slate-900/50 border border-slate-800" data-testid="tabs-list">
            <TabsTrigger 
              value="upload" 
              className="data-[state=active]:bg-blue-600 data-[state=active]:text-white"
              data-testid="upload-tab"
            >
              <Upload className="mr-2 h-4 w-4" />
              Upload Image
            </TabsTrigger>
            <TabsTrigger 
              value="webcam" 
              className="data-[state=active]:bg-blue-600 data-[state=active]:text-white"
              data-testid="webcam-tab"
            >
              <Video className="mr-2 h-4 w-4" />
              Live Webcam
            </TabsTrigger>
          </TabsList>

          {/* Upload Tab */}
          <TabsContent value="upload" className="mt-8">
            <div className="max-w-4xl mx-auto">
              <Card className="bg-slate-900/60 backdrop-blur-sm border-slate-700">
                <CardHeader>
                  <CardTitle className="text-slate-100">Upload an Image</CardTitle>
                  <CardDescription className="text-slate-400">
                    Upload a clear frontal face image for emotion detection
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div 
                    className="border-2 border-dashed border-slate-700 rounded-lg p-12 text-center hover:border-blue-500 transition-colors cursor-pointer bg-slate-950/50"
                    onClick={() => fileInputRef.current?.click()}
                    data-testid="upload-dropzone"
                  >
                    {uploadedImage ? (
                      <img src={uploadedImage} alt="Uploaded" className="max-h-64 mx-auto rounded-lg" data-testid="uploaded-preview" />
                    ) : (
                      <div>
                        <Upload className="mx-auto h-16 w-16 text-slate-600 mb-4" />
                        <p className="text-slate-300 mb-2">Click to upload or drag and drop</p>
                        <p className="text-slate-500 text-sm">PNG, JPG, JPEG (recommended size: clear face)</p>
                      </div>
                    )}
                  </div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    onChange={handleImageUpload}
                    className="hidden"
                    data-testid="file-input"
                  />
                  {loading && (
                    <div className="mt-4 text-center text-blue-400" data-testid="loading-indicator">
                      <div className="animate-pulse">Processing image...</div>
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          </TabsContent>

          {/* Webcam Tab */}
          <TabsContent value="webcam" className="mt-8">
            <div className="max-w-4xl mx-auto">
              <Card className="bg-slate-900/60 backdrop-blur-sm border-slate-700">
                <CardHeader>
                  <CardTitle className="text-slate-100">Live Webcam Detection</CardTitle>
                  <CardDescription className="text-slate-400">
                    Real-time emotion detection from your webcam
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="space-y-4">
                    <div className="relative bg-slate-950/50 rounded-lg overflow-hidden" style={{ aspectRatio: '4/3' }}>
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="w-full h-full object-cover"
                        data-testid="webcam-video"
                      />
                      <canvas ref={canvasRef} className="hidden" />
                      {!webcamActive && (
                        <div className="absolute inset-0 flex items-center justify-center">
                          <div className="text-center">
                            <Camera className="mx-auto h-20 w-20 text-slate-700 mb-4" />
                            <p className="text-slate-400">Webcam is inactive</p>
                          </div>
                        </div>
                      )}
                    </div>
                    <div className="flex gap-4 justify-center">
                      {!webcamActive ? (
                        <Button 
                          onClick={startWebcam} 
                          className="bg-blue-600 hover:bg-blue-700 text-white px-8"
                          data-testid="start-webcam-btn"
                        >
                          <Camera className="mr-2 h-4 w-4" />
                          Start Webcam
                        </Button>
                      ) : (
                        <Button 
                          onClick={stopWebcam} 
                          variant="destructive"
                          className="px-8"
                          data-testid="stop-webcam-btn"
                        >
                          <StopCircle className="mr-2 h-4 w-4" />
                          Stop Webcam
                        </Button>
                      )}
                    </div>
                  </div>
                </CardContent>
              </Card>
            </div>
          </TabsContent>
        </Tabs>

        {/* Predictions Display */}
        {predictions && (
          <div className="mt-8 max-w-7xl mx-auto" data-testid="predictions-section">
            <h2 className="text-2xl font-bold text-slate-100 mb-6 text-center">
              Emotion Detection Results
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              {predictions.mobilenet && renderPredictionCard('mobilenet', predictions.mobilenet)}
              {predictions.resnet && renderPredictionCard('resnet', predictions.resnet)}
              {predictions.efficientnet && renderPredictionCard('efficientnet', predictions.efficientnet)}
              {predictions.ensemble && renderPredictionCard('ensemble', predictions.ensemble)}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;