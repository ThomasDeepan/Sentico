import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
import shutil
import os
import numpy as np
from extractors import extract_audio_features, extract_video_features,extract_text_features

app = FastAPI(title="Production AI Multimodal Engine")

# --- MODEL DEFINITION ---
class StabilizedFusionEngine(nn.Module):
    def __init__(self, text_in=300, audio_in=74, video_in=35, num_classes=2):
        super(StabilizedFusionEngine, self).__init__()
        self.text_norm = nn.LayerNorm(text_in)
        self.audio_norm = nn.LayerNorm(audio_in)
        self.video_norm = nn.LayerNorm(video_in)
        
        self.text_linear = nn.Linear(text_in, 128)
        self.audio_linear = nn.Linear(audio_in, 128)
        self.video_linear = nn.Linear(video_in, 128)
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, t, a, v):
        t = self.text_norm(t)
        a = self.audio_norm(a)
        v = self.video_norm(v)
        
        t_flat = torch.mean(t, dim=1)
        a_flat = torch.mean(a, dim=1)
        v_flat = torch.mean(v, dim=1)
        
        t_proj = torch.relu(self.text_linear(t_flat))
        a_proj = torch.relu(self.audio_linear(a_flat))
        v_proj = torch.relu(self.video_linear(v_flat))
        
        fused = torch.cat((t_proj, a_proj, v_proj), dim=1)
        return self.classifier(fused)

# Load model weights securely
MODEL_PATH = "mental_health_fusion_weights.pt"
model = StabilizedFusionEngine(text_in=300, audio_in=74, video_in=35)
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

# --- LIVE MEDIA DISPATCH ROUTE ---
# Add Form to your FastAPI imports at the top:
# from fastapi import FastAPI, HTTPException, UploadFile, File, Form

from extractors import extract_audio_features, extract_video_features, extract_text_features

@app.post("/api/v1/predict-live-emotion")
async def predict_live_emotion(
    video: UploadFile = File(...),
    journal_text: str = Form("") # Catches the text check-in entry string cleanly
):
    temp_file_path = f"temp_{video.filename}"
    
    try:
        # 1. Temporarily stream the video to your laptop drive
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
            
        # 2. RUN ALL THREE FEATURE EXTRACTION CHANNELS (Tri-Modal Pipeline)
        audio_vectors = extract_audio_features(temp_file_path)   # Shape: [1, 50, 74]
        video_vectors = extract_video_features(temp_file_path)   # Shape: [1, 50, 35]
        text_vectors  = extract_text_features(journal_text)      # Shape: [1, 50, 300] (NO LONGER ZEROES!)
        
        # 3. CONVERT ARRAYS INTO PYTORCH INFERENCE TENSORS
        t_tensor = torch.tensor(text_vectors, dtype=torch.float32)
        a_tensor = torch.tensor(audio_vectors, dtype=torch.float32)
        v_tensor = torch.tensor(video_vectors, dtype=torch.float32)
        
        # 4. RUN FUSION LAYER PREDICTION
        with torch.no_grad():
            logits = model(t_tensor, a_tensor, v_tensor)
            probabilities = torch.softmax(logits, dim=1).flatten()
            
        prob_distress = float(probabilities[0])
        prob_stable = float(probabilities[1])
        
        predicted_class = 0 if prob_distress > prob_stable else 1
        status_label = "Distress/Anxiety Detected" if predicted_class == 0 else "Stable/Neutral Mood"
        
        return {
            "status": "success",
            "prediction": {
                "label": status_label,
                "class_id": predicted_class,
                "confidence_metrics": {
                    "distress_risk": round(prob_distress * 100, 2),
                    "emotional_stability": round(prob_stable * 100, 2)
                }
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline processing error: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)