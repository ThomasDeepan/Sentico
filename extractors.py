import os
import cv2
import librosa
import numpy as np
import mediapipe as mp
from moviepy import VideoFileClip  # Moved to top level so VS Code resolves it instantly
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. AUDIO TRAIT EXTRACTOR (74 Dimensions)
# ==========================================
def extract_audio_features(video_path, target_frames=50):
    temp_wav_path = "temp_extracted_voice.wav"
    try:
        # 1. Pull clean audio track from video file
        video = VideoFileClip(video_path)
        if video.audio is not None:
            video.audio.write_audiofile(temp_wav_path, logger=None)
            y, sr = librosa.load(temp_wav_path, sr=16000)
        else:
            y = np.zeros(16000)
            sr = 16000
            
        # 2. Extract Acoustic features safely
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
        
        combined_features = np.vstack((mfccs, chroma, spectral_contrast)).T
        
        # Cleanup video handles and temp files
        video.close()
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
        
        # 3. Shape validation matching [1, 50, 74]
        final_vector = np.zeros((target_frames, 74))
        actual_len = min(combined_features.shape[0], target_frames)
        actual_features = min(combined_features.shape[1], 74)
        final_vector[:actual_len, :actual_features] = combined_features[:actual_len, :actual_features]
        
        return np.expand_dims(final_vector, axis=0)
        
    except Exception as e:
        print(f"[AUDIO WARNING] System fell back to placeholder array: {e}")
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
        return np.zeros((1, target_frames, 74), dtype=np.float32)

# ==========================================
# 2. FACIAL LANDMARK EXTRACTOR (35 Dimensions)
# ==========================================
def extract_video_features(video_path, target_frames=50):
    try:
        mp_face_mesh = mp.solutions.face_mesh
        cap = cv2.VideoCapture(video_path)
        frame_features = []
        
        with mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True) as face_mesh:
            while cap.isOpened() and len(frame_features) < target_frames:
                success, frame = cap.read()
                if not success:
                    break
                    
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)
                
                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0].landmark
                    
                    points = []
                    # Sample key facial mesh points x, y, z geometric values
                    for i in range(0, 33, 3):
                        points.extend([face_landmarks[i].x, face_landmarks[i].y, face_landmarks[i].z])
                    
                    while len(points) < 35:
                        points.append(0.0)
                    frame_features.append(points[:35])
                    
        cap.release()
        
        while len(frame_features) < target_frames:
            frame_features.append(np.zeros(35))
            
        return np.expand_dims(np.array(frame_features, dtype=np.float32), axis=0) # Shape: [1, 50, 35]
        
    except Exception as e:
        print(f"[VIDEO WARNING] MediaPipe extraction failed, falling back: {e}")
        return np.zeros((1, target_frames, 35), dtype=np.float32)
        
# Load a lightweight, ultra-fast 300-dimension text mapping model
# This runs locally on your laptop CPU without lagging
text_model = SentenceTransformer('sentence-transformers/average_word_embeddings_glove.6B.300d')

def extract_text_features(raw_text_string, target_frames=50):
    try:
        # If the user didn't type anything, return clean zero padding
        if not raw_text_string or len(raw_text_string.strip()) == 0:
            return np.zeros((1, target_frames, 300), dtype=np.float32)
            
        # Convert words into a 300-dimensional vector space representing emotional meaning
        embedding = text_model.encode(raw_text_string) # Shape: [300]
        
        # Broadcast the semantic meaning across the time sequence length dimension
        sequence_matrix = np.zeros((target_frames, 300), dtype=np.float32)
        for i in range(target_frames):
            sequence_matrix[i] = embedding
            
        return np.expand_dims(sequence_matrix, axis=0) # Shape: [1, 50, 300]
    except Exception as e:
        print(f"[TEXT WARNING] Falling back to zero array: {e}")
        return np.zeros((1, target_frames, 300), dtype=np.float32)