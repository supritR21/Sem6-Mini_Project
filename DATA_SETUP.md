# Setup & Data Preparation Guide

## Step 1: Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Step 2: Data Collection & Preparation

### Option A: Use Pre-existing Video Dataset

If you have video files with drowsiness annotations:

```bash
mkdir data/raw
# Place your videos in: data/raw/videos/
```

### Option B: Extract from Public Datasets

1. **NTHU Driver Drowsiness Dataset**
   - Download from: https://sites.google.com/view/yawdd/home
   - Extract to: data/raw/

2. **YawDD Dataset**
   - Download from: https://www.yawdd.com/
   - Extract to: data/raw/

### Option C: Collect Your Own Data

**Required:**
- Video recordings of drivers (minimum 30 minutes per subject)
- Manual annotations: Frame-level drowsiness labels (0=Alert, 1=Drowsy, 2=Microsleep)
- At least 5-10 subjects for generalization

**Tips:**
- Varied lighting conditions (indoor, outdoor, night)
- Multiple camera angles
- Different video qualities
- Mix of alert and drowsy states

## Step 3: Feature Extraction

### 3.1 Extract Facial Landmarks from Videos

Create a script `preprocess_videos.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path
from src.data import FacialLandmarkFeatureExtractor

# Initialize
mp_face = mp.solutions.face_mesh.FaceMesh()
extractor = FacialLandmarkFeatureExtractor()

# Process video
video_path = 'data/raw/sample_video.mp4'
cap = cv2.VideoCapture(video_path)

features_list = []
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect landmarks
    results = mp_face.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    if results.multi_face_landmarks:
        landmarks = np.array([(lm.x, lm.y, lm.z) 
                             for lm in results.multi_face_landmarks[0].landmark])
        
        # Extract features
        ear_left = extractor.extract_eye_aspect_ratio(landmarks, 'left')
        ear_right = extractor.extract_eye_aspect_ratio(landmarks, 'right')
        mar = extractor.extract_mouth_aspect_ratio(landmarks)
        pitch, yaw, roll = extractor.extract_head_pose(landmarks)
        
        features_list.append({
            'frame_id': frame_idx,
            'eye_ar_left': ear_left,
            'eye_ar_right': ear_right,
            'mouth_ar': mar,
            'head_pitch': pitch,
            'head_yaw': yaw,
            'head_roll': roll,
            'blink_rate': 0.0,  # Compute from time series
            'yawn_duration': 0.0,
            'perclos': 0.0,
            'gaze_deviation': 0.0,
            'label': 0  # Add your label here
        })
    
    frame_idx += 1

# Save features
df = pd.DataFrame(features_list)
df.to_csv('data/features/features.csv', index=False)
cap.release()

print(f"Extracted {len(features_list)} frames")
print(f"Features saved to: data/features/features.csv")
```

Run extraction:
```bash
python preprocess_videos.py
```

### 3.2 Post-process Features (Time-Series Properties)

```python
import pandas as pd
import numpy as np
from scipy import signal

df = pd.read_csv('data/features/features.csv')

# Compute time-series features
fps = 30
window_size = 60  # 2 seconds

for i in range(len(df)):
    # PERCLOS (last 2 seconds)
    if i >= window_size:
        recent_ear = (df['eye_ar_left'].iloc[i-window_size:i].values + 
                     df['eye_ar_right'].iloc[i-window_size:i].values) / 2
        df.at[i, 'perclos'] = np.sum(recent_ear < 0.2) / window_size * 100
    
    # Blink rate (last 60 seconds)
    if i >= fps * 60:
        window = df['eye_ar_left'].iloc[i-fps*60:i].values
        closed = window < 0.2
        transitions = np.diff(closed.astype(int))
        blinks = np.sum(transitions == -1)
        df.at[i, 'blink_rate'] = blinks  # blinks per minute

df.to_csv('data/features/features.csv', index=False)
```

## Step 4: Verify Data Quality

```bash
python -c "
import pandas as pd
import numpy as np

df = pd.read_csv('data/features/features.csv')

print('Dataset Overview:')
print(f'Samples: {len(df)}')
print(f'Duration: {len(df) / 30:.1f} seconds')
print(f'\nFeature Stats:')
print(df.describe())
print(f'\nLabel Distribution:')
print(df['label'].value_counts().sort_index())
print(f'\nMissing Values:')
print(df.isnull().sum())
"
```

## Step 5: Start Training

```bash
python src/train.py
```

Monitor training:
```bash
# In separate terminal
tensorboard --logdir ./logs
# Open: http://localhost:6006
```

## Step 6: Evaluate & Deploy

After training:

```python
python -c "
import torch
import yaml

# Load best model
checkpoint = torch.load('experiments/*/checkpoints/best_model.pt')
print('Best model found!')
print(f'Train Metrics: {checkpoint[\"metrics\"]}')"

# Real-time inference
python main.py --model experiments/*/checkpoints/best_model.pt --camera 0
```

---

## Troubleshooting Data Issues

### Issue: "No face detected"
- Ensure video quality is at least 720p
- Face should be 20-50cm from camera
- Good lighting (>500 lux)

### Issue: Feature values are NaN
- Check if face was detected in that frame
- Handle missing frames gracefully

### Issue: Imbalanced classes
- Use weighted sampling in dataloader
- Ensure diverse dataset

---

## Data Folder Structure (After Preparation)

```
data/
├── raw/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
├── features/
│   └── features.csv  ← Main file with 10 features + label
├── processed/
│   └── (normalized features)
└── annotations/
    └── labels.json
```

---

## Next Steps

1. ✅ Setup environment
2. ✅ Prepare data
3. ✅ Extract features
4. 👈 **Run training**: `python src/train.py`
5. ⏭️ Evaluate model
6. ⏭️ Deploy real-time system
