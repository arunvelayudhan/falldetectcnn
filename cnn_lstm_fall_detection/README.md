# CNN-LSTM Fall Detection

This project implements a CNN-LSTM based approach for human fall detection.
CNN extracts spatial features from video frames, while LSTM models temporal
dependencies across frame sequences to improve fall detection accuracy.

## Requirements

- Python 3.10 or above
- TensorFlow / Keras
- OpenCV
- NumPy
- scikit-learn

Recommended:
- Virtual environment (venv or conda)
- GPU (optional, for faster training)

## Environment Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/arunvelayudhan/falldetectcnn.git
   cd falldetectcnn/cnn_lstm_fall_detection

2. Create virtual environment: 
     python -m venv venv

3. Activate virtual environment:
    venv\Scripts\activate

4. Install Dependencies:
pip install tensorflow opencv-python numpy scikit-learn


5.  Dataset Preparation
md
> Dataset Preparation

Organize dataset as follows:
data/
+-- fall/
+-- non_fall/

> Place raw video files inside respective folders.

> Extract frames and group them:
     python 01_group_frames_from_png.py

> Build CNN-LSTM compatible dataset:
     

python 02_build_dataset.py

> Train the CNN-LSTM model using:
    python 03_train_model.py
> Run fall detection on a test video:
    python 04_infer_video.py --video path/to/video.mp4