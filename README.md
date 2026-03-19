# Plant Disease Prediction

A web application that detects leaves and classifies plant diseases using deep learning models.

## Features

- 🍃 **Leaf Detection** - Uses YOLO model to detect leaves in images
- 🔍 **Disease Classification** - Classifies plant diseases with confidence scores
- 🌐 **Web Interface** - Clean and user-friendly HTML interface
- ⚡ **Fast API** - RESTful API backend for easy integration
- 🎯 **High Accuracy** - EfficientNet-B4 based disease classification

## Technologies

- **Backend**: FastAPI, Python
- **Leaf Detection**: YOLOv11
- **Disease Classification**: EfficientNet-B4 (ONNX)
- **Frontend**: HTML/CSS/JavaScript
- **ML Framework**: PyTorch, ONNX Runtime

## Installation

1. Clone the repository and navigate to the project directory:
```bash
cd crop_disease_pred
```

2. Create a virtual environment using `uv`:
```bash
uv venv --seed
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
uv pip install fastapi uvicorn python-multipart pillow numpy onnxruntime ultralytics torch
```

4. Download models from Hugging Face:
```bash
huggingface-cli download BirendraSharma/plant_diseases_pred --repo-type model --local-dir .
```

Alternatively, download manually:
- Download `plant-disease/` folder from [BirendraSharma/plant_diseases_pred](https://huggingface.co/BirendraSharma/plant_diseases_pred)
- Download `yolo11x_leaf.pt` model file
- Place them in the project root directory

## Usage

### Start the API Server

```bash
python main.py
```

The server will start at `http://localhost:8000`

### API Endpoints

- **POST `/predict`** - Upload an image to detect leaves and classify diseases
  - Returns: Disease name, confidence score, and detection status

- **GET `/health`** - Check API health status
  - Returns: Model load status

### Web Interface

Open `index.html` in your browser to access the web interface.

## Project Structure

```
crop_disease_pred/
├── main.py                    # FastAPI backend
├── index.html                 # Web interface
├── plant_disease_pred.ipynb   # Jupyter notebook for experimentation
├── yolo11x_leaf.pt            # YOLO leaf detection model
└── plant-disease/
    ├── plant_disease_model.onnx          # Disease classification model
    ├── plant_disease_classes.json       # Disease class labels
    └── *.pth                             # PyTorch model weights
```

## Configuration

Adjust confidence thresholds in `main.py`:
- `LEAF_CONFIDENCE_THRESHOLD` - Minimum confidence for leaf detection (default: 0.50)
- `DISEASE_CONFIDENCE_THRESHOLD` - Minimum confidence for disease classification (default: 0.80)

## Notes

- GPU support is automatically detected and used if available
- Falls back to CPU if GPU is unavailable
- Supports JPEG, PNG, and other common image formats
