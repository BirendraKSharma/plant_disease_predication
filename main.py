import onnxruntime as ort
import json
import numpy as np
from PIL import Image
import os
import io
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from ultralytics import YOLO
import torch


LEAF_CONFIDENCE_THRESHOLD = 0.50
DISEASE_CONFIDENCE_THRESHOLD = 0.80


class PipelineModel:
    def __init__(self):
        self.yolo_model = None
        self.yolo_device = "cpu"
        self.ort_session = None
        self.input_name = None
        self.class_names = None
        self._load_models()

    def _load_models(self):
        """Load YOLO and ONNX models"""
        try:
            self.yolo_model = YOLO("yolo11x_leaf.pt")
            self.yolo_device = "cuda" if torch.cuda.is_available() else "cpu"
            print("✓ YOLO model loaded successfully")
            print(f"✓ YOLO device set to: {self.yolo_device}")
        except Exception as e:
            print(f"✗ Failed to load YOLO model: {e}")

        onnx_path = "plant-disease/plant_disease_model.onnx"
        if not os.path.exists(onnx_path):
            onnx_path = "plant_disease_model.onnx"

        classes_path = "plant-disease/plant_disease_classes.json"
        if not os.path.exists(classes_path):
            classes_path = "plant_disease_classes.json"

        try:
            self.ort_session = ort.InferenceSession(onnx_path)
            self.input_name = self.ort_session.get_inputs()[0].name

            with open(classes_path, "r") as f:
                self.class_names = json.load(f)
            print("✓ Disease classification model loaded successfully")
        except Exception as e:
            print(f"✗ Failed to load disease model: {e}")

    def _preprocess_image(self, pil_img, target_size=(380, 380)):
        """Preprocess image for disease classification"""
        img = pil_img.resize(target_size, Image.BICUBIC)
        img_data = np.array(img).astype("float32") / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        std = np.array([0.229, 0.224, 0.225], dtype="float32")
        img_data = (img_data - mean) / std
        img_data = img_data.transpose(2, 0, 1)
        img_data = np.expand_dims(img_data, axis=0)
        return img_data

    def check_leaf_with_yolo(self, image_bytes: bytes):
        """Detect if image contains a leaf using YOLO"""
        if self.yolo_model is None:
            return False, 0.0, "YOLO model not loaded"

        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            temp_path = "/tmp/temp_leaf_detection.jpg"
            img.save(temp_path)

            results = self.yolo_model.predict(
                temp_path,
                conf=LEAF_CONFIDENCE_THRESHOLD,
                device=self.yolo_device,
                save=False,
                verbose=False,
            )

            os.remove(temp_path)

            if len(results) == 0 or len(results[0].boxes) == 0:
                return False, 0.0, "No leaf detected"

            boxes = results[0].boxes
            max_conf = float(boxes.conf.max())
            is_leaf = max_conf >= LEAF_CONFIDENCE_THRESHOLD

            return (
                is_leaf,
                max_conf,
                "Leaf detected"
                if is_leaf
                else f"Confidence too low ({max_conf:.2%} < {LEAF_CONFIDENCE_THRESHOLD:.0%})",
            )
        except Exception as e:
            if self.yolo_device == "cuda":
                try:
                    self.yolo_device = "cpu"
                    results = self.yolo_model.predict(
                        temp_path,
                        conf=LEAF_CONFIDENCE_THRESHOLD,
                        device=self.yolo_device,
                        save=False,
                        verbose=False,
                    )

                    os.remove(temp_path)

                    if len(results) == 0 or len(results[0].boxes) == 0:
                        return False, 0.0, "No leaf detected"

                    boxes = results[0].boxes
                    max_conf = float(boxes.conf.max())
                    is_leaf = max_conf >= LEAF_CONFIDENCE_THRESHOLD

                    return (
                        is_leaf,
                        max_conf,
                        "Leaf detected"
                        if is_leaf
                        else f"Confidence too low ({max_conf:.2%} < {LEAF_CONFIDENCE_THRESHOLD:.0%})",
                    )
                except Exception as retry_error:
                    return False, 0.0, f"Error in leaf detection: {str(retry_error)}"
            return False, 0.0, f"Error in leaf detection: {str(e)}"

    def classify_disease(self, pil_img):
        """Classify plant disease using ONNX model"""
        if self.ort_session is None:
            return None, 0.0, "Disease model not loaded"

        try:
            input_tensor = self._preprocess_image(pil_img)
            outputs = self.ort_session.run(None, {self.input_name: input_tensor})
            logits = outputs[0][0]

            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / np.sum(exp_logits)

            pred_idx = np.argmax(probs)
            conf = probs[pred_idx]
            label = (
                self.class_names[pred_idx]
                if pred_idx < len(self.class_names)
                else str(pred_idx)
            )

            status = (
                "High confidence"
                if conf >= DISEASE_CONFIDENCE_THRESHOLD
                else "Low confidence"
            )
            return label, float(conf), status
        except Exception as e:
            return None, 0.0, f"Error in disease classification: {str(e)}"


# Initialize FastAPI app and pipeline
app = FastAPI(title="Leaf Disease Classifier API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None


@app.on_event("startup")
async def startup_event():
    global pipeline
    pipeline = PipelineModel()
    print("Pipeline initialized and models loaded")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "yolo_loaded": pipeline.yolo_model is not None,
        "disease_model_loaded": pipeline.ort_session is not None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Process image and predict leaf detection and disease classification.

    Returns:
    - step1_result: Leaf detection result
    - step2_result: Disease classification result including health status,
                    disease class (only if confidence >= 80%), and a human-readable message
    - overall_status: Whether the pipeline completed successfully
    """
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
        raise HTTPException(
            status_code=400, detail="Invalid file format. Use JPG, PNG, BMP, or GIF"
        )

    try:
        image_bytes = await file.read()

        # ── Step 1: Leaf Detection ────────────────────────────────────────────
        is_leaf, leaf_conf, leaf_msg = pipeline.check_leaf_with_yolo(image_bytes)

        step1_result = {
            "step": "Leaf Detection",
            "passed": is_leaf,
            "confidence": round(leaf_conf, 4),
            "message": leaf_msg,
        }

        # ── Step 2: Disease Classification ───────────────────────────────────
        step2_result = None

        if is_leaf:
            try:
                pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                disease_label, disease_conf, disease_status = pipeline.classify_disease(pil_img)

                # Determine health status from the predicted label
                # Labels follow the pattern "PlantName___healthy" or "PlantName___Disease_Name"
                is_healthy = (
                    "healthy" in disease_label.lower() if disease_label else None
                )
                high_confidence = disease_conf >= DISEASE_CONFIDENCE_THRESHOLD

                # Build human-readable message
                if is_healthy:
                    message = "Plant appears healthy"
                elif high_confidence:
                    message = f"Disease detected: {disease_label}"
                else:
                    message = (
                        "Disease detected but confidence is too low to classify "
                        f"({disease_conf:.2%} < {DISEASE_CONFIDENCE_THRESHOLD:.0%})"
                    )

                step2_result = {
                        "step": "Disease Classification",
                        "is_healthy": is_healthy,
                        "confidence": round(disease_conf, 4),
                        "status": "Healthy" if is_healthy else "Unhealthy",   # ← changed
                        "disease": (
                            disease_label
                            if high_confidence and not is_healthy
                            else None
                        ),
                        "message": message,
                    }

            except Exception as e:
                step2_result = {
                    "step": "Disease Classification",
                    "error": str(e),
                }
        else:
            step2_result = {
                "step": "Disease Classification",
                "skipped": True,
                "reason": "Leaf not detected in Step 1",
            }

        return {
            "overall_status": "completed",
            "step1_result": step1_result,
            "step2_result": step2_result,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.get("/")
async def root():
    """Serve the HTML client or fallback API documentation"""
    if os.path.exists("index.html"):
        return FileResponse("index.html", media_type="text/html")

    return {
        "name": "Leaf Disease Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Upload an image to detect leaf and classify disease",
            "GET /health": "Check API health and model status",
            "GET /": "This documentation",
        },
        "usage": {
            "example": "POST /predict with Form data: file=<image_file>",
            "response_examples": {
                "healthy_plant": {
                    "overall_status": "completed",
                    "step1_result": {
                        "step": "Leaf Detection",
                        "passed": True,
                        "confidence": 0.93,
                        "message": "Leaf detected",
                    },
                    "step2_result": {
                        "step": "Disease Classification",
                        "is_healthy": True,
                        "confidence": 0.91,
                        "status": "High confidence",
                        "disease": None,
                        "message": "Plant appears healthy",
                    },
                },
                "diseased_high_confidence": {
                    "overall_status": "completed",
                    "step1_result": {
                        "step": "Leaf Detection",
                        "passed": True,
                        "confidence": 0.88,
                        "message": "Leaf detected",
                    },
                    "step2_result": {
                        "step": "Disease Classification",
                        "is_healthy": False,
                        "confidence": 0.85,
                        "status": "High confidence",
                        "disease": "Tomato___Early_blight",
                        "message": "Disease detected: Tomato___Early_blight",
                    },
                },
                "diseased_low_confidence": {
                    "overall_status": "completed",
                    "step1_result": {
                        "step": "Leaf Detection",
                        "passed": True,
                        "confidence": 0.77,
                        "message": "Leaf detected",
                    },
                    "step2_result": {
                        "step": "Disease Classification",
                        "is_healthy": False,
                        "confidence": 0.63,
                        "status": "Low confidence",
                        "disease": None,
                        "message": "Disease detected but confidence is too low to classify (63.00% < 80%)",
                    },
                },
            },
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, port=8000)