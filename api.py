import io
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageFile
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.dataset import compute_fft_magnitude, build_val_transform
from src.train import load_model

# Handle partial/large images gracefully
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

# Global variables to hold model and device
MODEL = None
DEVICE = None
TRANSFORM = build_val_transform(img_size=224)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, DEVICE
    print("\n[API] Loading model from checkpoints/best_model.pt ...")
    try:
        MODEL, DEVICE = load_model("checkpoints/best_model.pt", device_str="auto")
        print(f"[API] Model loaded successfully on {DEVICE}!\n")
    except Exception as e:
        print(f"[API] WARNING: Could not load model. Ensure checkpoints/best_model.pt exists. Error: {e}")
    yield

# ── Init App & Load Model ───────────────────────────────────────────────────

app = FastAPI(title="Deepfake Detection API", version="1.0.0", lifespan=lifespan)

# Enable CORS for the frontend to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """Health check endpoint to verify API is running."""
    return {"status": "ok", "message": "Deepfake Detection API is running."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Receives an image file, runs it through the Deepfake Classifier,
    and returns whether it is Real or Fake along with a confidence score.
    """
    if MODEL is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Model not loaded. Check server logs."}
        )

    if not file.content_type.startswith("image/"):
        return JSONResponse(
            status_code=400,
            content={"error": "Uploaded file must be an image."}
        )

    try:
        # 1. Read image from request
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 2. Preprocess (same as validation set)
        spatial = TRANSFORM(image)                   # (3, H, W)
        frequency = compute_fft_magnitude(spatial)   # (1, H, W)

        # Add batch dimension: (1, C, H, W)
        spatial = spatial.unsqueeze(0).to(DEVICE)
        frequency = frequency.unsqueeze(0).to(DEVICE)

        # 3. Model Inference
        with torch.no_grad():
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = MODEL(spatial, frequency)
                probs = F.softmax(logits, dim=1)[0]
                
        fake_prob = float(probs[1].item())
        is_fake = bool(fake_prob >= 0.5)

        return {
            "filename": file.filename,
            "prediction": "FAKE" if is_fake else "REAL",
            "fake_probability": fake_prob,
            "confidence_percent": round((fake_prob if is_fake else (1 - fake_prob)) * 100, 2)
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Error processing image: {str(e)}"}
        )

if __name__ == "__main__":
    import uvicorn
    # When run directly, start the API server on port 8000
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
