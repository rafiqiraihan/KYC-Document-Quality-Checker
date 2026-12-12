from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from app.model_loader import ModelLoader
from app.preprocessing import preprocess_image, InvalidImageError
from app.schemas import HealthResponse, PredictionResponse

MAX_IMAGE_SIZE = 10 * 1024 * 1024 # 10 MB

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load model once when application starts.
    """

    print("Loading model...")

    app.state.model_loader = ModelLoader()

    print("Model loaded successfully!")

    yield

    print("Shutting down application...")

    app.state.model_loader = None

app = FastAPI(
    title="ID Card Image Quality Classifier",
    description="API for id card image quality classification",
    version="1.0.0",
    lifespan=lifespan
)

@app.get(
    "/health",
    response_model=HealthResponse
)

def health_check(request: Request):
    """
    Check API and model availability.
    """

    model_loader = getattr(
        request.app.state,
        "model_loader",
        None
    )

    return HealthResponse(
        status="ok",
        model_loaded=model_loader is not None
    )

@app.post(
    "/predict",
    response_model=PredictionResponse
)

def predict(
    request: Request,
    file: UploadFile = File(...)
):
    """
    Predict document image quality.
    """

    # Get model instance
    model_loader = getattr(
        request.app.state,
        "model_loader",
        None
    )

    if model_loader is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available."
        )

    # Read uploaded image
    image_bytes = file.file.read(MAX_IMAGE_SIZE + 1)

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size exceeds the 10 MB limit."
        )

    # Preprocess image
    try:
        image_tensor = preprocess_image(image_bytes)

    except InvalidImageError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    # Run prediction
    try:
        result = model_loader.predict(image_tensor)

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return PredictionResponse(**result)