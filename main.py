from fastapi import Query, UploadFile, File, FastAPI
from datetime import datetime  # Fixed import
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app import  reader_image
import tensorflow as tf
from PIL import Image
from pathlib import Path
import numpy as np
from prisma import Prisma
import os
from uuid import uuid4
from urllib.parse import quote
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path=Path(__file__).parent / "APIs" / "prisma" / ".env")

db = Prisma()

# Initialize FastAPI app
app = FastAPI()

# Get the base URL from environment variable (for Heroku deployment)
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")

# Load the TensorFlow model
MODEL_PATH = Path(__file__).resolve(strict=True).parent / "APIs" / "Models" / "PlantVillage_model.keras"

# Load the model
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None


# Existing class names in the model
classNames = ['Early blight', 'Late blight', 'Healthy']

# CORS configuration - UPDATED for production
origins = [
    "http://localhost",
    "http://localhost:3000",
    "https://poatato-disease-m9i8.vercel.app/",
]

# Allow all origins in production (or specify your frontend URL)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

"""Creation of the uploads directory"""
UPLOAD_DIR = Path(__file__).parent / "APIs" / "uploads"
if not UPLOAD_DIR.exists():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# Database connection events
@app.on_event("startup")
async def on_startup():
    await db.connect()
    print("✅ Database connected successfully")

@app.on_event("shutdown")
async def on_shutdown():
    await db.disconnect()
    print("🔴 Database disconnected")


@app.get("/")
def root():
    return {
        "message": "Potato Disease Classification API",
        "status": "running",
        "model_loaded": model is not None,
        "base_url": BASE_URL
    }

@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):  # Renamed to avoid conflict
    if model is None:
        return {"error": "Model not loaded"}
    
    try:
        # save upload file to uploads directory
        content = await file.read()

        file_id = str(uuid4())
        filename = f"{file_id}_{file.filename}"
        file_path = UPLOAD_DIR / filename

        with open(file_path, "wb") as f:
            f.write(content)
        

        # Read and preprocess the image
        image = reader_image(content)
        image_dim = np.expand_dims(image, axis=0)
        
        predictions = model.predict(image_dim)[0]
        
        predicted_index = int(np.argmax(predictions))
        confidence = round(100 * float(np.max(predictions)), 2)
        
        # Use BASE_URL instead of hardcoded localhost
        image_url = f"{BASE_URL}/uploads/{quote(filename)}"

        """Upload prediction to database"""
        await db.prediction.create(
            data = {
                "filename": file.filename,
                "predicted_class": classNames[predicted_index],
                "confidence": confidence,
                "image_url": image_url
            }
        )
        
        return {
            "filename": file.filename,
            "predicted_class": classNames[predicted_index],
            "confidence": confidence,
            "image_url": image_url,
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/Dashboard")
async def get_dashboard_data():
    total = await db.prediction.count()

    b_class = []

    for class_name in classNames:
        count = await db.prediction.count(
            where={
                "predicted_class": class_name
            }
        )
        b_class.append({"class_name":class_name, "count":count})

    # recent predictions
    recent = await db.prediction.find_many(
        take=5,
        order={"createdAt": "desc"}
    )

    # Fixed: moved outside the loop
    all_predictions = await db.prediction.find_many()
    avg_conf = sum(p.confidence for p in all_predictions) / len(all_predictions) if all_predictions else 0

    return {
        "total_predictions": total,
        "by_class": b_class,
        "recent_predictions": recent,
        "average_confidence": round(avg_conf, 2)
    }


@app.get("/predictions/{prediction_id}")
async def get_prediction(prediction_id: str):
    prediction = await db.prediction.find_unique(
        where={
            "id": prediction_id
        }
    )

    if not prediction:
        return {"error": "Prediction not found"}
    
    return prediction

@app.delete("/predictions/{prediction_id}")
async def delete(prediction_id: int):
    prediction = await db.prediction.find_unique(
        where={
            "id": prediction_id
        }
    )

    if not prediction:
        return {"error": "Prediction not found"}
    
    # delete the image file
    try:
        # Extract filename from URL
        filename = prediction.image_url.split("/")[-1]
        image_path = UPLOAD_DIR / filename
        if image_path.exists():
            os.remove(image_path)
    except Exception as e:
        print(f"Error deleting image file: {e}")  # Changed to print, not return
    
    await db.prediction.delete(
        where={
            "id": prediction_id
        }
    )
    
    return {'message': 'Prediction deleted successfully'}


@app.get("/predictions/class/{class_name}")
async def get_by_class(
    class_name: str,
    skip: int = 0,
    limit: int = 10
):
    """Get predictions filtered by class (Early blight, Late blight, Healthy)"""
    predictions = await db.prediction.find_many(
        where={"predicted_class": class_name},
        skip=skip,
        take=limit,
        order={"createdAt": "desc"}
    )
    total = await db.prediction.count(
        where={"predicted_class": class_name}
    )
    
    return {
        "class": class_name,
        "predictions": predictions,
        "total": total
    }


# Filter by date range
@app.get("/predictions/date-range")
async def get_by_date_range(
    start_date: str = Query(..., description="Format: YYYY-MM-DD"),
    end_date: str = Query(..., description="Format: YYYY-MM-DD"),
    skip: int = 0,
    limit: int = 10
):
    """Get predictions within a date range"""
    try:
        # Fixed: use datetime.fromisoformat
        start = datetime.fromisoformat(start_date)
        end = datetime.fromisoformat(end_date)
        
        predictions = await db.prediction.find_many(
            where={
                "createdAt": {
                    "gte": start,
                    "lte": end
                }
            },
            skip=skip,
            take=limit,
            order={"createdAt": "desc"}
        )
        
        return {
            "start_date": start_date,
            "end_date": end_date,
            "predictions": predictions
        }
    except ValueError:
        return {"error": "Invalid date format. Use YYYY-MM-DD"}

@app.get("/predictions")
async def get_predictions(
    skip: int = 0,
    limit: int = 10
):
    total = await db.prediction.count()

    """Get all predictions with pagination"""
    predictions = await db.prediction.find_many(
        skip=skip,
        take=limit,  # Fixed: was using total instead of limit
        order={"createdAt": "desc"}
    )
    
    return {
        "predictions": predictions,
        "total": total,
        "page": skip // limit + 1,
        "pages": (total + limit - 1) // limit
    }


if __name__ == "__main__":
    # Get port from environment variable (Heroku sets this)
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)