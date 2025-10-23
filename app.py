import tensorflow as tf
import numpy as np
from PIL import Image
import uvicorn
from io import BytesIO
from pathlib import Path
from pathlib import Path
import tensorflow as tf


MODEL_PATH = Path(__file__).resolve(strict=True).parent / "Models" / "PlantVillage_model.keras"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None



classNames = ['Early blight', 'Late blight', 'Healthy']

def reader_image(image_bytes):
    """Reads image from bytes and returns numpy array (no normalization)."""
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = img.resize((256, 256))
    img_array = np.array(img, dtype=np.float32)  # keep [0–255] values
    return img_array

async def predict(image_bytes):
    if model is None:
        return {"error": "Model not loaded"}
    
    try:
        image = reader_image(image_bytes)
        image_dim = np.expand_dims(image, axis=0)
        
        predictions = model.predict(image_dim)[0]
        
        predicted_index = int(np.argmax(predictions))
        confidence = round(100 * float(np.max(predictions)), 2)
        
        return {
            "predicted_class": classNames[predicted_index],
            "confidence": confidence
        }
    except Exception as e:
        return {"error": str(e)}