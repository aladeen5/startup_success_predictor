from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import tensorflow as tf
import uvicorn
import pandas as pd
import json
import os

# Paths must match train.py
MODEL_DIR = "model"
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
FEATURE_ORDER_PATH = os.path.join(MODEL_DIR, "feature_order.json")
TFLITE_PATH = os.path.join(MODEL_DIR, "model.tflite")

app = FastAPI(title="Startup Success Rate Predictor API")

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load preprocessor
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Load feature order
with open(FEATURE_ORDER_PATH, "r") as f:
    d = json.load(f)
feature_order = d["numeric"] + d["categorical"]

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
input_idx = interpreter.get_input_details()[0]["index"]
output_idx = interpreter.get_output_details()[0]["index"]


@app.get("/")
def home():
    return {
        "message": "🚀 Startup Success Predictor API is running! Visit /docs to test."
    }


@app.post("/predict")
def predict(payload: dict):
    """
    Payload = dictionary containing all numeric + categorical raw features.
    Example:
    {
      "age_first_funding": 5,
      "country": "Kenya",
      ...
    }
    """

    # Convert payload to dataframe
    df = pd.DataFrame([payload])

    # Reorder columns to match training
    df = df.reindex(columns=feature_order)

    # Apply preprocessor
    X = preprocessor.transform(df).astype(np.float32)

    # TFLite inference
    interpreter.set_tensor(input_idx, X)
    interpreter.invoke()
    output = interpreter.get_tensor(output_idx)

    prob = float(output[0][0])
    predicted = int(prob >= 0.5)

    return {
        "prediction": predicted,
        "success_probability": prob
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
