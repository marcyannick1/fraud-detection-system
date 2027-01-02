import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
import os

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
model = mlflow.pyfunc.load_model("models:/detection_fraude@champion")
FEATURES = model.metadata.get_input_schema().input_names()

print("features", FEATURES)

app = FastAPI()
@app.get("/")
def root():
    return {"message": "Hello World"}

@app.post("/predict")
def predict(features: dict[str, float]):
    manquantes = [f for f in FEATURES if f not in features]
    if manquantes:
        raise HTTPException(422, f"Features manquantes : {manquantes}")
    X = pd.DataFrame([features])[FEATURES].astype("float64")
    return model.predict(X).to_dict(orient="records")[0]