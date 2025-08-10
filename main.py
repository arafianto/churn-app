# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Churn Prediction API")

# Load model once (at startup). Make sure the filename matches your repo file.
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
model = joblib.load(MODEL_PATH)

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: float
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(customer: Customer):
    df = pd.DataFrame([customer.dict()])
    try:
        pred = model.predict(df)[0]
        proba = None
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(df)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")

    return {"prediction": str(pred), "probability": proba}
