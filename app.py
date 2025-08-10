# from fastapi import FastAPI
# from pydantic import BaseModel
# import pickle
# import os

# with open("churn_random_forest_classification.pkl", "rb") as f:
#     model = pickle.load(f)

# app = FastAPI(title ="Churn Prediction API")

# # Create schema
# class CustomerData(BaseModel):
#     gender: str
#     Partner: str
#     Dependents: str
#     PhoneService: str
#     MultipleLines: str
#     InternetService: str
#     OnlineSecurity: str
#     OnlineBackup: str
#     DeviceProtection: str
#     TechSupport: str
#     StreamingTV: str
#     StreamingMovies: str
#     Contract: str
#     PaperlessBilling: str
#     PaymentMethod: str
#     tenure: float
#     MonthlyCharges: float
#     TotalCharges: float

# @app.get("/")
# def root():
#     return {"message": "Churn Prediction API is running"}

# @app.post("/predict")
# def predict_churn(data: CustomerData):
#     # Convert to DataFrame for preprocessing
#     import pandas as pd
#     input_df = pd.DataFrame([data.dict()])

#     # Predict
#     prediction = model.predict(input_df)[0]
#     probability = model.predict_proba(input_df)[0][1]

#     return {
#         "churn_prediction": prediction,
#         "churn_probability": probability
#     }

from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load model once at startup
model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "Hello from Railway!"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])  # Convert dict to DataFrame for model
    prediction = model.predict(df)[0]
    return {"prediction": str(prediction)}

### This is edited code in GIT