from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("model/airbnb_price_model.pkl")


@app.get("/")
def home():
    return {"message": "Airbnb Price API running"}


@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    pred = model.predict(df)[0]
    return {"predicted_price": float(pred)}