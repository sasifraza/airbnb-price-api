import joblib
import pandas as pd

MODEL_PATH = "model/airbnb_price_model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict(sample_input: dict):
    model = load_model()
    df = pd.DataFrame([sample_input])
    prediction = model.predict(df)[0]
    return prediction


if __name__ == "__main__":

    sample_listing = {
        "room_type": "Entire home/apt",
        "neighbourhood_group": "Manhattan",
        "neighbourhood": "Harlem",
        "minimum_nights": 2,
        "number_of_reviews": 10,
        "reviews_per_month": 1.2,
        "availability_365": 200,
        "latitude": 40.81,
        "longitude": -73.95
    }

    price = predict(sample_listing)

    print(f"Predicted Airbnb price: ${price:.2f}")