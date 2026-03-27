import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = "data/airbnb_listings.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "airbnb_price_model.pkl")


def main():
    df = pd.read_csv(DATA_PATH)

    print("Original shape:", df.shape)
    print("Columns:", df.columns.tolist())

    selected_cols = [
        "price",
        "room_type",
        "neighbourhood_group",
        "neighbourhood",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "availability_365",
        "latitude",
        "longitude",
    ]

    df = df[selected_cols].copy()
    print("After column selection:", df.shape)

    df = df.dropna(subset=["price"])
    print("After dropping missing price:", df.shape)

    df = df[(df["price"] > 0) & (df["price"] < 5000)]
    print("After price filtering:", df.shape)

    X = df.drop(columns=["price"])
    y = df["price"]

    numeric_features = [
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "availability_365",
        "latitude",
        "longitude",
    ]

    categorical_features = [
        "room_type",
        "neighbourhood_group",
        "neighbourhood",
    ]

    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")


if __name__ == "__main__":
    main()