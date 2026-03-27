Airbnb Price Prediction API

This project builds an end-to-end machine learning pipeline to predict Airbnb listing prices and exposes the model as a REST API using FastAPI.

⸻

Problem

Estimate the nightly price of an Airbnb listing based on:
	•	Room type
	•	Location (neighbourhood)
	•	Reviews and availability
	•	Listing characteristics

⸻

Dataset

NYC Airbnb Open Data (2019)
	•	Source: Kaggle
	•	File used locally: data/airbnb_listings.csv

⸻

Project Pipeline
	1.	Data loading and cleaning
	2.	Feature selection and preprocessing
	3.	Model training (Random Forest)
	4.	Model evaluation
	5.	Model persistence using joblib
	6.	API layer built using FastAPI

⸻

Model Performance
	•	MAE: 62.63
	•	RMSE: 161.75
	•	R²: 0.2004

This is a baseline regression model using structured listing features.

⸻

Run Locally

Start the API:

uvicorn api:app –-reload

Then open in your browser:

http://127.0.0.1:8000/docs

⸻

API Endpoint

POST /predict

Example request:

{
“room_type”: “Entire home/apt”,
“neighbourhood_group”: “Manhattan”,
“neighbourhood”: “Harlem”,
“minimum_nights”: 2,
“number_of_reviews”: 10,
“reviews_per_month”: 1.2,
“availability_365”: 200,
“latitude”: 40.81,
“longitude”: -73.95
}

Example response:

{
“predicted_price”: 120.34
}

⸻

Tech Stack
	•	Python
	•	pandas
	•	scikit-learn
	•	joblib
	•	FastAPI
	•	Uvicorn
	•	Azure CLI

⸻

Azure Deployment Work

Completed:
	•	Azure ML workspace setup
	•	Endpoint creation
	•	Deployment configuration using YAML

Challenges encountered:
	•	Azure ML environment image build timeout
	•	Azure App Service quota limitation

These were infrastructure constraints rather than issues with the model or API logic.

⸻

Key Takeaways
	•	Built full ML pipeline (data → model → API)
	•	Converted model into a REST API service
	•	Gained hands-on experience with Azure ML and deployment workflows
	•	Understood real-world deployment and infrastructure challenges

⸻

Author

Syed Asif Raza
