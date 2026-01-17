from fastapi import FastAPI
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

# ------------------------------
# Initialize App
# ------------------------------
app = FastAPI(title="Flower Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------
# Load Models (SAME PATH STYLE)
# ------------------------------
logistic_model = joblib.load("logistic_model.pkl")
decision_tree_model = joblib.load("decision_tree_model.pkl")
encoder = joblib.load("encoder.pkl")

# ------------------------------
# Home Route
# ------------------------------
@app.get("/")
def home():
    return {"message": "Flower Prediction API is running"}

# ------------------------------
# SAME ENDPOINTS
# ------------------------------
@app.post("/predict/logistic")
def predict_logistic(data: dict):
    values = np.array(list(data.values())).reshape(1, -1)

    prediction = logistic_model.predict(values)[0]
    probabilities = logistic_model.predict_proba(values)[0].tolist()
    species = encoder.inverse_transform([prediction])[0]

    return {
        "model": "Logistic Regression",
        "prediction": species,
        "probabilities": probabilities
    }

@app.post("/predict/decision-tree")
def predict_decision_tree(data: dict):
    values = np.array(list(data.values())).reshape(1, -1)

    prediction = decision_tree_model.predict(values)[0]
    probabilities = decision_tree_model.predict_proba(values)[0].tolist()
    species = encoder.inverse_transform([prediction])[0]

    return {
        "model": "Decision Tree",
        "prediction": species,
        "probabilities": probabilities
    }
