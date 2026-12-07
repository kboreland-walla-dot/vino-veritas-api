import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

# The 11 inputs, in the same order the model was trained on
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide",
            "density", "pH", "sulphates", "alcohol"]

app = Flask(__name__)
CORS(app)  # lets your Lovable website call this API

# Load the model (the scaler is already inside it)
model = joblib.load(os.path.join(os.path.dirname(__file__), "vino_veritas_model.pkl"))

@app.route("/")
def home():
    return jsonify(status="VinoVeritas API is running")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    missing = [f for f in FEATURES if f not in data]
    if missing:
        return jsonify(error=f"Missing fields: {missing}"), 400
    try:
        row = pd.DataFrame([{f: float(data[f]) for f in FEATURES}])
    except (TypeError, ValueError):
        return jsonify(error="All values must be numbers"), 400
    result = int(model.predict(row)[0])
    return jsonify(quality_prediction="Good Quality" if result == 1 else "Bad Quality")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
