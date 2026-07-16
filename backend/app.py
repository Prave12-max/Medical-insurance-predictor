"""
app.py
=======
Flask backend API for the Medical Insurance Cost Prediction project.

Endpoints:
    GET  /         -> Health check / API info
    POST /predict  -> Predict insurance charges from user input
"""

import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

app = Flask(__name__)
CORS(app)  # Allow requests from the React frontend (any origin, incl. Netlify)

# ---------------------------------------------------------------
# Load the trained pipeline (preprocessor + model) once at startup
# ---------------------------------------------------------------
model = None
model_load_error = None

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model_load_error = str(e)

VALID_SEX = {"male", "female"}
VALID_SMOKER = {"yes", "no"}
VALID_REGION = {"northeast", "northwest", "southeast", "southwest"}


def validate_input(data):
    """Validate incoming JSON payload. Returns (is_valid, error_message)."""
    required_fields = ["age", "sex", "bmi", "children", "smoker", "region"]
    for field in required_fields:
        if field not in data or data[field] in (None, ""):
            return False, f"Missing required field: '{field}'"

    try:
        age = float(data["age"])
        if age < 0 or age > 120:
            return False, "Field 'age' must be between 0 and 120."
    except (ValueError, TypeError):
        return False, "Field 'age' must be a number."

    try:
        bmi = float(data["bmi"])
        if bmi < 5 or bmi > 80:
            return False, "Field 'bmi' must be between 5 and 80."
    except (ValueError, TypeError):
        return False, "Field 'bmi' must be a number."

    try:
        children = int(data["children"])
        if children < 0 or children > 20:
            return False, "Field 'children' must be between 0 and 20."
    except (ValueError, TypeError):
        return False, "Field 'children' must be an integer."

    sex = str(data["sex"]).lower().strip()
    if sex not in VALID_SEX:
        return False, f"Field 'sex' must be one of {sorted(VALID_SEX)}."

    smoker = str(data["smoker"]).lower().strip()
    if smoker not in VALID_SMOKER:
        return False, f"Field 'smoker' must be one of {sorted(VALID_SMOKER)}."

    region = str(data["region"]).lower().strip()
    if region not in VALID_REGION:
        return False, f"Field 'region' must be one of {sorted(VALID_REGION)}."

    return True, None


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ok",
        "message": "Medical Insurance Cost Prediction API is running.",
        "model_loaded": model is not None,
        "endpoints": {
            "GET /": "Health check",
            "POST /predict": "Predict insurance charges. Body: {age, sex, bmi, children, smoker, region}",
        },
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "status": "error",
            "message": f"Model not loaded on server. {model_load_error or ''}".strip(),
        }), 500

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"status": "error", "message": "Request body must be valid JSON."}), 400

    is_valid, error_message = validate_input(data)
    if not is_valid:
        return jsonify({"status": "error", "message": error_message}), 400

    try:
        input_df = pd.DataFrame([{
            "age": float(data["age"]),
            "sex": str(data["sex"]).lower().strip(),
            "bmi": float(data["bmi"]),
            "children": int(data["children"]),
            "smoker": str(data["smoker"]).lower().strip(),
            "region": str(data["region"]).lower().strip(),
        }])

        prediction = model.predict(input_df)[0]
        prediction = round(float(prediction), 2)

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "currency": "USD",
            "input": data,
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": f"Prediction failed: {str(e)}"}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "message": "Endpoint not found."}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"status": "error", "message": "Method not allowed."}), 405


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
