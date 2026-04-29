from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
from pytorch_tabnet.tab_model import TabNetClassifier

app = Flask(__name__)

# Load trained model
model = TabNetClassifier()
model.load_model("model/tabnet_stroke.zip")

# Load encoders
encoders = joblib.load("model/encoders.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Encode categorical features
    gender = encoders["gender"].transform([data["gender"]])[0]
    ever_married = encoders["ever_married"].transform([data["ever_married"]])[0]
    work_type = encoders["work_type"].transform([data["work_type"]])[0]
    residence = encoders["Residence_type"].transform([data["Residence_type"]])[0]
    smoking = encoders["smoking_status"].transform([data["smoking_status"]])[0]

    # Arrange features in correct order
    features = np.array([[gender,
                          float(data["age"]),
                          int(data["hypertension"]),
                          int(data["heart_disease"]),
                          ever_married,
                          work_type,
                          residence,
                          float(data["avg_glucose_level"]),
                          float(data["bmi"]),
                          smoking]])

    probs = model.predict_proba(features)
    probability = float(probs[0][1])

    # ✅ Multi-Level Risk Classification
    if probability >= 0.7:
        risk = "VERY HIGH"
    elif probability >= 0.4:
        risk = "HIGH"
    elif probability >= 0.2:
        risk = "MODERATE"
    else:
        risk = "LOW"

    return jsonify({
        "Probability": probability,
        "Risk_Level": risk
    })

if __name__ == "__main__":
    app.run(debug=True)
