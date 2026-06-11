from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("rf_penguin_model.pkl")
encoder = joblib.load("species_encoder.pkl")

@app.route("/")
def home():
    return render_template("index.html", prediction_text=None)

@app.route("/predict", methods=["POST"])
def predict():

    bill_length = float(request.form["bill_length"])
    bill_depth = float(request.form["bill_depth"])
    flipper_length = float(request.form["flipper_length"])
    body_mass = float(request.form["body_mass"])

    features = np.array([
        [bill_length, bill_depth, flipper_length, body_mass]
    ])

    prediction = model.predict(features)

    species = encoder.inverse_transform(prediction)

    result = f"Predicted Penguin: {species[0]}"

    return render_template(
        "index.html",
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)