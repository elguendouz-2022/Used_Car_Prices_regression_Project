import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
META_PATH = os.path.join(BASE_DIR, "model", "columns.json")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# Load model and metadata on startup
model = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    metadata = json.load(f)

REFERENCE_YEAR = metadata["reference_year"]
MAE = metadata.get("mae", 3200.0)
FEATURE_COLUMNS = metadata["feature_columns"]
MAKE_MODELS = metadata["make_models"]
OPTIONS = metadata["options"]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    price_range = None
    error = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            year = int(form_data["year"])
            odometer = float(form_data["odometer"])
            fuel = form_data["fuel"]

            # Match training rule: EVs have 0 cylinders
            if fuel.strip().lower() == "electric":
                cylinders = 0.0
            else:
                cylinders = float(form_data["cylinders"])

            if odometer < 0 or year < 1950 or year > REFERENCE_YEAR + 1:
                raise ValueError("Please enter a valid vehicle year and non-negative mileage.")

            # Match training feature engineering
            car_age = REFERENCE_YEAR - year
            miles_per_year = odometer / max(car_age, 1)

            input_row = {
                "year": year,
                "manufacturer": form_data["manufacturer"],
                "model": form_data["model"],
                "condition": form_data["condition"],
                "cylinders": cylinders,
                "fuel": fuel,
                "odometer": odometer,
                "title_status": form_data["title_status"],
                "transmission": form_data["transmission"],
                "drive": form_data["drive"],
                "type": form_data["type"],
                "state": form_data["state"],
                "car_age": car_age,                  # <-- Added missing feature!
                "miles_per_year": miles_per_year,
            }

            input_df = pd.DataFrame([input_row])[FEATURE_COLUMNS]
            raw_pred = float(model.predict(input_df)[0])

            est_price = max(raw_pred, 1000.0)
            low_est = max(est_price - MAE, 1000.0)
            high_est = est_price + MAE

            prediction = f"${est_price:,.2f}"
            price_range = f"${low_est:,.0f} – ${high_est:,.0f}"

        except (ValueError, KeyError) as e:
            error = f"Invalid input: {e}"

    return render_template(
        "index.html",
        make_models=MAKE_MODELS,
        options=OPTIONS,
        reference_year=REFERENCE_YEAR,
        prediction=prediction,
        price_range=price_range,
        error=error,
        form_data=form_data,
    )


if __name__ == "__main__":
    app.run(debug=True)