# 🚗 Used Car Price Prediction (Regression)

An end-to-end machine learning project and web application that predicts used car prices across the United States based on vehicle specifications, mileage, condition, and location.

## 📌 Project Overview
Pricing used vehicles accurately is challenging due to wide variations across makes, models, vehicle age, mileage, and regional markets. This project cleans over 400,000 US used vehicle listings, engineers domain-specific features, and trains a leak-free Gradient Boosting regression pipeline deployed inside an interactive web app.

### Key Highlights
* **Leak-Free Preprocessing:** Splits data prior to feature engineering and encapsulates `TargetEncoder` and `OneHotEncoder` inside a Scikit-Learn `Pipeline`.
* **Log-Transformed Target:** Uses `TransformedTargetRegressor` (`np.log1p` / `np.expm1`) with `HistGradientBoostingRegressor` to handle right-skewed vehicle prices.
* **Domain Feature Engineering:** Computes `miles_per_year` dynamically using a saved `reference_year` to prevent data drift in production.
* **Outlier & Anomaly Filtering:** Combines global bounds with group-relative median price ratios (`0.3x` to `2.5x` per make/model/year) to remove spam listings and salvage outliers.

---

## 📊 Model Performance
Evaluated on a 20% hold-out test set:
* **R² Score:** `0.8805`
* **Mean Absolute Error (MAE):** `$2,956.29`

---

## 📂 Project Structure
```text
used-car-prices-regression/
├── app/                  # Web application source code
├── data/
│   ├── raw/              # Raw dataset (excluded from Git via .gitignore)
│   └── cleaned/          # Processed dataset ready for training
├── model/
│   ├── model.pkl         # Trained Scikit-Learn pipeline
│   └── columns.json      # Model metadata, reference year, and UI dropdown options
├── notebooks/            # Exploratory data analysis & data cleaning notebooks
├── templates/            # HTML templates for the web interface
├── .gitignore
├── train.py              # Model training and metadata export script
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack
* **Data Processing:** Python, Pandas, NumPy
* **Machine Learning:** Scikit-Learn (`HistGradientBoostingRegressor`, `TargetEncoder`, `ColumnTransformer`, `TransformedTargetRegressor`)
* **Model Serialization:** Joblib, JSON
* **Web Application:** Python, HTML/CSS

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com](https://github.com/elguendouz-2022/Used_Car_Prices_regression_Project)
cd used-car-prices-regression
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web App
```bash
python app/app.py
```
Then open your browser and go to **`http://127.0.0.1:5000`**.
*(Note: To retrain the model from scratch, download the [Craigslist Cars/Trucks Dataset](https://kaggle.com) from Kaggle, place `vehicles.csv` inside `data/raw/`, run the data cleaning pipeline, and execute `python train.py`.)*
