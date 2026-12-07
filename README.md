# Used Car Price Prediction (XGBoost + Streamlit)

A Python machine learning web application built with **XGBoost**, **Scikit-learn**, and **Streamlit** to predict car prices using a pre-trained regression model (`car_price_xgboost_model.pkl`).

## How It Works

```mermaid
flowchart LR
    A["User Input (Car Specs in Streamlit UI)"] --> B["Pandas / NumPy Preprocessing"]
    B --> C["Pre-trained XGBoost Model (.pkl)"]
    C --> D["Predicted Car Price Output"]
```

## Repository Contents

- `car_price_prediction.py` — Streamlit application for interactive car price inference
- `car_price_xgboost_model.pkl` — Serialized XGBoost model
- `requirements.txt` — Python dependencies

## Tech Stack

- Python
- XGBoost (`2.1.4`), Scikit-learn (`1.6.1`)
- Pandas, NumPy, Joblib
- Streamlit

## Running Locally

```bash
pip install -r requirements.txt
streamlit run car_price_prediction.py
```
