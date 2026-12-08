# Used Car Price Prediction (XGBoost + Streamlit)

A Python machine learning web application built with **XGBoost**, **Scikit-learn**, and **Streamlit** to predict used car prices using a pre-trained regression model (`car_price_xgboost_model.pkl`).

---

## How It Works

```mermaid
flowchart LR
    A["User Input (Car Specs in Streamlit UI)"] --> B["Pandas / NumPy Feature Preparation"]
    B --> C["Pre-trained XGBoost Regressor (.pkl)"]
    C --> D["Predicted Car Price Output"]
```

## Repository Contents

- `car_price_prediction.py` — Streamlit web application for interactive car price inference
- `car_price_xgboost_model.pkl` — Serialized XGBoost model loaded via `joblib`
- `requirements.txt` — Pinned Python dependencies

## Tech Stack

- **Language:** Python
- **ML & Data:** XGBoost (`2.1.4`), Scikit-learn (`1.6.1`), Pandas, NumPy, Joblib
- **App Interface:** Streamlit

## Model Evaluation *(Optional — Update with Your Notebook Metrics)*

> Add your training/test evaluation metrics here (e.g., `R²`, `RMSE`, `MAE`, and dataset size) from your experiment notebook to make the ML benchmark immediately visible to recruiters.

## Running Locally

```bash
pip install -r requirements.txt
streamlit run car_price_prediction.py
```

---

## Author

**Fadhil Ahmad Izzati**  
- LinkedIn: [linkedin.com/in/fadhilahmad](https://www.linkedin.com/in/fadhilahmad)  
- Email: `fadhilizzati11@gmail.com`  
- GitHub: [github.com/Ragen11](https://github.com/Ragen11)
