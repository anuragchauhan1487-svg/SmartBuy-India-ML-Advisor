# SmartBuy India | Price Comparison & ML Forecast Advisor

A Streamlit web application comparing prices and hidden trade-offs across Indian platforms for **Electronics**, **Fashion**, **Groceries**, and **Flights**, paired with **Random Forest (`scikit-learn`)** price and fare forecasting models.

## Features
- **Compare Electronics, Fashion, Groceries & Flights:** Side-by-side store comparisons, card/coupon slicers, and hidden-flaw diagnostics.
- **ML Price & Fare Forecasts:** Trained `RandomForestRegressor` pipelines (`joblib`) predicting expected prices across categories, calendar seasons, and flight booking windows.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py