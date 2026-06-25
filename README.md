# Voyager

Voyager is a Streamlit travel analytics app for flight price prediction, hotel recommendations, and executive travel demand insights.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens at `http://localhost:8501`.

## Demo Login

Username: `demo`

Password: `demo123`

## Required Runtime Files

- `streamlit_app.py`
- `flights.csv`
- `hotels.csv`
- `users.csv`
- `models/flight_price_model.pkl`
- `models/hotel_model.pkl`
- `requirements.txt`
- `.streamlit/config.toml`

`data/user_profiles.json` is local runtime state and is recreated automatically when needed.
