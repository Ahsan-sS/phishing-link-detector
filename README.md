# Phishing Link Detector & Imbalanced ML Benchmark

Leakage-free `ColumnTransformer` + `Pipeline` benchmark comparing **Logistic Regression**, **Random Forest**, **XGBoost**, and **LightGBM** for imbalanced phishing/fraud detection, with CLI and web (`index.html`) URL scanning.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Train & benchmark (saves model + metrics to outputs/)
python train.py --demo

# 2. Score a URL from the terminal
python predict.py --url "http://verify-paypal.123.xyz/auth?id=9912"

# 3. Launch the web UI (type URLs directly in index.html)
python app.py
# Open http://127.0.0.1:8000 in your browser

# 4. Run tests
pytest -v
```

## Using Your Own Phishing URL CSV
```bash
python train.py --data data/phishing_urls.csv --url-col url --target is_phishing --beta 2.0
```
