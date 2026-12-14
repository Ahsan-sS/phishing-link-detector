import argparse
import joblib
from src.url_features import extract_url_features


def score_url(url: str, model_path: str = "outputs/best_model.joblib") -> dict:
    artifact = joblib.load(model_path)
    X_url = extract_url_features([url])[artifact["features"]]
    prob = float(artifact["model"].predict_proba(X_url)[0, 1])
    label = "PHISHING" if prob >= artifact["threshold"] else "LEGITIMATE"
    return {
        "url": url,
        "label": label,
        "probability": round(prob, 4),
        "threshold": round(float(artifact["threshold"]), 4),
        "model": artifact["name"],
        "features": X_url.iloc[0].to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a URL using the trained phishing detector.")
    parser.add_argument("--url", type=str, help="URL to check. Prompts interactively if omitted.")
    parser.add_argument("--model", type=str, default="outputs/best_model.joblib")
    args = parser.parse_args()

    url = args.url or input("Enter URL to check: ").strip()
    result = score_url(url, args.model)
    print(f"URL:        {result['url']}")
    print(f"Prediction: {result['label']} (score={result['probability']}, threshold={result['threshold']}, model={result['model']})")


if __name__ == "__main__":
    main()
