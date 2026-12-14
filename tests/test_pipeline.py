from predict import score_url
from train import make_demo_dataset, run_benchmark


def test_stratified_benchmark_and_predict(tmp_path):
    df = make_demo_dataset(n_samples=600, random_state=42)
    results = run_benchmark(
        df,
        target_col="is_fraud",
        drop_cols=["timestamp"],
        n_splits=3,
        output_dir=tmp_path,
    )
    assert len(results) == 4
    model_file = tmp_path / "best_model.joblib"
    assert model_file.exists()
    assert (tmp_path / "metrics.json").exists()

    pred = score_url("http://verify-paypal.123.xyz/auth?id=99", str(model_file))
    assert pred["label"] in {"PHISHING", "LEGITIMATE"}
    assert 0.0 <= pred["probability"] <= 1.0


def test_chronological_benchmark(tmp_path):
    df = make_demo_dataset(n_samples=600, random_state=42)
    results = run_benchmark(
        df,
        target_col="is_fraud",
        time_col="timestamp",
        n_splits=3,
        output_dir=tmp_path,
    )
    assert len(results) == 4
    assert (results["test_pr_auc"] >= 0).all()
