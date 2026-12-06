import os

from src.pipeline import Pipeline


def test_full_pipeline(csv_path, tmp_path):
    out = tmp_path / "out"
    res = Pipeline(csv_path, str(out)).run()
    assert 0 <= res["metrics"]["accuracy"] <= 1
    assert 0 <= res["metrics"]["f1_score"] <= 1
    assert {"describe", "missing", "correlation"} <= set(res["analysis"])
    for f in ["cleaned.csv", "metrics.json", "model.joblib", "feature_importance.csv"]:
        assert os.path.exists(out / f)
