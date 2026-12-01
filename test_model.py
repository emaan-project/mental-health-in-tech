import pandas as pd

from model import TreatmentModel


def create_sample_data():
    X = pd.DataFrame({
        "Age": [22, 25, 30, 35, 28, 40, 32, 26, 45, 29,
                31, 24, 38, 27, 33, 41, 36, 23, 39, 34],

        "Gender": [
            "Male", "Female", "Male", "Female", "Female",
            "Male", "Female", "Male", "Female", "Male",
            "Female", "Male", "Female", "Male", "Female",
            "Male", "Female", "Male", "Female", "Male"
        ]
    })

    y = pd.Series([
        0, 1, 0, 1, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0, 1, 0
    ])

    return X, y


def test_model_training():
    X, y = create_sample_data()

    model = TreatmentModel()
    results = model.train(X, y)

    assert model.pipeline is not None
    assert "accuracy" in results
    assert "f1_score" in results


def test_confusion_matrix():
    X, y = create_sample_data()

    model = TreatmentModel()
    results = model.train(X, y)

    assert results["confusion_matrix"].shape == (2, 2)


def test_feature_importance():
    X, y = create_sample_data()

    model = TreatmentModel()
    results = model.train(X, y)

    assert "feature_importance" in results
    assert not results["feature_importance"].empty


def test_prediction():
    X, y = create_sample_data()

    model = TreatmentModel()
    model.train(X, y)

    predictions = model.predict(X.iloc[:3])

    assert len(predictions) == 3