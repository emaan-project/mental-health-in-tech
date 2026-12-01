import pandas as pd
from analyzer import Analyzer


def create_sample_data():
    data = pd.DataFrame({
        "Age": [25, 30, 35, 40],
        "Hours": [8, 6, 7, 9],
        "Score": [70, 80, 85, 90]
    })

    return data


def test_descriptive_statistics():
    data = create_sample_data()
    analyzer = Analyzer(data)

    result = analyzer.descriptive_statistics()

    assert isinstance(result, pd.DataFrame)
    assert "Age" in result.columns


def test_missing_values():
    data = pd.DataFrame({
        "Age": [25, None, 35],
        "Hours": [8, 6, None]
    })

    analyzer = Analyzer(data)
    result = analyzer.missing_values()

    assert result["Age"] == 1
    assert result["Hours"] == 1


def test_correlation_analysis():
    data = create_sample_data()
    analyzer = Analyzer(data)

    result = analyzer.correlation_analysis()

    assert isinstance(result, pd.DataFrame)
    assert "Age" in result.columns
    assert "Hours" in result.columns