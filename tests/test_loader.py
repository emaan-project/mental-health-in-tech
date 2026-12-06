import pytest

from src.loader import DataLoader, DataLoadError


def test_wrong_file_type(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("x")
    with pytest.raises(DataLoadError):
        DataLoader(str(p)).load()


def test_missing_file(tmp_path):
    with pytest.raises(DataLoadError):
        DataLoader(str(tmp_path / "nope.csv")).load()


def test_empty_file(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("")
    with pytest.raises(DataLoadError):
        DataLoader(str(p)).load()


def test_missing_target_column(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(DataLoadError):
        DataLoader(str(p)).load()


def test_valid_load(csv_path):
    df = DataLoader(csv_path).load()
    assert len(df) == 300
