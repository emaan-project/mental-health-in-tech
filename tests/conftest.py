import numpy as np
import pandas as pd
import pytest

TARGET = "Have you ever sought treatment for a mental health issue from a mental health professional?"


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 300
    fam = rng.choice(["Yes", "No", "I don't know"], n)
    treat = np.where((fam == "Yes") & (rng.random(n) < 0.85), 1,
                     (rng.random(n) < 0.35).astype(int))
    genders = ["Male", "male", "M", "Female", "female", "F", "Other", "non-binary",
               "male (cis)", "Female (trans)", "Genderqueer", None]
    ages = rng.integers(20, 60, n).astype(float)
    ages[0], ages[1], ages[2] = 3, 323, np.nan
    df = pd.DataFrame({
        "Are you self-employed?": rng.integers(0, 2, n),
        "How many employees does your company or organization have?":
            rng.choice(["1-5", "6-25", "100-500", None], n),
        "Is your employer primarily a tech/IT employer?": rng.choice([1.0, 0.0, np.nan], n),
        "Do you have a family history of mental illness?": fam,
        "Do you currently have a mental health disorder?": rng.choice(["Yes", "No", "Maybe"], n),
        "Have you been diagnosed with a mental health condition by a medical professional?":
            rng.choice(["Yes", "No"], n),
        "What is your age?": ages,
        "What is your gender?": rng.choice(genders, n),
        "What country do you live in?": rng.choice(["United States", "India", "UK"], n),
        "Why or why not?": rng.choice(["text a", "text b", None], n),
        "If yes, what condition(s) have you been diagnosed with?": rng.choice(["Anxiety", None], n),
        TARGET: treat,
    })
    return df


@pytest.fixture
def csv_path(raw_df, tmp_path):
    p = tmp_path / "survey.csv"
    raw_df.to_csv(p, index=False)
    return str(p)
