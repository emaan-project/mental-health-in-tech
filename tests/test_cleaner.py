from src.cleaner import Cleaner, TARGET_NAME, find_col, std_gender


def test_no_missing_values(raw_df):
    out = Cleaner(raw_df).run()
    assert out.isna().sum().sum() == 0


def test_text_columns_dropped(raw_df):
    out = Cleaner(raw_df).run()
    assert not any("why or why not" in c.lower() or "what condition" in c.lower()
                   for c in out.columns)


def test_age_valid(raw_df):
    c = Cleaner(raw_df).fix_age()
    age = c.df[find_col(c.df, "your age")].dropna()
    assert age.between(18, 80).all()


def test_gender_standard(raw_df):
    c = Cleaner(raw_df).standardize_gender()
    assert set(c.df[find_col(c.df, "your gender")]) <= {"Male", "Female", "Other"}


def test_std_gender_cases():
    assert std_gender("Female") == "Female"
    assert std_gender("male (cis)") == "Male"
    assert std_gender("Female (trans)") == "Other"
    assert std_gender(None) == "Other"


def test_target_binary_and_numeric(raw_df):
    out = Cleaner(raw_df).run()
    assert set(out[TARGET_NAME].unique()) <= {0, 1}
    assert all(out.drop(columns=[TARGET_NAME]).dtypes.map(lambda d: d.kind in "if"))


def test_leakage_columns_dropped_and_text_kept(raw_df):
    out = Cleaner(raw_df).run(encode=False, drop_leakage=True)
    assert not any("diagnos" in c.lower() or "mental health disorder" in c.lower()
                   for c in out.columns)
    assert TARGET_NAME in out.columns
    assert out.isna().sum().sum() == 0
    assert out.drop(columns=[TARGET_NAME]).select_dtypes(exclude="number").shape[1] > 0
