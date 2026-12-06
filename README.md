# Mental Health in Tech: Treatment-Seeking Prediction

OSMI Mental Health in Tech Survey 2016 se predict karta hai ke respondent ne
professional treatment liya ya nahi. Sirf education/exploration ke liye, clinical tool nahi.

Dataset: https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016/data (CC BY-SA 4.0)

## Setup
1. Kaggle se CSV download karein, `data/survey.csv` naam se rakhein.
2. `pip install -r requirements.txt`

## Pipeline chalana
```
python -m src.pipeline
```
`outputs/` mein cleaned.csv, metrics.json, feature_importance.csv, model.joblib ban jayengi.

Code mein:
```python
from src.pipeline import Pipeline
result = Pipeline("data/survey.csv").run()
result["metrics"], result["cleaned"], result["importance"], result["model"]
```

## Tests
```
python -m pytest
```

## App
```
streamlit run app.py
```

## Structure
- `analyzer.py`, `model.py`, `prepare_model_data.py`, `train_model.py` (Member A)
- `src/loader.py` validate + load (Member B)
- `src/cleaner.py` cleaning (Member B)
- `src/pipeline.py` sab ko order mein chalata hai (Member B)
- `tests/` loader, cleaner, pipeline ke tests
