# Mental Health in Tech: Treatment-Seeking Prediction

Uses the OSMI Mental Health in Tech Survey 2016 to predict whether a respondent has
sought treatment from a mental health professional, and to visualize the patterns behind it.
For exploration and education only. This is not a clinical or diagnostic tool.

Dataset: https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016/data (CC BY-SA 4.0)

## Setup

1. Download the CSV from Kaggle and save it as `data/survey.csv`.
2. Install the requirements:

```
pip install -r requirements.txt
```

## Run the pipeline

```
python -m src.pipeline
```

This loads and cleans the data, runs the analysis, trains the model, and saves
`cleaned.csv`, `metrics.json`, `feature_importance.csv` and `model.joblib` in `outputs/`.

Use it from code:

```python
from src.pipeline import Pipeline

result = Pipeline("data/survey.csv").run()
result["cleaned"]    # cleaned dataframe
result["analysis"]   # descriptive statistics, missing values, correlation
result["metrics"]    # accuracy, f1_score, confusion_matrix, classification_report
result["importance"] # feature importance dataframe
result["model"]      # trained TreatmentModel
```

## Run the tests

```
python -m pytest
```

## Run the app

```
streamlit run app.py
```

## Project structure

- `analyzer.py`, `model.py`, `prepare_model_data.py`, `train_model.py`: analysis and model (Member A)
- `src/loader.py`: validates and loads the CSV
- `src/cleaner.py`: cleaning (missing values, ages, gender, leakage columns)
- `src/pipeline.py`: runs loader, cleaner, analyzer and model in order
- `tests/`: tests for the loader, cleaner and pipeline


## How to run

1. Install the libraries:

   pip install -r requirements.txt

2. Put the survey file in the data folder and name it survey.csv.

3. Run the pipeline to create the cleaned data, metrics and model in the outputs folder:

   python -m src.pipeline

4. Start the Streamlit app:

   streamlit run app.py

5. Open the address shown in the terminal, usually localhost:8501.

## App pages

- Overview: project goal, dataset facts, disclaimer and a download button for the cleaned data.
- Data Explorer: filters, feature and chart type selection, and a download button for filtered data.
- Analysis: descriptive statistics, correlation heatmap and outlier boxplot.
- Model Performance: accuracy, F1-score, confusion matrix and feature importance.
- Predict: a form that returns a yes or no prediction with a probability.

This tool is for exploration and education only. It is not a clinical or diagnostic tool.

## Screenshots

See the screenshots folder.