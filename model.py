import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


class TreatmentModel:

    def __init__(self):
        self.pipeline = None

    def train(self, X, y):

        numeric_columns = X.select_dtypes(
            include="number"
        ).columns

        categorical_columns = X.select_dtypes(
            exclude="number"
        ).columns

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessing = ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ])

        self.pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("model", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced"
            ))
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        self.pipeline.fit(X_train, y_train)

        predictions = self.pipeline.predict(X_test)

        # Calculate feature importance
        feature_names = self.pipeline.named_steps[
            "preprocessing"
        ].get_feature_names_out()

        importance_values = self.pipeline.named_steps[
            "model"
        ].feature_importances_

        feature_importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        feature_importance = feature_importance.sort_values(
            by="Importance",
            ascending=False
        )

        return {
            "accuracy": accuracy_score(y_test, predictions),

            "f1_score": f1_score(
                y_test,
                predictions,
                average="binary",
                zero_division=0
            ),

            "confusion_matrix": confusion_matrix(
                y_test,
                predictions
            ),

            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0
            ),

            "feature_importance": feature_importance
        }

    def predict(self, X):

        if self.pipeline is None:
            raise ValueError("Model has not been trained yet.")

        return self.pipeline.predict(X)