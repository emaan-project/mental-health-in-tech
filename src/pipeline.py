import json
import logging
import os

import joblib

# Member A ke modules (repo ke root mein hain)
from analyzer import Analyzer
from model import TreatmentModel

from .cleaner import TARGET_NAME, Cleaner
from .loader import DataLoader

logger = logging.getLogger("Pipeline")


class Pipeline:
    """Composition: loader -> cleaner -> analyzer (A) -> model (A) ko order mein chalata hai."""

    def __init__(self, path, output_dir="outputs"):
        self.loader = DataLoader(path)
        self.output_dir = output_dir

    def run(self, save=True):
        raw = self.loader.load()
        self.cleaner = Cleaner(raw)
        cleaned = self.cleaner.run(encode=False, drop_leakage=True)

        self.analyzer = Analyzer(cleaned)
        analysis = {
            "describe": self.analyzer.descriptive_statistics(),
            "missing": self.analyzer.missing_values(),
            "correlation": self.analyzer.correlation_analysis(),
        }

        X = cleaned.drop(columns=[TARGET_NAME])
        y = cleaned[TARGET_NAME]
        self.model = TreatmentModel()
        res = self.model.train(X, y)
        metrics = {
            "accuracy": float(res["accuracy"]),
            "f1_score": float(res["f1_score"]),
            "confusion_matrix": res["confusion_matrix"].tolist(),
            "classification_report": res["classification_report"],
        }
        importance = res["feature_importance"]

        if save:
            os.makedirs(self.output_dir, exist_ok=True)
            cleaned.to_csv(os.path.join(self.output_dir, "cleaned.csv"), index=False)
            importance.to_csv(os.path.join(self.output_dir, "feature_importance.csv"), index=False)
            with open(os.path.join(self.output_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            # model.pipeline mein preprocessing + RandomForest dono hain
            joblib.dump(self.model.pipeline, os.path.join(self.output_dir, "model.joblib"))
            logger.info("Outputs saved in %s", self.output_dir)

        return {"raw": raw, "cleaned": cleaned, "analysis": analysis,
                "metrics": metrics, "importance": importance, "model": self.model}


if __name__ == "__main__":
    out = Pipeline("data/survey.csv").run()
    print("Accuracy:", out["metrics"]["accuracy"])
    print("F1:", out["metrics"]["f1_score"])
