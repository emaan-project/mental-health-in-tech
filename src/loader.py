import logging
import os

import pandas as pd

logger = logging.getLogger("DataLoader")


class DataLoadError(Exception):
    pass


class DataLoader:
    def __init__(self, path, target_keyword="sought treatment"):
        self.path = str(path)
        self.target_keyword = target_keyword

    def load(self):
        if not self.path.lower().endswith(".csv"):
            raise DataLoadError("File .csv honi chahiye")
        if not os.path.exists(self.path):
            raise DataLoadError(f"File nahi mili: {self.path}")
        if os.path.getsize(self.path) == 0:
            raise DataLoadError("File khali hai")
        try:
            df = pd.read_csv(self.path)
        except Exception as e:
            raise DataLoadError(f"CSV parh nahi sakay: {e}")
        if df.empty:
            raise DataLoadError("File mein koi rows nahi")
        if not any(self.target_keyword.lower() in c.lower() for c in df.columns):
            raise DataLoadError("Target column nahi mila")
        logger.info("Loaded %s rows x %s columns", *df.shape)
        return df
