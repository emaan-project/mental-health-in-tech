import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .base import BaseProcessor

TARGET_NAME = "treatment"
DROP_KEYWORDS = ["why or why not", "what condition", "condition(s)"]
# Leakage list from Member A's prepare_model_data.py (the target itself is handled separately)
LEAKAGE_KEYWORDS = ["diagnos", "medical leave", "anonymity",
                    "previous employer", "mental health disorder"]


def find_col(df, keyword):
    for c in df.columns:
        if keyword.lower() in c.lower():
            return c
    raise KeyError(f"Column not found: {keyword}")


def std_gender(value):
    if pd.isna(value):
        return "Other"
    g = str(value).lower().strip()
    if any(k in g for k in ["trans", "non", "queer", "fluid", "agender", "androgyn"]):
        return "Other"
    if "female" in g or "woman" in g or g in {"f", "fem", "femail"}:
        return "Female"
    if g in {"m", "dude", "mail", "malr", "cisdude"} or re.fullmatch(
        r"(cis(gender)?[- ]?)?(male|man)( \(cis\))?\.?", g
    ):
        return "Male"
    return "Other"


class Cleaner(BaseProcessor):
    def __init__(self, df, target_keyword="sought treatment"):
        super().__init__(df)
        self.target_keyword = target_keyword
        self.encoders = {}
        self.scaler = None
        self.scaled_cols = []

    def drop_text_columns(self):
        drop = [c for c in self.df.columns if any(k in c.lower() for k in DROP_KEYWORDS)]
        self.df = self.df.drop(columns=drop)
        self.logger.info("Dropped %d text/condition columns", len(drop))
        return self

    def drop_leakage_columns(self):
        drop = [c for c in self.df.columns
                if c != TARGET_NAME and any(k in c.lower() for k in LEAKAGE_KEYWORDS)]
        self.df = self.df.drop(columns=drop)
        self.logger.info("Dropped %d leakage-risk columns", len(drop))
        return self

    def make_target(self):
        col = find_col(self.df, self.target_keyword)
        s = self.df[col]
        if s.dtype == object:
            s = s.astype(str).str.lower().str.strip().map(
                {"yes": 1, "true": 1, "1": 1, "no": 0, "false": 0, "0": 0}
            )
        self.df = self.df.drop(columns=[col])
        self.df[TARGET_NAME] = pd.to_numeric(s, errors="coerce")
        self.df = self.df.dropna(subset=[TARGET_NAME]).reset_index(drop=True)
        self.df[TARGET_NAME] = self.df[TARGET_NAME].astype(int)
        return self

    def standardize_gender(self):
        col = find_col(self.df, "your gender")
        self.df[col] = self.df[col].apply(std_gender)
        return self

    def fix_age(self, low=18, high=80):
        col = find_col(self.df, "your age")
        age = pd.to_numeric(self.df[col], errors="coerce")
        age[(age < low) | (age > high)] = np.nan
        self.df[col] = age  # NaN values are filled with the median later
        return self

    def fill_missing(self):
        for c in self.df.columns:
            if c == TARGET_NAME:
                continue
            if pd.api.types.is_numeric_dtype(self.df[c]):
                med = self.df[c].median()
                self.df[c] = self.df[c].fillna(0 if pd.isna(med) else med)
            else:
                self.df[c] = self.df[c].fillna("Unknown")
        return self

    def encode_and_scale(self):
        feats = [c for c in self.df.columns if c != TARGET_NAME]
        for c in feats:
            if not pd.api.types.is_numeric_dtype(self.df[c]):
                enc = LabelEncoder()
                self.df[c] = enc.fit_transform(self.df[c].astype(str))
                self.encoders[c] = enc
        self.scaled_cols = [
            c for c in feats if c not in self.encoders and self.df[c].nunique() > 2
        ]
        if self.scaled_cols:
            self.scaler = StandardScaler()
            self.df[self.scaled_cols] = self.scaler.fit_transform(self.df[self.scaled_cols])
        return self

    def run(self, encode=True, drop_leakage=False):
        """encode=False keeps text columns as text (Member A's model encodes them itself)."""
        self.drop_text_columns().make_target()
        if drop_leakage:
            self.drop_leakage_columns()
        self.standardize_gender().fix_age().fill_missing()
        if encode:
            self.encode_and_scale()
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        self.logger.info("Cleaned shape: %s", self.df.shape)
        return self.df
