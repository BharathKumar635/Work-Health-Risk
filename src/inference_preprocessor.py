"""
Raw-to-processed feature adapter for inference.

This fallback is used when the original fitted ColumnTransformer artifact is not
available, but the processed training CSVs are present. It reproduces the saved
processed feature layout closely enough for the Flask app to make predictions
from raw form inputs.
"""

import re

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ProcessedFeatureAdapter(BaseEstimator, TransformerMixin):
    """Convert raw Flask form features into the processed training columns."""

    NUMERIC_RANGES = {
        "Age": (15.0, 100.0),
        "Academic Pressure": (0.0, 5.0),
        "Work Pressure": (0.0, 5.0),
        "CGPA": (0.0, 10.0),
        "Study Satisfaction": (0.0, 5.0),
        "Job Satisfaction": (0.0, 5.0),
        "Work/Study Hours": (0.0, 24.0),
        "Financial Stress": (1.0, 5.0),
    }

    def __init__(self, output_columns=None, numeric_stats=None):
        self.output_columns = list(output_columns or [])
        self.numeric_stats = numeric_stats or {}

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        raw = pd.DataFrame(X).copy()
        processed = pd.DataFrame(0.0, index=raw.index, columns=self.output_columns)

        for column in self.output_columns:
            if column.startswith("num__"):
                source = column.replace("num__", "", 1)
                processed[column] = self._scale_numeric(raw.get(source), source, column)
            elif column.startswith("cat__"):
                source, category = self._split_categorical_column(column)
                if source in raw:
                    values = raw[source].astype(str).str.strip().str.lower()
                    processed[column] = (values == category).astype(float)

        return processed

    def _scale_numeric(self, values, source, output_column):
        if values is None:
            return 0.0

        numeric = pd.to_numeric(values, errors="coerce")
        raw_min, raw_max = self.NUMERIC_RANGES.get(source, (numeric.min(), numeric.max()))
        stats = self.numeric_stats.get(output_column, {})
        proc_min = stats.get("min", -1.0)
        proc_max = stats.get("max", 1.0)

        numeric = numeric.fillna((raw_min + raw_max) / 2.0).clip(raw_min, raw_max)
        if raw_max == raw_min:
            return 0.0

        normalized = (numeric - raw_min) / (raw_max - raw_min)
        return proc_min + normalized * (proc_max - proc_min)

    @staticmethod
    def _split_categorical_column(column):
        body = column.replace("cat__", "", 1)
        match = re.match(r"(.+)_([^_]+)$", body)
        if not match:
            return body, ""
        source, category = match.groups()
        return source, category
