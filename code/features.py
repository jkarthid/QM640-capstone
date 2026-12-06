# -*- coding: utf-8 -*-
"""Shared feature engineering for training (final_models.py) and scoring (predict.py).

Only variables known at the start of a school year are used. Period grades
G1 and G2 are never used as predictors because they would leak the outcome.
"""
import numpy as np
import pandas as pd

NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
           "famrel", "freetime", "goout", "Dalc", "Walc", "absences"]

# raw column -> (encoded name, value coded as 1)
BINARY = {
    "school": ("school_gp", "GP"), "sex": ("sex_male", "M"),
    "address": ("address_urban", "U"), "famsize": ("famsize_le3", "LE3"),
    "Pstatus": ("pstatus_together", "T"), "schoolsup": ("schoolsup_yes", "yes"),
    "famsup": ("famsup_yes", "yes"), "paid": ("paid_yes", "yes"),
    "activities": ("activities_yes", "yes"), "nursery": ("nursery_yes", "yes"),
    "higher": ("higher_yes", "yes"), "internet": ("internet_yes", "yes"),
    "romantic": ("romantic_yes", "yes"),
}

# attributes used by the original UCI merge script to identify the same student
STUDENT_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
                "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]

FEATURES = NUMERIC + [v[0] for v in BINARY.values()] + ["course_por"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 26-column model matrix from raw UCI-format records."""
    required = NUMERIC + list(BINARY) + ["course"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    X = df[NUMERIC].astype(float).copy()
    for col, (name, true_val) in BINARY.items():
        X[name] = (df[col].astype(str).str.strip() == true_val).astype(float)
    X["course_por"] = (df["course"].astype(str).str.lower().str.startswith("por")).astype(float)
    if X.isna().any().any():
        # median imputation keeps scoring robust to occasional blanks in new data
        X = X.fillna(X.median(numeric_only=True))
    return X[FEATURES]


def risk_reasons(row: pd.Series) -> str:
    """Plain-language flags shown to teachers next to each risk score."""
    flags = []
    if row["failures"] >= 1:
        flags.append(f"{int(row['failures'])} past failure(s)")
    if str(row["higher"]).strip() == "no":
        flags.append("no plan for higher education")
    if row["absences"] >= 10:
        flags.append(f"{int(row['absences'])} absences")
    if row["studytime"] == 1:
        flags.append("studies < 2 h/week")
    if row["Dalc"] >= 3 or row["Walc"] >= 4:
        flags.append("high alcohol use")
    if str(row["schoolsup"]).strip() == "yes":
        flags.append("already receives school support")
    return "; ".join(flags) if flags else "no major flags"


def student_groups(df: pd.DataFrame) -> np.ndarray:
    """Group id so both course records of one student stay in the same fold."""
    return df.groupby(STUDENT_KEYS, sort=False).ngroup().values
