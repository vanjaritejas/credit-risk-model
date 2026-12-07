"""Load, clean and split the UCI credit card default data."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=config.DATA_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known data-quality issues in this dataset.

    * The month-1 payment status is called PAY_0 in the file but the bill and
      payment columns start at 1. Rename it to PAY_1 so all three line up.
    * EDUCATION uses codes 0, 5, 6 that the data dictionary does not define.
      We merge them into 4 = "other".
    * MARRIAGE uses code 0 that is not defined. We merge it into 3 = "other".
    """
    df = df.copy()
    df = df.rename(columns={"PAY_0": "PAY_1"})
    if "ID" in df.columns:
        df = df.drop(columns="ID")
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]), 4)
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]), 3)
    return df


def split(df: pd.DataFrame, seed: int = config.SEED):
    """Stratified 60 / 20 / 20 split into train, validation and test.

    * train      -> fit the models
    * validation -> early stopping, calibration check, and choosing the threshold
    * test       -> touched once, at the end, for the final numbers
    Stratifying keeps the 22% default rate the same in every part.
    """
    y = df[config.TARGET]
    train_val, test = train_test_split(df, test_size=0.20, stratify=y, random_state=seed)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=train_val[config.TARGET], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
