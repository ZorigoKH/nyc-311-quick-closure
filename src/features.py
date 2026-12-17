"""Cleaning, target and feature code shared by every notebook.

One row = one NYC 311 service request filed in 2025.
Target: closed_24h = 1 if the city recorded the request as closed within 24 hours
        of filing (including exactly 24 hours), 0 if it closed later or has no
        recorded closure.

NYPD requests are left out: the police close 99.0% of them within a day, so for
them the answer is known from the agency alone. The project studies the other
agencies, the ones that send someone to inspect or fix something.

Every model input is known at the moment a request is filed: what the complaint
is about, where it is, how it was filed, when it was filed, and how busy the
agency was in the week before. Fields that are filled in later (closed date,
status, resolution update date, due date) are never inputs.
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
RAW_FILES = sorted(glob.glob(str(ROOT / "data" / "raw" / "311_2025_*.csv.gz")))
RAW_URL = ("https://raw.githubusercontent.com/ZorigoKH/nyc-311-quick-closure/main/"
           "data/raw/311_2025_{month:02d}.csv.gz")

TARGET = "closed_24h"

# Fields filled in after filing. They describe the outcome, so they are never inputs.
LEAKY_COLUMNS = {
    "closed_date": "The outcome itself: used only to build the target.",
    "status": "Today's status (Closed, In Progress, ...), set after filing.",
    "resolution_action_updated_date": "The date the agency last acted, usually the closing date.",
    "due_date": "Missing for over 99% of requests, and set by the agency after filing.",
}

# Model inputs, all known when the request is filed.
CATEGORICAL_FEATURES = [
    "agency", "complaint_type", "descriptor", "location_type", "borough",
    "community_board", "open_data_channel_type", "hour", "weekday",
]
FLAG_FEATURES = ["holiday", "next_day_holiday"]
NUMERIC_FEATURES = ["log_agency_load_7d", "log_same_issue_7d"]
MODEL_FEATURES = CATEGORICAL_FEATURES + FLAG_FEATURES + NUMERIC_FEATURES

# text columns whose unused categories are dropped after filtering
F_CATEGORIES = ["agency", "complaint_type", "descriptor", "location_type", "borough",
                "community_board", "open_data_channel_type"]

# Periods for the time-based split. Training starts on January 8 so that every
# request has a full week of earlier requests for the workload counts.
TRAIN_START = pd.Timestamp("2025-01-08")
VALID_START = pd.Timestamp("2025-09-01")
TEST_START = pd.Timestamp("2025-11-01")


DATE_COLUMNS = ["created_date", "closed_date", "due_date", "resolution_action_updated_date"]
TEXT_COLUMNS = ["agency", "complaint_type", "descriptor", "location_type", "incident_zip",
                "borough", "community_board", "open_data_channel_type", "status"]


def read_month(path):
    """One monthly file, with compact column types (dates, numbers, categories)."""
    month = pd.read_csv(path, dtype=str)
    for col in DATE_COLUMNS:
        month[col] = pd.to_datetime(month[col], errors="coerce")
    for col in ["latitude", "longitude"]:
        month[col] = pd.to_numeric(month[col], errors="coerce")
    month["unique_key"] = pd.to_numeric(month["unique_key"])
    for col in TEXT_COLUMNS:
        month[col] = month[col].astype("category")
    return month


def load_raw():
    """Read the 12 monthly files; fall back to the copies on GitHub (for Colab).

    Text columns are stored as categories to keep memory low (3.7 million rows).
    """
    files = RAW_FILES or [RAW_URL.format(month=m) for m in range(1, 13)]
    months = [read_month(f) for f in files]
    combined = {}
    for col in months[0].columns:
        if col in TEXT_COLUMNS:
            combined[col] = union_categoricals([m[col] for m in months])
        else:
            combined[col] = pd.concat([m[col] for m in months], ignore_index=True)
    return pd.DataFrame(combined)


def hours_to_close(df):
    """Hours from filing to the recorded closure (NaN if never closed)."""
    return (df["closed_date"] - df["created_date"]).dt.total_seconds() / 3600


def add_target(df):
    """Add hours_to_close and the target; drop closures recorded before filing."""
    df = df.copy()
    df["hours_to_close"] = hours_to_close(df)
    df = df[~(df["hours_to_close"] < 0)].copy()   # a few data errors
    df[TARGET] = df["hours_to_close"].between(0, 24).astype(int)
    return df


def prior_count(df, keys, window="7D"):
    """For each request, the number of requests with the same `keys` filed in the
    `window` before it. Only earlier requests are counted, so this is known at
    filing time. `df` must be sorted by created_date."""
    out = np.zeros(len(df))
    for _, idx in df.groupby(keys, observed=True).indices.items():
        times = pd.Series(1.0, index=df["created_date"].iloc[idx].to_numpy())
        out[idx] = times.rolling(window, closed="left").count().fillna(0).to_numpy()
    return out


def add_features(df):
    """Add the time, holiday and workload features."""
    df = df.sort_values(["created_date", "unique_key"]).reset_index(drop=True)

    df["hour"] = df["created_date"].dt.hour.astype(str).astype("category")
    df["weekday"] = df["created_date"].dt.day_name().astype("category")
    day = df["created_date"].dt.normalize()
    holidays = USFederalHolidayCalendar().holidays("2025-01-01", "2026-01-02")
    df["holiday"] = day.isin(holidays).astype(int)
    df["next_day_holiday"] = (day + pd.Timedelta(days=1)).isin(holidays).astype(int)

    # how busy the agency was, and how many similar complaints came from the
    # same community board, in the 7 days before this request
    df["agency_load_7d"] = prior_count(df, "agency")
    df["same_issue_7d"] = prior_count(df, ["complaint_type", "community_board"])
    df["log_agency_load_7d"] = np.log1p(df["agency_load_7d"])
    df["log_same_issue_7d"] = np.log1p(df["same_issue_7d"])

    for col in ["descriptor", "location_type"]:
        if "Unknown" not in df[col].cat.categories:
            df[col] = df[col].cat.add_categories("Unknown")
        df[col] = df[col].fillna("Unknown")
    for col in F_CATEGORIES:
        df[col] = df[col].cat.remove_unused_categories()
    return df


def build_table(raw=None, drop_nypd=True):
    """Return the cleaned table: one row per request, features plus target."""
    if raw is None:
        raw = load_raw()
    df = add_target(raw)
    if drop_nypd:
        df = df[df["agency"] != "NYPD"]
    return add_features(df)



def period(df):
    """Label each request as 'warm-up' (Jan 1-7), 'train', 'valid' or 'test'."""
    t = df["created_date"]
    return pd.Series(np.select(
        [t < TRAIN_START, t < VALID_START, t < TEST_START],
        ["warm-up", "train", "valid"], default="test"), index=df.index)
