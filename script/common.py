"""Shared utilities for the demand-forecasting pipeline.

Everything that more than one step needs lives here: paths, data loaders,
the known-in-advance feature builder (calendar, Tet, promotion calendar),
metrics, and the chart palette used by the HTML report.
"""
from __future__ import annotations

import calendar
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"
SUBMISSION = ROOT / "submission"
for _p in (OUT, REPORTS):
    _p.mkdir(exist_ok=True)

TRAIN_END = pd.Timestamp("2022-12-31")
TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2024-07-01")
HORIZON = (TEST_END - TEST_START).days + 1  # 548 days
SEED = 42

# --- chart palette (validated categorical order; light surface) -------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# First day of the lunar new year (Tet)
TET = {
    2012: "2012-01-23", 2013: "2013-02-10", 2014: "2014-01-31", 2015: "2015-02-19",
    2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16", 2019: "2019-02-05",
    2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22",
    2024: "2024-02-10", 2025: "2025-01-29",
}
TET_DATES = pd.to_datetime(sorted(TET.values()))

# Recurring promotion programmes (stem of promo_name -> short key)
PROMO_KEYS = {
    "Spring Sale": "spring", "Mid-Year Sale": "midyear", "Fall Launch": "fall",
    "Year-End Sale": "yearend", "Urban Blowout": "urban", "Rural Special": "rural",
}


# --- loaders ------------------------------------------------------------------
def load_sales() -> pd.DataFrame:
    s = pd.read_csv(DATA / "sales.csv", parse_dates=["Date"]).set_index("Date").asfreq("D")
    return s


def load_promotions() -> pd.DataFrame:
    p = pd.read_csv(DATA / "promotions.csv", parse_dates=["start_date", "end_date"])
    p["stem"] = p["promo_name"].str.replace(r"\s\d{4}$", "", regex=True)
    p["key"] = p["stem"].map(PROMO_KEYS)
    return p


def project_promotions(promos: pd.DataFrame, years=(2023, 2024)) -> pd.DataFrame:
    """Extend the promotion calendar with the recurrence rule seen in history.

    Each programme starts/ends on (almost) the same month-day every year;
    Urban Blowout and Rural Special only run in odd years. We use the modal
    month-day of start and end, and the modal discount value.
    """
    rows = []
    for key, g in promos.groupby("key"):
        years_seen = set(g["start_date"].dt.year)
        odd_only = all(y % 2 == 1 for y in years_seen)
        s_md = g["start_date"].dt.strftime("%m-%d").mode()[0]
        e_md = g["end_date"].dt.strftime("%m-%d").mode()[0]
        wraps = (g["end_date"].dt.year > g["start_date"].dt.year).any()
        for y in years:
            if odd_only and y % 2 == 0:
                continue
            rows.append({
                "promo_id": f"PROJ-{key}-{y}", "promo_name": f"{g['stem'].iloc[0]} {y}",
                "promo_type": g["promo_type"].mode()[0], "discount_value": g["discount_value"].mode()[0],
                "start_date": pd.Timestamp(f"{y}-{s_md}"),
                "end_date": pd.Timestamp(f"{y + 1 if wraps else y}-{e_md}"),
                "stem": g["stem"].iloc[0], "key": key, "projected": True,
            })
    proj = pd.DataFrame(rows)
    out = pd.concat([promos.assign(projected=False), proj], ignore_index=True)
    return out.sort_values("start_date").reset_index(drop=True)


# --- features that are known for any future date ---------------------------------
def build_features(index: pd.DatetimeIndex, promos_all: pd.DataFrame, fourier_k: int = 6) -> pd.DataFrame:
    """Calendar / holiday / promotion features. No information from the target."""
    f = pd.DataFrame(index=index)
    d = index
    f["year"] = d.year
    f["odd_year"] = (d.year % 2).astype(int)
    f["month"] = d.month
    f["day"] = d.day
    f["dow"] = d.dayofweek
    f["doy"] = d.dayofyear
    f["weekofyear"] = d.isocalendar().week.astype(int).values
    f["is_weekend"] = (d.dayofweek >= 5).astype(int)
    dim = np.array([calendar.monthrange(y, m)[1] for y, m in zip(d.year, d.month)])
    f["days_in_month"] = dim
    f["days_to_month_end"] = dim - d.day
    # signed distance to the nearest month boundary: -3..-0 = last days, +1.. = first days
    f["month_edge"] = np.where(f["days_to_month_end"] <= 6, -f["days_to_month_end"], np.minimum(d.day, 8))
    f["month_pos"] = (d.day - 1) / (dim - 1)

    # Tet: signed days to the nearest Tet day, clipped
    tet = TET_DATES.values.astype("datetime64[D]")
    dd = d.values.astype("datetime64[D]")
    diff = (dd[:, None] - tet[None, :]).astype(int)
    nearest = diff[np.arange(len(dd)), np.abs(diff).argmin(axis=1)]
    f["tet_delta"] = np.clip(nearest, -30, 30)
    f["tet_week"] = ((nearest >= -7) & (nearest <= 7)).astype(int)

    # Fixed public holidays / retail dates
    md = d.strftime("%m-%d")
    f["is_holiday"] = pd.Index(md).isin(["01-01", "04-30", "05-01", "09-02"]).astype(int)
    f["is_double_day"] = (d.month == d.day).astype(int)  # 9.9, 10.10, 11.11, 12.12 ...

    # Promotions
    for key in PROMO_KEYS.values():
        f[f"promo_{key}"] = 0
        f[f"promo_{key}_day"] = -1  # days since start of the running campaign
        f[f"promo_{key}_left"] = -1  # days until its end
    f["promo_discount_pct"] = 0.0
    for r in promos_all.itertuples():
        m = (d >= r.start_date) & (d <= r.end_date)
        if not m.any():
            continue
        f.loc[m, f"promo_{r.key}"] = 1
        f.loc[m, f"promo_{r.key}_day"] = (d[m] - r.start_date).days
        f.loc[m, f"promo_{r.key}_left"] = (r.end_date - d[m]).days
        if r.promo_type == "percentage":
            f.loc[m, "promo_discount_pct"] = np.maximum(f.loc[m, "promo_discount_pct"], r.discount_value)
    f["promo_n_active"] = f[[f"promo_{k}" for k in PROMO_KEYS.values()]].sum(axis=1)

    # Yearly Fourier terms (smooth seasonality for linear / neural models)
    t = 2 * np.pi * (d.dayofyear.values - 1) / 365.25
    for k in range(1, fourier_k + 1):
        f[f"fy_sin{k}"] = np.sin(k * t)
        f[f"fy_cos{k}"] = np.cos(k * t)
    return f


TREE_FEATURES = [
    "odd_year", "month", "day", "dow", "doy", "weekofyear", "days_in_month", "days_to_month_end",
    "month_edge", "month_pos", "tet_delta", "tet_week", "is_holiday", "is_double_day",
    "promo_discount_pct", "promo_n_active",
] + [f"promo_{k}{s}" for k in PROMO_KEYS.values() for s in ("", "_day", "_left")]

FEATURE_LABELS = {
    "odd_year": "Năm lẻ / chẵn", "month": "Tháng", "day": "Ngày trong tháng", "dow": "Thứ trong tuần",
    "doy": "Ngày trong năm", "weekofyear": "Tuần trong năm", "days_in_month": "Số ngày của tháng",
    "days_to_month_end": "Số ngày đến cuối tháng", "month_edge": "Vị trí quanh ranh giới tháng",
    "month_pos": "Vị trí tương đối trong tháng", "tet_delta": "Khoảng cách tới Tết",
    "tet_week": "Tuần Tết", "is_holiday": "Ngày lễ cố định", "is_double_day": "Ngày đôi (9.9, 11.11…)",
    "promo_discount_pct": "Mức giảm giá đang chạy (%)", "promo_n_active": "Số chương trình KM đang chạy",
}
for _stem, _k in PROMO_KEYS.items():
    FEATURE_LABELS[f"promo_{_k}"] = f"KM {_stem}: đang chạy"
    FEATURE_LABELS[f"promo_{_k}_day"] = f"KM {_stem}: ngày thứ mấy"
    FEATURE_LABELS[f"promo_{_k}_left"] = f"KM {_stem}: còn mấy ngày"


def design_matrix(f: pd.DataFrame) -> pd.DataFrame:
    """One-hot / interaction design for linear and neural models (no year terms)."""
    X = pd.DataFrame(index=f.index)
    for c in [c for c in f.columns if c.startswith("fy_")]:
        X[c] = f[c]
    X = X.join(pd.get_dummies(f["dow"], prefix="dow", dtype=float).iloc[:, 1:])
    X = X.join(pd.get_dummies(f["month"], prefix="m", dtype=float).iloc[:, 1:])
    X = X.join(pd.get_dummies(f["month_edge"], prefix="edge", dtype=float).drop(columns="edge_8"))
    odd = f["odd_year"].astype(float)
    X = X.join(pd.get_dummies(f["month"], prefix="odd_m", dtype=float).mul(odd, axis=0))
    for k in PROMO_KEYS.values():
        X[f"promo_{k}"] = f[f"promo_{k}"].astype(float)
        X[f"promo_{k}_first3"] = ((f[f"promo_{k}_day"] >= 0) & (f[f"promo_{k}_day"] < 3)).astype(float)
        X[f"promo_{k}_last3"] = ((f[f"promo_{k}_left"] >= 0) & (f[f"promo_{k}_left"] < 3)).astype(float)
    X["tet_week"] = f["tet_week"].astype(float)
    X["tet_pre"] = ((f["tet_delta"] < -7) & (f["tet_delta"] >= -21)).astype(float)
    X["is_holiday"] = f["is_holiday"].astype(float)
    X["is_double_day"] = f["is_double_day"].astype(float)
    return X


# --- metrics --------------------------------------------------------------------
def metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    return {
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "MAE": float(np.mean(np.abs(e))),
        "MAPE": float(np.mean(np.abs(e) / np.abs(y)) * 100),
        "WAPE": float(np.sum(np.abs(e)) / np.sum(np.abs(y)) * 100),
        "Bias%": float(e.sum() / y.sum() * 100),
        "R2": float(1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)),
    }


def monthly_wape(y: pd.Series, yhat: pd.Series) -> float:
    a, b = y.resample("MS").sum(), yhat.resample("MS").sum()
    return float((a - b).abs().sum() / a.sum() * 100)
