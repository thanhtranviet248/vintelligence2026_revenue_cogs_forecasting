"""Forecasting models for the 548-day daily horizon.

Every model has the same contract:

    fit on (y_train, features known in advance) -> forecast for test_index

No model may look at anything after the forecast origin. Features come from
`common.build_features`, built per fold with a promotion calendar projected
only from campaigns that started on or before the origin (`fold_features`).

Model families
--------------
Baselines        naive_1y, naive_2y, ma_index
Classical TS     ets_monthly, prophet, sarimax
Decomposition    LevelModel (log-linear: year effects + seasonal design)  -> "ridge"
ML direct        lgb_direct
Hybrid           shape model (LightGBM / XGBoost / CatBoost / MLP) on y / level,
                 multiplied by a forecast of the annual level
Hierarchy        lgb_cat: hybrid per product category, summed (bottom-up)
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from common import (HORIZON, SEED, TREE_FEATURES, build_features, design_matrix,
                    project_promotions)

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

LEVEL_METHODS = ["last", "mean2", "ses", "damped"]
HYBRID_FAMILIES = ["ridge", "lgb", "lgb_w", "xgb", "cat", "mlp", "lgb_cat"]

LGB_GRID = {
    "small": dict(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=30),
    "medium": dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20),
    "large": dict(n_estimators=800, learning_rate=0.02, num_leaves=31, min_child_samples=15),
    "deep_slow": dict(n_estimators=1500, learning_rate=0.01, num_leaves=15, min_child_samples=20),
}
LGB_COMMON = dict(objective="regression", subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, random_state=SEED, n_jobs=8, verbose=-1)


# --- fold plumbing --------------------------------------------------------------
def test_index_for(origin: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")


def fold_promotions(promos: pd.DataFrame, origin: pd.Timestamp, test_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Promotion calendar as it could be known at `origin`.

    Campaigns that started on or before the origin are taken as they happened;
    later ones are projected from the recurrence rule learnt from the known ones.
    """
    known = promos[promos["start_date"] <= origin]
    years = sorted(set(test_index.year) | {origin.year})
    allp = project_promotions(known, years=years)
    seen = set(zip(known["key"], known["start_date"].dt.year))
    dup = [bool(r.projected) and ((r.key, r.start_date.year) in seen or r.start_date <= origin)
           for r in allp.itertuples()]
    return allp[~np.array(dup)].reset_index(drop=True)


def fold_features(start: pd.Timestamp, promos: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    test_index = test_index_for(origin)
    idx = pd.date_range(start, test_index[-1], freq="D")
    return build_features(idx, fold_promotions(promos, origin, test_index))


def lin_design(F: pd.DataFrame) -> pd.DataFrame:
    """Design for linear / neural models.

    The odd-year x month interactions are left out on purpose: together they
    add up to an odd-year dummy, which cannot be told apart from the year
    effects. Odd-year behaviour enters through the Urban Blowout / Rural Special
    flags, which only run in odd years.
    """
    X = design_matrix(F)
    X = X[[c for c in X.columns if not c.startswith("odd_m_")]].copy()
    X["month_pos"] = F["month_pos"]
    return X


# --- stage 1: level + seasonal decomposition ---------------------------------------
class LevelModel:
    """log y = year effect + seasonal design * beta + error.

    Ridge penalty on the seasonal coefficients only; year effects are free.
    The year effects are the 'level' that later has to be extrapolated.
    """

    def __init__(self, y: pd.Series, F: pd.DataFrame, alpha: float = 3.0):
        self.X = lin_design(F)
        self.cols = list(self.X.columns)
        self.F = F
        idx = y.index
        Xt = self.X.loc[idx].values.astype(float)
        yrs = F.loc[idx, "year"].values
        self.years = np.unique(yrs)
        D = (yrs[:, None] == self.years[None, :]).astype(float)
        A = np.hstack([D, Xt])
        pen = np.r_[np.zeros(D.shape[1]), np.full(Xt.shape[1], alpha)]
        ly = np.log(y.values.astype(float))
        b = np.linalg.solve(A.T @ A + np.diag(pen), A.T @ ly)
        self.a = pd.Series(b[: len(self.years)], index=self.years)
        self.n = pd.Series(D.sum(0), index=self.years)
        self.b = pd.Series(b[len(self.years):], index=self.cols)
        self.train_index = idx
        self.resid = pd.Series(ly - A @ b, index=idx)
        self.smear = float(np.mean(np.exp(self.resid)))  # Duan smearing: E[y] from a log model

    def level_train(self) -> pd.Series:
        return pd.Series(self.a.reindex(self.F.loc[self.train_index, "year"]).values, index=self.train_index)

    def seasonal(self, idx) -> pd.Series:
        return pd.Series(self.X.loc[idx].values.astype(float) @ self.b.values, index=idx)

    def level_forecast(self, idx, method: str = "last") -> pd.Series:
        """Log level for each future date. All methods use only the year effects."""
        a, n = self.a, self.n
        L = a.index[-1]
        yrs = self.F.loc[idx, "year"].values
        if method == "last":
            val = {y: a[L] for y in np.unique(yrs)}
        elif method == "mean2":
            w = np.minimum(n.iloc[-2:], 365)
            v = float((a.iloc[-2:] * w).sum() / w.sum())
            val = {y: v for y in np.unique(yrs)}
        elif method == "ses":
            s = a.iloc[0]
            for v in a.iloc[1:]:
                s = 0.6 * v + 0.4 * s
            val = {y: s for y in np.unique(yrs)}
        elif method == "damped":
            slope = a.iloc[-1] - a.iloc[-2]
            val = {y: a[L] + slope * sum(0.5**i for i in range(1, max(int(y - L), 0) + 1)) for y in np.unique(yrs)}
        else:
            raise ValueError(method)
        return pd.Series([val[y] for y in yrs], index=idx)

    def components(self, idx) -> pd.DataFrame:
        """Additive (log-scale) contribution of each group of seasonal terms."""
        groups = {
            "Annual seasonality (Fourier + month)": lambda c: c.startswith("fy_") or c.startswith("m_"),
            "Position in month": lambda c: c.startswith("edge_") or c == "month_pos",
            "Day of week": lambda c: c.startswith("dow_"),
            "Promotions": lambda c: c.startswith("promo_"),
            "Tet & holidays": lambda c: c.startswith("tet_") or c in ("is_holiday", "is_double_day"),
        }
        out = pd.DataFrame(index=idx)
        for g, f in groups.items():
            cs = [c for c in self.cols if f(c)]
            out[g] = self.X.loc[idx, cs].values.astype(float) @ self.b[cs].values
        return out


# --- stage 2: shape models on y / level ------------------------------------------------
def _ratio_target(y: pd.Series, lm: LevelModel) -> pd.Series:
    return y / np.exp(lm.level_train())


def shape_ridge(y, lm, F, test_index):
    tr = np.exp(lm.seasonal(y.index)) * lm.smear
    te = np.exp(lm.seasonal(test_index)) * lm.smear
    return te, tr, None


def shape_lgb(y, lm, F, test_index, params=None, half_life_years=None):
    import lightgbm as lgb
    r = _ratio_target(y, lm)
    w = None
    if half_life_years:
        age = (y.index[-1] - y.index).days / 365.25
        w = np.asarray(0.5 ** (age / half_life_years), dtype=float)
    m = lgb.LGBMRegressor(**{**LGB_COMMON, **(params or LGB_GRID["medium"])})
    m.fit(F.loc[y.index, TREE_FEATURES], r, sample_weight=w)
    te = pd.Series(m.predict(F.loc[test_index, TREE_FEATURES]), index=test_index)
    tr = pd.Series(m.predict(F.loc[y.index, TREE_FEATURES]), index=y.index)
    return te, tr, m


def shape_xgb(y, lm, F, test_index):
    import xgboost as xgb
    r = _ratio_target(y, lm)
    m = xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, reg_lambda=1.0, random_state=SEED, n_jobs=8)
    m.fit(F.loc[y.index, TREE_FEATURES], r)
    te = pd.Series(m.predict(F.loc[test_index, TREE_FEATURES]), index=test_index)
    tr = pd.Series(m.predict(F.loc[y.index, TREE_FEATURES]), index=y.index)
    return te, tr, m


def shape_cat(y, lm, F, test_index):
    from catboost import CatBoostRegressor
    r = _ratio_target(y, lm)
    m = CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, loss_function="RMSE",
                          random_seed=SEED, verbose=0, thread_count=8,
                          allow_writing_files=False)  # no catboost_info/ folder
    m.fit(F.loc[y.index, TREE_FEATURES], r)
    te = pd.Series(m.predict(F.loc[test_index, TREE_FEATURES]), index=test_index)
    tr = pd.Series(m.predict(F.loc[y.index, TREE_FEATURES]), index=y.index)
    return te, tr, m


def shape_mlp(y, lm, F, test_index, seeds=5, epochs=500):
    """Deep-learning shape model: a small MLP on the linear design, target log(y / level)."""
    import torch
    torch.set_num_threads(4)
    X = lm.X.copy()
    X["odd_year"] = F["odd_year"].astype(float)
    Xtr, Xte = X.loc[y.index].values.astype("float32"), X.loc[test_index].values.astype("float32")
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    t = np.log(_ratio_target(y, lm).values).astype("float32")
    tm = t.mean()
    xt, yt, xe = torch.tensor(Xtr), torch.tensor(t - tm).unsqueeze(1), torch.tensor(Xte)
    ptr, pte = [], []
    for s in range(seeds):
        torch.manual_seed(SEED + s)
        net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 64), torch.nn.ReLU(),
                                  torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(xt), yt)
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            ptr.append(net(xt).squeeze(1).numpy() + tm)
            pte.append(net(xe).squeeze(1).numpy() + tm)
    ptr, pte = np.mean(ptr, 0), np.mean(pte, 0)
    smear = float(np.mean(np.exp(t - ptr)))
    return (pd.Series(np.exp(pte) * smear, index=test_index),
            pd.Series(np.exp(ptr) * smear, index=y.index), None)


# --- baselines & classical time-series models --------------------------------------------
def naive_years(y: pd.Series, test_index, step: int):
    """Same calendar date `step`, 2*step, ... years back (first one inside the training data)."""
    origin = y.index[-1]

    def one(d, limit):
        k = step
        while d - pd.DateOffset(years=k) > limit:
            k += step
        return y.get(d - pd.DateOffset(years=k), np.nan)

    te = pd.Series([one(d, origin) for d in test_index], index=test_index)
    tr = pd.Series([y.get(d - pd.DateOffset(years=step), np.nan) for d in y.index], index=y.index)
    return te, tr


def ma_index(y: pd.Series, test_index):
    """Classical ratio-to-moving-average: level = mean of the last 365 days,
    seasonal index = average of y / centred 365-day mean by (month, day)."""
    cma = y.rolling(365, center=True, min_periods=365).mean()
    key = lambda ix: ix.month * 100 + ix.day
    tab = (y / cma).groupby(key(y.index)).mean()
    tab = tab / tab.mean()
    level = y.iloc[-365:].mean()

    def idx_of(ix):
        k = pd.Series(key(ix), index=ix).replace(229, 228) if 229 not in tab.index else pd.Series(key(ix), index=ix)
        return pd.Series(tab.reindex(k.values).values, index=ix)

    return idx_of(test_index) * level, idx_of(y.index) * cma


def ets_monthly(y: pd.Series, F: pd.DataFrame, test_index):
    """Holt-Winters (damped trend, multiplicative seasonality) on monthly totals,
    spread over days with an intra-month profile (month-edge x weekday indices)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    full = y.copy()
    start = full.index[0] if full.index[0].day == 1 else full.index[0] + pd.offsets.MonthBegin(1)
    end = full.index[-1] if full.index[-1].is_month_end else full.index[-1] - pd.offsets.MonthEnd(1)
    m = full[start:end].resample("MS").sum()
    fit = ExponentialSmoothing(m, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12,
                               initialization_method="estimated").fit()
    last_m = test_index[-1].to_period("M").to_timestamp()
    h = (last_m.year - m.index[-1].year) * 12 + (last_m.month - m.index[-1].month)
    fc = fit.forecast(h)
    # intra-month profile
    mm = full / full.groupby(full.index.to_period("M")).transform("mean")
    Ft = F.loc[full.index]
    e_idx = mm.groupby(Ft["month_edge"].values).mean()
    d_idx = mm.groupby(Ft["dow"].values).mean()

    def spread(ix, month_totals):
        days = pd.date_range(ix[0].to_period("M").to_timestamp(), ix[-1] + pd.offsets.MonthEnd(0), freq="D")
        to_end = days.days_in_month - days.day
        edge = np.where(to_end <= 6, -to_end, np.minimum(days.day, 8))  # same rule as common.build_features
        w = pd.Series(e_idx.reindex(edge).values * d_idx.reindex(days.dayofweek).values, index=days)
        w = w / w.groupby(days.to_period("M")).transform("sum")
        tot = pd.Series(month_totals.reindex(days.to_period("M").to_timestamp()).values, index=days)
        return (w * tot).reindex(ix)

    te = spread(test_index, fc)
    tr = spread(full[start:end].index, fit.fittedvalues).reindex(full.index)
    return te, tr


def prophet_model(y: pd.Series, F: pd.DataFrame, test_index):
    from prophet import Prophet
    X = lin_design(F)
    regs = [c for c in X.columns if c.startswith(("promo_", "edge_"))]
    regs = [c for c in regs if X.loc[y.index, c].std() > 0]
    df = X.loc[y.index, regs].assign(ds=y.index, y=y.values)
    m = Prophet(growth="linear", seasonality_mode="multiplicative", yearly_seasonality=10,
                weekly_seasonality=True, daily_seasonality=False, changepoint_range=0.9)
    for r in regs:
        m.add_regressor(r, mode="multiplicative", standardize=False)
    m.fit(df)
    fut = X.loc[y.index.union(test_index), regs]
    fut = fut.assign(ds=fut.index)
    p = pd.Series(m.predict(fut)["yhat"].values, index=fut.index)
    return p.loc[test_index], p.loc[y.index]


def sarimax_model(y: pd.Series, F: pd.DataFrame, test_index):
    """Dynamic regression: log y on the seasonal design with ARIMA(1,1,1) errors."""
    import statsmodels.api as sm
    X = lin_design(F)
    cols = [c for c in X.columns if X.loc[y.index, c].std() > 0]
    ly = np.log(y)
    res = sm.tsa.SARIMAX(ly, exog=X.loc[y.index, cols], order=(1, 1, 1)).fit(disp=False, maxiter=40)
    fc = res.get_forecast(len(test_index), exog=X.loc[test_index, cols])
    mean, var = fc.predicted_mean.values, fc.var_pred_mean.values
    # log-normal mean correction, with the forecast variance capped at the in-sample level:
    # the random-walk variance grows without bound over 548 days and would inflate the mean
    s2 = float(np.var(res.resid.iloc[30:]))
    te = pd.Series(np.exp(mean + 0.5 * np.minimum(var, 4 * s2)), index=test_index)
    tr = pd.Series(np.exp(res.fittedvalues.values + 0.5 * s2), index=y.index)
    tr.iloc[:30] = np.nan
    return te, tr


def lgb_direct(y: pd.Series, F: pd.DataFrame, test_index, params=None):
    """LightGBM straight on log y with the year as a feature: no explicit level handling."""
    import lightgbm as lgb
    feats = TREE_FEATURES + ["year"]
    m = lgb.LGBMRegressor(**{**LGB_COMMON, **(params or LGB_GRID["medium"])})
    ly = np.log(y)
    m.fit(F.loc[y.index, feats], ly)
    ptr = m.predict(F.loc[y.index, feats])
    smear = float(np.mean(np.exp(ly.values - ptr)))
    return (pd.Series(np.exp(m.predict(F.loc[test_index, feats])) * smear, index=test_index),
            pd.Series(np.exp(ptr) * smear, index=y.index))


# --- run everything for one (target, fold) -----------------------------------------------
def run_all(y: pd.Series, F: pd.DataFrame, test_index, cat: pd.DataFrame | None = None,
            light: bool = False, lgb_params=None, only: set | None = None):
    """Returns ({model: test forecast}, {model: in-sample fit}).

    Hybrid models are returned once per level method as 'family|method'.
    `light` skips the slow / secondary models (used for the COGS/Revenue ratio series).
    `only` restricts the run to the named families.
    """
    want = lambda name: only is None or name in only
    te, tr = {}, {}
    lm = LevelModel(y, F)
    lvl_tr = np.exp(lm.level_train())
    shapes = {}
    if want("ridge"):
        shapes["ridge"] = shape_ridge(y, lm, F, test_index)
    if want("lgb"):
        shapes["lgb"] = shape_lgb(y, lm, F, test_index, params=lgb_params)
    if not light:
        if want("lgb_w"):
            shapes["lgb_w"] = shape_lgb(y, lm, F, test_index, params=lgb_params, half_life_years=3)
        if want("xgb"):
            shapes["xgb"] = shape_xgb(y, lm, F, test_index)
        if want("cat"):
            shapes["cat"] = shape_cat(y, lm, F, test_index)
        if want("mlp"):
            shapes["mlp"] = shape_mlp(y, lm, F, test_index)
    levels = {m: np.exp(lm.level_forecast(test_index, m)) for m in LEVEL_METHODS}
    for fam, (s_te, s_tr, _) in shapes.items():
        for m in LEVEL_METHODS:
            te[f"{fam}|{m}"] = s_te * levels[m]
        tr[fam] = s_tr * lvl_tr

    if cat is not None and not light and want("lgb_cat"):
        parts_te = {m: 0 for m in LEVEL_METHODS}
        part_tr = 0
        for c in cat.columns:
            yc = cat.loc[y.index, c]
            yc = yc.clip(lower=max(yc[yc > 0].quantile(0.01), 1.0))  # a few zero-sales days on small categories
            lmc = LevelModel(yc, F)
            s_te, s_tr, _ = shape_lgb(yc, lmc, F, test_index, params=lgb_params)
            for m in LEVEL_METHODS:
                parts_te[m] = parts_te[m] + s_te * np.exp(lmc.level_forecast(test_index, m))
            part_tr = part_tr + s_tr * np.exp(lmc.level_train())
        for m in LEVEL_METHODS:
            te[f"lgb_cat|{m}"] = parts_te[m]
        tr["lgb_cat"] = part_tr

    if not light:
        if want("naive_1y"):
            te["naive_1y"], tr["naive_1y"] = naive_years(y, test_index, 1)
        if want("naive_2y"):
            te["naive_2y"], tr["naive_2y"] = naive_years(y, test_index, 2)
        if want("ma_index"):
            te["ma_index"], tr["ma_index"] = ma_index(y, test_index)
        if want("ets_monthly"):
            te["ets_monthly"], tr["ets_monthly"] = ets_monthly(y, F, test_index)
        if want("prophet"):
            te["prophet"], tr["prophet"] = prophet_model(y, F, test_index)
        if want("sarimax"):
            te["sarimax"], tr["sarimax"] = sarimax_model(y, F, test_index)
        if want("lgb_direct"):
            te["lgb_direct"], tr["lgb_direct"] = lgb_direct(y, F, test_index, params=lgb_params)
    return te, tr, lm


MODEL_LABELS = {
    "naive_1y": "Naive: same day last year",
    "naive_2y": "Naive: same day 2 years ago (same parity)",
    "ma_index": "365-day moving average × seasonal index",
    "ets_monthly": "ETS (Holt-Winters) monthly × within-month profile",
    "prophet": "Prophet (multiplicative seasonality + promo regressors)",
    "sarimax": "SARIMAX: dynamic regression + ARIMA(1,1,1) errors",
    "lgb_direct": "LightGBM direct (no level split)",
    "ridge": "Log-linear regression (Fourier + calendar + promos)",
    "lgb": "Hybrid: base level × LightGBM",
    "lgb_w": "Hybrid: base level × LightGBM (recent data weighted)",
    "xgb": "Hybrid: base level × XGBoost",
    "cat": "Hybrid: base level × CatBoost",
    "mlp": "Hybrid: base level × MLP (deep learning)",
    "lgb_cat": "Hybrid by category, summed (bottom-up)",
    "ens_top3": "Ensemble: mean of the top 3 models by CV",
    "ens_top3_w": "Ensemble: top 3 models, 1/error weights",
    "ens_hybrid": "Ensemble: mean of all hybrid models",
    "via_ratio": "COGS = forecast Revenue × forecast COGS/Revenue ratio",
}
LEVEL_LABELS = {
    "last": "Last year's level", "mean2": "Mean of the last 2 years",
    "ses": "Exponential smoothing (α = 0.6)", "damped": "Damped trend (φ = 0.5)",
}
