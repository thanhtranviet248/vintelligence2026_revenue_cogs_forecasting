"""Step 2: train every candidate model on each rolling-origin fold and score it.

Folds (every forecast is 548 days ahead, like the real task):
    F1  origin 2015-12-31      F2  origin 2017-06-30
    F3  origin 2018-12-31  (the 2019 structural break: reported, not used for selection)
    F4  origin 2019-12-31
    HOLDOUT origin 2021-07-01 -> 2021-07-02..2022-12-31 (never used for selection or tuning)

Selection score = mean over F1, F2, F4 of nRMSE = RMSE / mean(actual).

Outputs (outputs/):
    backtest_metrics.csv      one row per target x model x level method x fold x split
    preds/{target}_{fold}.csv actual + every model's forecast
    lgb_tuning.csv            small LightGBM grid, scored on the CV folds
    model_selection.json      chosen level method, ranking, ensembles, COGS strategy
"""
from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import OUT, load_promotions, load_sales, metrics, monthly_wape
from models import HYBRID_FAMILIES, LEVEL_METHODS, LGB_GRID, fold_features, run_all, test_index_for

FOLDS = {
    "F1": "2015-12-31", "F2": "2017-06-30", "F3": "2018-12-31", "F4": "2019-12-31", "HOLDOUT": "2021-07-01",
}
CV_FOLDS = ["F1", "F2", "F4"]
ENS_TOL = 0.02
TARGETS = ["Revenue", "COGS", "Ratio"]
PRED_DIR = OUT / "preds"


def load_series():
    sales = load_sales()
    sales["Ratio"] = sales["COGS"] / sales["Revenue"]
    cat = pd.read_csv(OUT / "category_daily.csv", parse_dates=["Date"], index_col="Date")
    return sales, cat


def score_rows(target, fold, split, y, preds: dict):
    rows = []
    for key, p in preds.items():
        fam, _, lvl = key.partition("|")
        ok = p.notna() & y.reindex(p.index).notna()
        yy, pp = y.reindex(p.index)[ok], p[ok]
        m = metrics(yy, pp)
        m["nRMSE"] = m["RMSE"] / yy.mean()
        m["mWAPE"] = monthly_wape(yy, pp) if split == "test" else np.nan
        rows.append({"target": target, "model": fam, "level": lvl, "fold": fold, "split": split, **m})
    return rows


def run_fold(target, fold, lgb_params=None, only=None):
    sales, cat = load_series()
    promos = load_promotions()
    origin = pd.Timestamp(FOLDS[fold])
    test_index = test_index_for(origin)
    F = fold_features(sales.index[0], promos, origin)
    y = sales.loc[:origin, target]
    c = None
    if target in ("Revenue", "COGS"):
        c = cat[[k for k in cat.columns if k.startswith(target + "__")]]
    t0 = time.time()
    te, tr, _ = run_all(y, F, test_index, cat=c, light=(target == "Ratio"), lgb_params=lgb_params, only=only)
    actual = sales.loc[test_index, target]
    rows = score_rows(target, fold, "test", actual, te) + score_rows(target, fold, "train", y, tr)
    P = pd.DataFrame(te)
    P.insert(0, "actual", actual)
    print(f"  {target:8s} {fold:8s} {time.time() - t0:6.1f}s", flush=True)
    return rows, (target, fold, P)


def no_level(cv: pd.Series) -> pd.Series:
    """Models without a level method (baselines, classical, ensembles)."""
    return cv[cv.index.get_level_values("level") == ""].droplevel("level")


def cv_score(M: pd.DataFrame) -> pd.Series:
    t = M[(M["split"] == "test") & M["fold"].isin(CV_FOLDS)]
    return t.groupby(["target", "model", "level"])["nRMSE"].mean()


def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    raw = PRED_DIR / "_raw.pkl"
    if "--reuse" in sys.argv and raw.exists():  # redo selection without retraining
        best_cfg, M, preds = joblib.load(raw)
    else:
        # 1) small LightGBM grid on the CV folds only (Revenue, level = last year)
        print("LightGBM grid ...")
        jobs = [(name, f) for name in LGB_GRID for f in CV_FOLDS]
        res = Parallel(n_jobs=6)(delayed(run_fold)("Revenue", f, LGB_GRID[name], {"lgb"}) for name, f in jobs)
        tune = []
        for (name, f), (rows, _) in zip(jobs, res):
            r = [x for x in rows if x["split"] == "test" and x["level"] == "last"][0]
            tune.append({"config": name, "fold": f, "nRMSE": r["nRMSE"], **LGB_GRID[name]})
        tune = pd.DataFrame(tune)
        tune.to_csv(OUT / "lgb_tuning.csv", index=False)
        best_cfg = tune.groupby("config")["nRMSE"].mean().idxmin()
        print(tune.groupby("config")["nRMSE"].mean().round(4).to_string(), "\n-> best:", best_cfg)

        # 2) every model on every fold
        print("Backtest ...")
        jobs = [(t, f) for t in TARGETS for f in FOLDS]
        res = Parallel(n_jobs=5)(delayed(run_fold)(t, f, LGB_GRID[best_cfg]) for t, f in jobs)
        rows, preds = [], {}
        for r, (t, f, P) in res:
            rows += r
            preds[(t, f)] = P
        M = pd.DataFrame(rows)
        joblib.dump((best_cfg, M, preds), raw)

    # 3) selection on CV folds
    sel = {"lgb_config": best_cfg, "lgb_params": LGB_GRID[best_cfg], "cv_folds": CV_FOLDS, "folds": FOLDS, "targets": {}}
    extra = []
    for t in TARGETS:
        cv = cv_score(M).loc[t]
        hyb = cv[cv.index.get_level_values("model").isin(HYBRID_FAMILIES)]
        lvl_tab = hyb.unstack("level")[LEVEL_METHODS]
        best_level = lvl_tab.mean().idxmin()
        cand = pd.concat([hyb.xs(best_level, level="level"), no_level(cv)]).sort_values()
        key = lambda m: f"{m}|{best_level}" if m in HYBRID_FAMILIES else m
        top3 = list(cand.index[:3])
        w = (1 / cand[top3]) / (1 / cand[top3]).sum()
        hybs = [m for m in cand.index if m in HYBRID_FAMILIES]
        for f in FOLDS:
            P = preds[(t, f)]
            P["ens_top3"] = P[[key(m) for m in top3]].mean(axis=1)
            P["ens_top3_w"] = sum(P[key(m)] * w[m] for m in top3)
            P["ens_hybrid"] = P[[key(m) for m in hybs]].mean(axis=1)
            extra += score_rows(t, f, "test", P["actual"], {k: P[k] for k in ["ens_top3", "ens_top3_w", "ens_hybrid"]})
        sel["targets"][t] = {
            "best_level": best_level, "level_table": lvl_tab.round(5).to_dict(),
            "top3": top3, "top3_weights": {m: float(w[m]) for m in top3}, "hybrids": hybs,
            "single_ranking": {m: float(v) for m, v in cand.items()},
        }
    M = pd.concat([M, pd.DataFrame(extra)], ignore_index=True)

    for t in TARGETS:
        cv = cv_score(M).loc[t]
        bl = sel["targets"][t]["best_level"]
        cand = pd.concat([cv.xs(bl, level="level"), no_level(cv)]).sort_values()
        sel["targets"][t]["ranking"] = {m: float(v) for m, v in cand.items()}
        # Scores of the leaders differ by less than fold-to-fold noise, so the average of the
        # top 3 is preferred whenever it is within ENS_TOL of the best single model: same
        # expected accuracy, less dependence on one model's quirks over an unseen 548 days.
        best = cand.index[0]
        sel["targets"][t]["best_single"] = [m for m in cand.index if not m.startswith("ens_")][0]
        sel["targets"][t]["final"] = "ens_top3" if cand["ens_top3"] <= cand[best] * (1 + ENS_TOL) else best

    # 4) COGS through the ratio: Revenue forecast x forecast of COGS/Revenue
    colkey = lambda t, m: f"{m}|{sel['targets'][t]['best_level']}" if m in HYBRID_FAMILIES else m
    rk, qk = colkey("Revenue", sel["targets"]["Revenue"]["final"]), colkey("Ratio", sel["targets"]["Ratio"]["final"])
    extra = []
    for f in FOLDS:
        P = preds[("COGS", f)]
        P["via_ratio"] = preds[("Revenue", f)][rk] * preds[("Ratio", f)][qk]
        extra += score_rows("COGS", f, "test", P["actual"], {"via_ratio": P["via_ratio"]})
    M = pd.concat([M, pd.DataFrame(extra)], ignore_index=True)
    cv = cv_score(M).loc["COGS"]
    direct = sel["targets"]["COGS"]["final"]
    d_score, r_score = sel["targets"]["COGS"]["ranking"][direct], float(cv.loc[("via_ratio", "")])
    sel["ens_tol"] = ENS_TOL
    sel["cogs"] = {"direct_model": direct, "direct_cv": d_score, "via_ratio_cv": r_score,
                   "revenue_col": rk, "ratio_col": qk, "strategy": "via_ratio" if r_score < d_score else "direct"}
    sel["targets"]["COGS"]["ranking"]["via_ratio"] = r_score

    M.to_csv(OUT / "backtest_metrics.csv", index=False)
    for (t, f), P in preds.items():
        P.to_csv(PRED_DIR / f"{t}_{f}.csv", index_label="Date")
    (OUT / "model_selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")

    # console summary
    pd.set_option("display.width", 200)
    for t in TARGETS:
        s = sel["targets"][t]
        print(f"\n=== {t}: level = {s['best_level']}, final = {s['final']}")
        print(pd.DataFrame(s["level_table"]).round(4).to_string())
        tt = M[(M["target"] == t) & (M["split"] == "test") & (M["level"].isin(["", s["best_level"]]))]
        tab = tt.pivot_table(index="model", columns="fold", values="nRMSE")[list(FOLDS)]
        tab["CV"] = tab[CV_FOLDS].mean(axis=1)
        print(tab.sort_values("CV").round(4).to_string())
    print("\nCOGS strategy:", sel["cogs"])


if __name__ == "__main__":
    sys.exit(main())
