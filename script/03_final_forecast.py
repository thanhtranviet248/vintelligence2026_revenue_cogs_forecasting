"""Step 3: retrain the selected models on all data, forecast 2023-01-01..2024-07-01,
write the submission, and produce the explainability artefacts.

Outputs:
    submission/submission.csv        Date, Revenue, COGS  (same layout as sample_submission.csv)
    outputs/final_forecast.csv       forecast, member models, level, 80% band, implied COGS/Revenue
    outputs/explain_importance.csv   gain / TreeSHAP / permutation importance per feature
    outputs/explain_dependence.csv   TreeSHAP contribution vs feature value (top features)
    outputs/explain_components.csv   log-linear decomposition of the forecast (seasonal groups)
    outputs/explain_levels.csv       annual level (year effect) per target
    outputs/explain_coefs.csv        coefficients of the log-linear model (promo / edge effects)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import (FEATURE_LABELS, OUT, SEED, SUBMISSION, TEST_END, TEST_START, TRAIN_END, TREE_FEATURES,
                    load_promotions, load_sales, metrics)
from models import HYBRID_FAMILIES, LevelModel, fold_features, run_all, shape_lgb, test_index_for

ENS = ("ens_top3", "ens_top3_w", "ens_hybrid")


def final_prediction(te: dict, s: dict) -> pd.Series:
    """Combine member forecasts the way the backtest selected."""
    key = lambda m: f"{m}|{s['best_level']}" if m in HYBRID_FAMILIES else m
    f = s["final"]
    if f == "ens_top3":
        return sum(te[key(m)] for m in s["top3"]) / len(s["top3"])
    if f == "ens_top3_w":
        return sum(te[key(m)] * s["top3_weights"][m] for m in s["top3"])
    if f == "ens_hybrid":
        return sum(te[key(m)] for m in s["hybrids"]) / len(s["hybrids"])
    return te[key(f)]


def needed(s: dict) -> set:
    f = s["final"]
    return set(s["hybrids"]) if f == "ens_hybrid" else set(s["top3"]) if f in ENS else {f}


def error_band(target_col: str, sel: dict) -> tuple[float, float]:
    """Empirical 10% / 90% quantiles of actual / forecast over all pre-break-free folds + holdout."""
    r = []
    for f in sel["cv_folds"] + ["HOLDOUT"]:
        P = pd.read_csv(OUT / "preds" / f"{target_col}_{f}.csv", index_col="Date", parse_dates=True)
        col = "via_ratio" if (target_col == "COGS" and sel["cogs"]["strategy"] == "via_ratio") else sel["targets"][target_col]["final"]
        r.append(P["actual"] / P[col])
    r = pd.concat(r)
    return float(r.quantile(0.10)), float(r.quantile(0.90))


def main():
    sel = json.loads((OUT / "model_selection.json").read_text(encoding="utf-8"))
    sales = load_sales()
    sales["Ratio"] = sales["COGS"] / sales["Revenue"]
    cat = pd.read_csv(OUT / "category_daily.csv", parse_dates=["Date"], index_col="Date")
    promos = load_promotions()
    origin = pd.Timestamp(TRAIN_END)
    test_index = test_index_for(origin)
    assert test_index[0] == pd.Timestamp(TEST_START) and test_index[-1] == pd.Timestamp(TEST_END)
    F = fold_features(sales.index[0], promos, origin)
    lgb_params = sel["lgb_params"]

    # --- final models, trained on everything up to 2022-12-31 ---------------------------
    out = pd.DataFrame(index=test_index)
    lms, levels = {}, []
    for t in ["Revenue", "COGS", "Ratio"]:
        s = sel["targets"][t]
        c = cat[[k for k in cat.columns if k.startswith(t + "__")]] if t != "Ratio" else None
        te, _, lm = run_all(sales[t], F, test_index, cat=c, light=(t == "Ratio"), lgb_params=lgb_params, only=needed(s))
        lms[t] = lm
        out[f"{t}_direct"] = final_prediction(te, s)
        for m in needed(s):
            out[f"{t}__{m}"] = te[f"{m}|{s['best_level']}" if m in HYBRID_FAMILIES else m]
        fc = np.exp(lm.level_forecast(test_index, s["best_level"]))
        out[f"{t}_level"] = fc
        lv = pd.DataFrame({"target": t, "year": lm.a.index, "level": np.exp(lm.a.values), "n_days": lm.n.values, "kind": "history"})
        fut = pd.DataFrame({"target": t, "year": sorted(set(test_index.year)), "kind": "forecast"})
        fut["level"] = [float(fc[test_index.year == y].iloc[0]) for y in fut["year"]]
        levels += [lv, fut]
        print(f"{t}: final={s['final']} members={sorted(needed(s))} level={s['best_level']}")
    pd.concat(levels).to_csv(OUT / "explain_levels.csv", index=False)

    out["Revenue"] = out["Revenue_direct"]
    out["COGS_via_ratio"] = out["Revenue"] * out["Ratio_direct"]
    out["COGS"] = out["COGS_via_ratio"] if sel["cogs"]["strategy"] == "via_ratio" else out["COGS_direct"]
    out["implied_ratio"] = out["COGS"] / out["Revenue"]
    for t in ["Revenue", "COGS"]:
        lo, hi = error_band(t, sel)
        out[f"{t}_lo"], out[f"{t}_hi"] = out[t] * lo, out[t] * hi
        print(f"{t}: 80% band = forecast x [{lo:.3f}, {hi:.3f}]")
    assert out[["Revenue", "COGS"]].notna().all().all() and (out[["Revenue", "COGS"]] > 0).all().all()
    out.to_csv(OUT / "final_forecast.csv", index_label="Date")

    sample = pd.read_csv(SUBMISSION / "sample_submission.csv")
    sub = out[["Revenue", "COGS"]].round(2).reset_index(names="Date")
    sub["Date"] = sub["Date"].dt.strftime("%Y-%m-%d")
    assert list(sub.columns) == list(sample.columns) and list(sub["Date"]) == list(sample["Date"])
    sub.to_csv(SUBMISSION / "submission.csv", index=False)
    print("submission rows:", len(sub))

    # --- sanity summary ------------------------------------------------------------------
    y22 = sales.loc["2022"]
    print("2022 mean  Revenue %.0f  COGS %.0f  ratio %.3f" % (y22["Revenue"].mean(), y22["COGS"].mean(), y22["COGS"].sum() / y22["Revenue"].sum()))
    for y in (2023, 2024):
        o = out[out.index.year == y]
        print("%d mean  Revenue %.0f  COGS %.0f  ratio %.3f" % (y, o["Revenue"].mean(), o["COGS"].mean(), o["COGS"].sum() / o["Revenue"].sum()))

    # --- explainability (Revenue, LightGBM shape model = one of the ensemble members) ----
    y = sales["Revenue"]
    lm = lms["Revenue"]
    _, _, model = shape_lgb(y, lm, F, test_index, params=lgb_params)
    X_all = F.loc[F.index, TREE_FEATURES]
    contrib = model.predict(X_all, pred_contrib=True)
    shap = pd.DataFrame(contrib[:, :-1], index=F.index, columns=TREE_FEATURES)
    base = float(contrib[0, -1])
    gain = pd.Series(model.booster_.feature_importance("gain"), index=TREE_FEATURES)
    imp = pd.DataFrame({
        "feature": TREE_FEATURES, "label": [FEATURE_LABELS.get(f, f) for f in TREE_FEATURES],
        "gain_pct": (gain / gain.sum() * 100).values,
        "shap_train": shap.loc[y.index].abs().mean().values,
        "shap_forecast": shap.loc[test_index].abs().mean().values,
    })

    # permutation importance on the HOLDOUT, with the model fitted only on data before it
    h_origin = pd.Timestamp(sel["folds"]["HOLDOUT"])
    h_idx = test_index_for(h_origin)
    Fh = fold_features(sales.index[0], promos, h_origin)
    yh = y.loc[:h_origin]
    lmh = LevelModel(yh, Fh)
    _, _, mh = shape_lgb(yh, lmh, Fh, h_idx, params=lgb_params)
    lvl = np.exp(lmh.level_forecast(h_idx, sel["targets"]["Revenue"]["best_level"])).values
    Xh, act = Fh.loc[h_idx, TREE_FEATURES], y.loc[h_idx].values
    rmse = lambda X: metrics(act, mh.predict(X) * lvl)["RMSE"]
    base_rmse = rmse(Xh)
    rng = np.random.default_rng(SEED)
    groups = {f: [f] for f in TREE_FEATURES}
    perm = {}
    for g, cols in groups.items():
        inc = []
        for _ in range(20):
            Xp = Xh.copy()
            Xp[cols] = Xp[cols].values[rng.permutation(len(Xp))]
            inc.append(rmse(Xp) / base_rmse - 1)
        perm[g] = (np.mean(inc) * 100, np.std(inc) * 100)
    imp["perm_rmse_increase_pct"] = [perm[f][0] for f in TREE_FEATURES]
    imp["perm_sd"] = [perm[f][1] for f in TREE_FEATURES]

    # grouped view: correlated calendar features share credit, so also report by group
    def group_of(f):
        if f.startswith("promo_"):
            return "Khuyến mãi"
        if f in ("day", "days_in_month", "days_to_month_end", "month_edge", "month_pos"):
            return "Vị trí trong tháng"
        # tet_delta moves with day-of-year (Tết only shifts ~±15 days), so the trees use it as a
        # second "position in the year" axis; it is grouped with seasonality, not with holidays.
        if f in ("month", "doy", "weekofyear", "tet_delta"):
            return "Mùa vụ trong năm (gồm khoảng cách tới Tết)"
        if f == "odd_year":
            return "Năm chẵn / lẻ"
        if f == "dow":
            return "Thứ trong tuần"
        return "Tết & ngày lễ"
    imp["group"] = imp["feature"].map(group_of)
    gperm = {}
    for g, d in imp.groupby("group"):
        cols, inc = list(d["feature"]), []
        for _ in range(20):
            Xp = Xh.copy()
            Xp[cols] = Xp[cols].values[rng.permutation(len(Xp))]
            inc.append(rmse(Xp) / base_rmse - 1)
        gperm[g] = np.mean(inc) * 100
    imp["group_perm_rmse_increase_pct"] = imp["group"].map(gperm)
    imp["group_shap_forecast"] = imp["group"].map(shap.loc[test_index].T.groupby(imp.set_index("feature")["group"]).sum().T.abs().mean())
    imp.sort_values("shap_train", ascending=False).to_csv(OUT / "explain_importance.csv", index=False)
    print(imp.sort_values("shap_train", ascending=False).head(12)[["feature", "gain_pct", "shap_train", "perm_rmse_increase_pct"]].round(3).to_string())
    print("groups:", {k: round(v, 1) for k, v in gperm.items()}, "| holdout RMSE lgb:", round(base_rmse))

    top = list(imp.sort_values("shap_train", ascending=False)["feature"].head(8))
    dep = pd.concat([pd.DataFrame({"feature": f, "value": F.loc[y.index, f].values, "shap": shap.loc[y.index, f].values,
                                   "odd_year": F.loc[y.index, "odd_year"].values}) for f in top])
    dep.to_csv(OUT / "explain_dependence.csv", index=False)
    shap.loc[test_index].assign(base=base).to_csv(OUT / "explain_shap_forecast.csv", index_label="Date")

    # log-linear decomposition (the transparent member of the family)
    comp = lm.components(F.index)
    comp.insert(0, "level_log", np.r_[lm.level_train().values, lm.level_forecast(test_index, sel["targets"]["Revenue"]["best_level"]).values])
    comp["period"] = np.where(comp.index <= origin, "history", "forecast")
    comp.to_csv(OUT / "explain_components.csv", index_label="Date")
    coefs = pd.DataFrame({"term": lm.b.index, "coef_log": lm.b.values, "effect_pct": (np.exp(lm.b.values) - 1) * 100})
    coefs.to_csv(OUT / "explain_coefs.csv", index=False)


if __name__ == "__main__":
    main()
