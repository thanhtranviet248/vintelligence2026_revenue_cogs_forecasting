"""Step 4: the single pipeline report (problem, data quality, EDA, strategy, data split, features, models, explainability, forecast, limits).

Reads outputs/quality_sections.json (01b_quality.py), outputs/eda_sections.json (01_eda.py) and the artefacts of 02_backtest.py and 03_final_forecast.py,
and writes one paged, interactive file: reports/pipeline_report.html.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from common import (FEATURE_LABELS, HORIZON, OUT, PALETTE, PROMO_KEYS, REPORTS, TEST_END, TEST_START, TRAIN_END, TREE_FEATURES,
                    build_features, design_matrix, load_promotions, load_sales, project_promotions)
from models import HYBRID_FAMILIES, LEVEL_LABELS, MODEL_LABELS, lin_design
from report import fig_html, layout, note, paged, table_html, tiles

BLUE, ORANGE, GREEN, YELLOW = PALETTE[:4]
GREY = "#8a8a8a"
FOLD_ORDER = ["F1", "F2", "F3", "F4", "HOLDOUT"]


def M(v):
    return f"{v / 1e6:,.2f}M"


def preds(target, fold):
    return pd.read_csv(OUT / "preds" / f"{target}_{fold}.csv", index_col="Date", parse_dates=True)


def main():
    sel = json.loads((OUT / "model_selection.json").read_text(encoding="utf-8"))
    met = pd.read_csv(OUT / "backtest_metrics.csv")
    fc = pd.read_csv(OUT / "final_forecast.csv", index_col="Date", parse_dates=True)
    imp = pd.read_csv(OUT / "explain_importance.csv")
    dep = pd.read_csv(OUT / "explain_dependence.csv")
    comp = pd.read_csv(OUT / "explain_components.csv", index_col="Date", parse_dates=True)
    coefs = pd.read_csv(OUT / "explain_coefs.csv").set_index("term")
    levels = pd.read_csv(OUT / "explain_levels.csv")
    tune = pd.read_csv(OUT / "lgb_tuning.csv")
    sales = load_sales()
    cv = sel["cv_folds"]
    R, C = sel["targets"]["Revenue"], sel["targets"]["COGS"]

    def test_rows(target):
        s = sel["targets"][target]
        d = met[(met.target == target) & (met.split == "test")]
        return d[d.level.isna() | (d.level == s["best_level"])]

    def wide(target, col="nRMSE"):
        d = test_rows(target).pivot_table(index="model", columns="fold", values=col)[FOLD_ORDER]
        d.insert(0, "CV", d[cv].mean(axis=1))
        return d.sort_values("CV")

    def row(target, model, fold="HOLDOUT"):
        d = test_rows(target)
        return d[(d.model == model) & (d.fold == fold)].iloc[0]

    cogs_final = "via_ratio" if sel["cogs"]["strategy"] == "via_ratio" else C["final"]
    wR, wC = wide("Revenue"), wide("COGS")
    hR, hC = row("Revenue", R["final"]), row("COGS", cogs_final)
    naive_h = row("Revenue", "naive_1y")
    B = {}
    E = json.loads((OUT / "eda_sections.json").read_text(encoding="utf-8"))
    Q = json.loads((OUT / "quality_sections.json").read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- 1. summary
    members = ", ".join(m.upper() if m != "lgb_cat" else "LightGBM by category" for m in R["top3"])
    gain_vs_naive = (1 - wR.loc[R["final"], "CV"] / wR.loc["naive_1y", "CV"]) * 100
    body = tiles([
        ("Final model (Revenue)", "Ensemble top-3", f"Hybrid base level × ({members})"),
        ("Cross-validation nRMSE", f"{wR.loc[R['final'], 'CV']:.3f}", f"Naive last year: {wR.loc['naive_1y', 'CV']:.3f} ({gain_vs_naive:.0f}% better)"),
        ("Holdout Revenue — RMSE", M(hR.RMSE), f"nRMSE {hR.nRMSE:.3f} · MAE {M(hR.MAE)}"),
        ("Holdout Revenue — MAPE", f"{hR.MAPE:.1f}%", f"Monthly WAPE {hR.mWAPE:.1f}% · Bias {hR['Bias%']:+.1f}%"),
        ("Holdout COGS — RMSE", M(hC.RMSE), f"MAPE {hC.MAPE:.1f}% · nRMSE {hC.nRMSE:.3f}"),
        ("Forecast 2023-01 → 2024-07", M(fc.Revenue.mean()) + "/day", f"Total {fc.Revenue.sum() / 1e9:,.2f}B · COGS/Revenue {fc.COGS.sum() / fc.Revenue.sum():.3f}"),
    ])
    body += f"""<ul>
<li><b>Problem:</b> a long-range, 548-day daily forecast (2023-01-01 → 2024-07-01) of <b>Revenue</b> and <b>COGS</b>. At this range only
variables <i>known in advance</i> are usable (calendar, position in month, the recurring promo calendar, even/odd year); no lags or web traffic.</li>
<li><b>Winning approach:</b> split the series into a <b>yearly base level</b> × a <b>within-year shape</b>. The base level is extrapolated as “last year's level”;
the shape (seasonality, start/end of month, weekday, promotions) is learned by tree models on data normalised to the base level.</li>
<li><b>Accuracy:</b> daily errors are still large (MAPE ≈ {hR.MAPE:.0f}%) because daily noise is high, but monthly totals are off by only ≈ {hR.mWAPE:.0f}%.
Compared with the “same day last year” naive, holdout RMSE drops by {(1 - hR.RMSE / naive_h.RMSE) * 100:.0f}%.</li>
<li><b>The biggest risk is the base level, not the shape:</b> when the level breaks as it did in 2019 (−39%), every model that relies on it is badly wrong
(fold F3: nRMSE ≈ {wR.loc[R['final'], 'F3']:.2f}). The 80% band in this report does <u>not</u> cover a structural-break scenario.</li>
</ul>"""
    body += note("<b>The test set has no labels.</b> <code>sample_submission.csv</code> only contains placeholder values, so “testing on the test set” here means "
                 "a sanity check of the forecast (<a href='#forecast/results'>Final Model &amp; Forecast page</a>). True accuracy is estimated with the last-548-day holdout and a rolling-origin backtest.", warn=True)
    B["summary"] = body

    # ---------------------------------------------------------------- 2. validation design
    rows = []
    for f in FOLD_ORDER:
        o = pd.Timestamp(sel["folds"][f])
        a = preds("Revenue", f)
        role = {"F3": "Reported only — the forecast origin sits right before the 2019 break", "HOLDOUT": "Final evaluation — not used for selection or tuning"}.get(f, "Model selection (CV)")
        rows.append({"Fold": f, "Train to": o.date(), "Forecast from": a.index[0].date(), "to": a.index[-1].date(),
                     "Days": len(a), "Mean Revenue/day": a.actual.mean(), "Role": role})
    body = "<p>Each fold reproduces the real situation: train up to the origin date, then forecast the next <b>548 days</b> using only information available at the origin " \
           "(the future promo calendar is <i>projected</i> from the years before the origin; the actual calendar is not used).</p>"
    body += table_html(pd.DataFrame(rows), {"Days": ".0f", "Mean Revenue/day": ",.0f"})
    body += f"""<ul><li><b>Selection criterion:</b> mean nRMSE (= RMSE / mean revenue) over {", ".join(cv)}. Normalising lets folds with different revenue levels contribute equally.</li>
<li><b>Reported metrics:</b> RMSE, MAE, MAPE, WAPE, Bias% (= Σ(forecast − actual) / Σ actual), R², and the WAPE of monthly totals.</li>
<li><b>Train</b> = the in-sample error of that same fold, used to measure overfitting (<a href="#models/overfit">Train – CV – Holdout</a>).</li></ul>"""
    B["folds"] = body

    # ---------------------------------------------------------------- 3. leaderboard
    def board(w, final):
        t = w.reset_index()
        t.insert(0, "Model", t.pop("model").map(lambda k: MODEL_LABELS.get(k, k)))
        hl = list(w.index).index(final)
        return table_html(t.rename(columns={"CV": "CV (F1,F2,F4)", "F3": "F3 (break)", "HOLDOUT": "Holdout"}),
                          {c: ".3f" for c in ["CV (F1,F2,F4)", "F1", "F2", "F3 (break)", "F4", "Holdout"]}, highlight=hl)

    d = wR.iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["CV"], y=[MODEL_LABELS.get(k, k) for k in d.index], mode="markers", name="CV (F1, F2, F4)",
                             marker=dict(size=11, color=BLUE), hovertemplate="%{x:.3f}"))
    fig.add_trace(go.Scatter(x=d["HOLDOUT"], y=[MODEL_LABELS.get(k, k) for k in d.index], mode="markers", name="Holdout",
                             marker=dict(size=11, color=ORANGE, symbol="diamond"), hovertemplate="%{x:.3f}"))
    layout(fig, "Revenue — nRMSE by model (lower = better)", 560, xtitle="nRMSE")
    fig.update_layout(margin=dict(l=360), hovermode="y unified")
    fig.update_yaxes(showgrid=True)
    body = fig_html(fig)
    body += "<h3>Revenue — nRMSE by fold</h3>" + board(wR, R["final"])
    hold = test_rows("Revenue")
    hold = hold[hold.fold == "HOLDOUT"].set_index("model").loc[wR.index, ["RMSE", "MAE", "MAPE", "WAPE", "mWAPE", "Bias%", "R2"]].reset_index()
    hold.insert(0, "Model", hold.pop("model").map(lambda k: MODEL_LABELS.get(k, k)))
    body += "<h3>Revenue — all metrics on the holdout (2021-07-02 → 2022-12-31)</h3>" + table_html(
        hold.rename(columns={"mWAPE": "Monthly WAPE", "MAPE": "MAPE %", "WAPE": "WAPE %"}),
        {"RMSE": ",.0f", "MAE": ",.0f", "MAPE %": ".1f", "WAPE %": ".1f", "Monthly WAPE": ".1f", "Bias%": "+.1f", "R2": ".3f"},
        highlight=list(wR.index).index(R["final"]))
    best, spread = R["best_single"], wR.loc[R["final"], "CV"] / wR.loc[R["best_single"], "CV"] - 1
    body += note(f"<b>Why the ensemble rather than the best single model?</b> {MODEL_LABELS[best]} has the lowest CV score ({wR.loc[best, 'CV']:.4f}); "
                 f"the top-3 ensemble is {spread * 100:.1f}% worse — far less than the variation between folds. The rule applied: if the ensemble is within "
                 f"{sel['ens_tol'] * 100:.0f}% of the best model, pick the ensemble (more stable, less dependent on one algorithm). "
                 "<b>For transparency:</b> this rule was added <i>after</i> the holdout results had been seen, so the holdout is no longer fully “blind” to the "
                 "ensemble-or-single choice. The gap between the two options on the holdout is "
                 f"{abs(wR.loc[R['final'], 'HOLDOUT'] - wR.loc[best, 'HOLDOUT']):.4f} nRMSE — within the noise.", warn=True)
    body += """<ul><li>The <b>hybrid base level × tree</b> group (XGBoost, LightGBM, CatBoost, bottom-up by category) leads, with its members almost tied.</li>
<li><b>Direct LightGBM</b> (no level split) is worse: trees cannot extrapolate the base level of an unseen year.</li>
<li><b>MLP</b> fits the training data very closely but is worse than the trees out of sample; with ~3,800 data points, deep learning has no advantage.</li>
<li><b>Pure time-series models</b> (ETS, SARIMAX, Prophet) are far behind over 548 days. Prophet fails on F4 because it extrapolates the 2019 decline linearly.
On the break fold F3 alone, SARIMAX and Prophet are less wrong because they are not anchored to the 2018 level.</li>
<li><b>Croston</b> is not used: there is no intermittent demand at total or category level (every day has revenue).</li></ul>"""
    B["leaderboard"] = body

    # ---------------------------------------------------------------- 4. train vs test
    tr = met[(met.target == "Revenue") & (met.split == "train") & met.fold.isin(cv)].groupby("model").nRMSE.mean()
    keys = [k for k in wR.index if k in tr.index]
    fig = go.Figure()
    lab = [MODEL_LABELS[k] for k in keys][::-1]
    fig.add_trace(go.Bar(y=lab, x=tr[keys].values[::-1], orientation="h", name="Train (in-sample)", marker_color=BLUE, hovertemplate="%{x:.3f}"))
    fig.add_trace(go.Bar(y=lab, x=wR.loc[keys, "CV"].values[::-1], orientation="h", name="CV (next 548 days)", marker_color=ORANGE, hovertemplate="%{x:.3f}"))
    fig.add_trace(go.Bar(y=lab, x=wR.loc[keys, "HOLDOUT"].values[::-1], orientation="h", name="Holdout", marker_color=GREEN, hovertemplate="%{x:.3f}"))
    layout(fig, "Revenue — nRMSE on train, CV and holdout", 640, xtitle="nRMSE")
    fig.update_layout(margin=dict(l=360), barmode="group", bargap=0.25, hovermode="y unified")
    body = fig_html(fig)
    body += f"""<ul><li>The tree models have a train nRMSE of ≈ {tr['lgb']:.2f} versus ≈ {wR.loc['lgb', 'CV']:.2f} out of sample. Most of this gap comes from
<b>base-level error</b> (training knows each year's true level, out of sample it must be guessed), not only from overfitting the shape.</li>
<li>MLP has the largest gap (train {tr['mlp']:.2f} → CV {wR.loc['mlp', 'CV']:.2f}): clear overfitting.</li>
<li>CV and holdout agree on the ranking — a sign that model selection did not overfit the folds.</li></ul>"""
    B["overfit"] = body

    # ---------------------------------------------------------------- 5. level + tuning
    lt = pd.DataFrame(R["level_table"]).rename(index=MODEL_LABELS, columns=LEVEL_LABELS)
    lt.loc["Mean"] = lt.mean()
    body = "<p>The base level of the future year is the only thing the model has to <i>extrapolate</i>. Four extrapolation methods are compared by CV nRMSE:</p>"
    body += table_html(lt.reset_index(names="Shape model"), {c: ".3f" for c in lt.columns})
    body += "<p>“Last year's level” is both the best and the simplest; a 2-year mean or exponential smoothing reacts slowly after the 2019 break and is clearly worse.</p>"
    tw = tune.pivot_table(index=["config", "n_estimators", "learning_rate", "num_leaves", "min_child_samples"], columns="fold", values="nRMSE").reset_index()
    tw["CV"] = tw[cv].mean(axis=1)
    tw = tw.sort_values("CV").reset_index(drop=True)
    body += "<h3>LightGBM tuning (CV folds only)</h3>" + table_html(
        tw, {"n_estimators": ".0f", "num_leaves": ".0f", "min_child_samples": ".0f", "learning_rate": ".2f", **{c: ".4f" for c in cv + ["CV"]}},
        highlight=int(tw.index[tw.config == sel["lgb_config"]][0]))
    body += "<p>The grid is deliberately small: with 3 folds, a wider search would fit the noise of the folds themselves. XGBoost, CatBoost and MLP use fixed conservative settings.</p>"
    B["base_level"] = body

    # ---------------------------------------------------------------- 6. holdout diagnostics
    H = preds("Revenue", "HOLDOUT")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=H.index, y=H.actual, name="Actual", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=H.index, y=H[R["final"]], name="Forecast (ensemble top-3)", line=dict(color=BLUE, width=2)))
    layout(fig, "Holdout — daily Revenue: actual and forecast", 400, ytitle="VND / day")
    body = fig_html(fig)
    mth = H[["actual", R["final"], "naive_1y"]].resample("MS").sum()
    fig = go.Figure()
    for c, n, col in [("actual", "Actual", GREY), (R["final"], "Ensemble top-3", BLUE), ("naive_1y", "Naive last year", ORANGE)]:
        fig.add_trace(go.Bar(x=mth.index, y=mth[c], name=n, marker_color=col, hovertemplate="%{y:,.0f}"))
    layout(fig, "Holdout — monthly Revenue totals", 380, ytitle="VND / month")
    fig.update_layout(barmode="group", bargap=0.2)
    body += fig_html(fig)

    err = (H[R["final"]] - H.actual)
    pe = err / H.actual * 100
    bym = (err.groupby(H.index.month).sum() / H.actual.groupby(H.index.month).sum() * 100)
    byd = (err.groupby(H.index.dayofweek).sum() / H.actual.groupby(H.index.dayofweek).sum() * 100)
    f1 = go.Figure(go.Bar(x=[pd.Timestamp(2001, m, 1).strftime("%b") for m in bym.index], y=bym.values, marker_color=BLUE, hovertemplate="%{y:+.1f}%<extra></extra>"))
    layout(f1, "Bias by month (forecast − actual, % of actual)", 320, ytitle="%")
    f2 = go.Figure(go.Bar(x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=byd.values, marker_color=BLUE, hovertemplate="%{y:+.1f}%<extra></extra>"))
    layout(f2, "Bias by day of week", 320, ytitle="%")
    f3 = go.Figure(go.Histogram(x=pe.clip(-80, 120), nbinsx=50, marker_color=BLUE, hovertemplate="%{x}%: %{y} days<extra></extra>"))
    layout(f3, "Distribution of daily % error", 320, xtitle="(forecast − actual) / actual, %", ytitle="Days")
    lim = [0, float(max(H.actual.max(), H[R["final"]].max()))]
    f4 = go.Figure()
    f4.add_trace(go.Scatter(x=H.actual, y=H[R["final"]], mode="markers", marker=dict(size=5, color=BLUE, opacity=0.5), name="Day",
                            hovertemplate="Actual %{x:,.0f}<br>Forecast %{y:,.0f}<extra></extra>"))
    f4.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=GREY, width=1, dash="dot"), name="Forecast = actual", hoverinfo="skip"))
    layout(f4, "Forecast versus actual", 320, xtitle="Actual", ytitle="Forecast")
    f4.update_layout(hovermode="closest")
    body += f'<div class="grid2">{fig_html(f1)}{fig_html(f2)}</div><div class="grid2">{fig_html(f3)}{fig_html(f4)}</div>'
    y21, y22 = H.loc["2021"], H.loc["2022"]
    b21 = (y21[R["final"]].sum() / y21.actual.sum() - 1) * 100
    b22 = (y22[R["final"]].sum() / y22.actual.sum() - 1) * 100
    body += f"""<ul><li>The forecast follows the seasonal rhythm and the start/end-of-month peaks well; the remaining error is mostly a <b>level offset</b>: bias {hR['Bias%']:+.1f}% over the whole holdout
({b21:+.1f}% in the second half of 2021, {b22:+.1f}% in 2022). Revenue in 2022 recovered above the base level estimated at the forecast origin (mid-2021), to which the model is anchored.</li>
<li>Bias by weekday is almost uniform → the day-of-week effect was learned correctly; bias by month fluctuates → the seasonal shape changes slightly between years.</li></ul>"""
    P3 = preds("Revenue", "F3")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=P3.index, y=P3.actual.rolling(7).mean(), name="Actual", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=P3.index, y=P3[R["final"]].rolling(7).mean(), name="Ensemble top-3", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=P3.index, y=P3["sarimax"].rolling(7).mean(), name="SARIMAX", line=dict(color=ORANGE, width=2)))
    layout(fig, "Fold F3 (origin 2018-12-31, right before the break) — 7-day moving average", 360, ytitle="VND / day")
    body += "<h3>Bad case: structural break</h3>" + fig_html(fig)
    body += note(f"On F3 the shape is still right but the true base level is ~39% lower → nRMSE {wR.loc[R['final'], 'F3']:.2f}, almost 3 times the usual value. "
                 "No known-in-advance variable in the data signals this break, so no model in this set could have guarded against it. "
                 "In real operation the base level should be updated as soon as a few weeks of new data are available.", warn=True)
    B["holdout"] = body

    # ---------------------------------------------------------------- 7. COGS
    keep = [k for k in ["via_ratio", "ens_top3", "ens_hybrid", "xgb", "lgb", "lgb_cat", "lgb_direct", "sarimax", "naive_1y"] if k in wC.index]
    t = wC.loc[keep].sort_values("CV").reset_index()
    names = {**MODEL_LABELS, "ens_top3": "Direct COGS: " + MODEL_LABELS["ens_top3"]}
    t.insert(0, "COGS method", t.pop("model").map(lambda k: names.get(k, k)))
    body = "<p>Two strategies: (a) forecast <b>COGS directly</b> with the same pipeline; (b) forecast the <b>COGS/Revenue ratio</b> and multiply by the Revenue forecast.</p>"
    body += table_html(t.rename(columns={"CV": "CV (F1,F2,F4)", "F3": "F3 (break)", "HOLDOUT": "Holdout"}),
                       {c: ".3f" for c in ["CV (F1,F2,F4)", "F1", "F2", "F3 (break)", "F4", "Holdout"]}, highlight=int(t.index[t["COGS method"] == names[cogs_final]][0]))
    HR = preds("Ratio", "HOLDOUT")
    rr = row("Ratio", sel["targets"]["Ratio"]["final"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=HR.index, y=HR.actual.rolling(7).mean(), name="Actual", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=HR.index, y=HR[sel["targets"]["Ratio"]["final"]].rolling(7).mean(), name="Forecast", line=dict(color=BLUE, width=2)))
    layout(fig, "Holdout — COGS/Revenue ratio (7-day moving average)", 340, ytitle="COGS / Revenue")
    body += fig_html(fig)
    body += f"""<ul><li>The two strategies are <b>tied</b> on CV ({sel['cogs']['via_ratio_cv']:.4f} versus {sel['cogs']['direct_cv']:.4f}). The <b>ratio route</b> is chosen because it keeps the forecast
profit margin consistent between the two columns of the submission file (COGS cannot “drift away” from Revenue).</li>
<li>The COGS/Revenue ratio is very easy to forecast (holdout MAPE {rr.MAPE:.1f}%): it depends almost entirely on the promo calendar — ≈ 0.80 without promotions, higher during discounts,
and higher in odd years than in even years because of the additional Urban Blowout and Rural Special.</li></ul>"""
    B["cogs"] = body

    # ---------------------------------------------------------------- 8. explainability
    top = imp.sort_values("shap_train", ascending=False).head(15).iloc[::-1]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=("TreeSHAP: mean |contribution|", "Permutation on holdout: RMSE increase %", "Gain: % of total gain"))
    for i, (c, f) in enumerate([("shap_train", ".3f"), ("perm_rmse_increase_pct", ".1f"), ("gain_pct", ".1f")], 1):
        fig.add_trace(go.Bar(y=top.label, x=top[c], orientation="h", marker_color=BLUE, showlegend=False,
                             hovertemplate="%{y}: %{x:" + f + "}<extra></extra>"), 1, i)
    layout(fig, "", 520)
    fig.update_layout(margin=dict(l=250, t=40), hovermode="closest")
    fig.update_annotations(font=dict(size=13, color="#191919"))
    fig.update_xaxes(showgrid=True, gridcolor="#e7e7e7")
    fig.update_yaxes(showgrid=False)
    body = "<p>The explanations are based on the LightGBM member of the ensemble (target: the <b>shape index</b> = daily revenue / yearly base level; 1.0 means equal to the base level). " \
           "Three independent measures: TreeSHAP (contribution to each prediction), permutation on the holdout (how much accuracy is lost when a variable is shuffled), and gain (how much it is used in tree splits).</p>"
    body += "<h3>Top 15 features</h3>" + fig_html(fig)
    g = imp.groupby("group").agg(n=("feature", "size"), perm=("group_perm_rmse_increase_pct", "first"), shap=("group_shap_forecast", "first"),
                                 gain=("gain_pct", "sum")).sort_values("perm", ascending=False).reset_index()
    g.columns = ["Feature group", "Features", "Whole-group permutation: holdout RMSE increase %", "Group mean |SHAP| (forecast period)", "Gain %"]
    body += "<h3>By group</h3>" + table_html(g, {"Features": ".0f", "Whole-group permutation: holdout RMSE increase %": ".1f", "Group mean |SHAP| (forecast period)": ".3f", "Gain %": ".1f"})
    body += note("<b>How to read the ranking:</b> calendar variables are strongly correlated with each other (day of year, week, month and distance to Tet all describe “where we are in the year”), "
                 "so the model splits the work between them and the rank of any single variable is unstable. The group table (permuting the whole group at once) is more reliable. "
                 "<code>Distance to Tet</code> ranking first does not mean Tet has a strong effect: the EDA shows that Tet week is hardly unusual; "
                 "the trees use this variable as a second “position in the year” axis.")
    B["ex_imp"] = body

    feats = [f for f in ["doy", "month_edge", "days_to_month_end", "dow"] if f in set(dep.feature)]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[FEATURE_LABELS.get(f, f) for f in feats], vertical_spacing=0.16, horizontal_spacing=0.08)
    for i, f in enumerate(feats):
        d = dep[dep.feature == f]
        if f == "doy":
            for odd, col, n in [(0, BLUE, "Even year"), (1, ORANGE, "Odd year")]:
                a = d[d.odd_year == odd].groupby("value").shap.mean().rolling(7, center=True, min_periods=1).mean()
                fig.add_trace(go.Scatter(x=a.index, y=a.values, mode="lines", line=dict(color=col, width=2), name=n), 1, 1)
        else:
            a = d.groupby("value").shap.mean()
            fig.add_trace(go.Bar(x=a.index, y=a.values, marker_color=BLUE, showlegend=False,
                                 hovertemplate="%{x}: %{y:+.3f}<extra></extra>"), i // 2 + 1, i % 2 + 1)
    layout(fig, "", 620, )
    fig.update_layout(margin=dict(t=90), hovermode="closest", legend=dict(y=1.09, x=0, xanchor="left"))
    fig.update_annotations(font=dict(size=13, color="#191919"))
    fig.update_yaxes(title_text="SHAP contribution", col=1)
    body = "<p>Mean SHAP for each feature value: positive = pushes the forecast above the base level, negative = pulls it below.</p>" + fig_html(fig)
    body += """<ul><li><b>Day of year:</b> strongly positive contributions from March to June (peak season), negative from October to January. Odd and even years diverge around August
— the trace of Urban Blowout, which only runs in odd years.</li>
<li><b>Month boundary</b> (negative = days left until month end, positive = day number within the month): revenue concentrates in the last 3 days and the first day of the month, then dips during the first week.</li>
<li><b>Day of week</b> (0 = Monday): Friday – Sunday are lower than the start of the week, with a small amplitude.</li></ul>"""
    B["ex_dep"] = body

    # transparent log-linear view
    F = comp[comp.period == "forecast"]
    fig = go.Figure()
    for c, col in zip([c for c in comp.columns if c not in ("level_log", "period")], PALETTE):
        fig.add_trace(go.Scatter(x=F.index, y=np.exp(F[c]).rolling(7, center=True, min_periods=1).mean(), name=c, line=dict(color=col, width=2),
                                 hovertemplate="×%{y:.2f}"))
    layout(fig, "Decomposition of the log-linear forecast: multiplier of each group (7-day moving average)", 420, ytitle="Multiplier (1.0 = neutral)")
    body = '<div class="formula">forecast = base level × seasonality × position in month × weekday × promotions × holidays</div>'
    body += "<p>The log-linear model (Ridge) from the same hybrid family gives a transparent, additive reading. It is not the final model, but it describes the same structure that the tree models refine further.</p>"
    body += fig_html(fig)

    lv = levels[levels.target == "Revenue"]
    fig = go.Figure()
    for k, n, col in [("history", "Estimated from history", BLUE), ("forecast", "Extrapolated for the forecast period", ORANGE)]:
        d = lv[lv.kind == k]
        fig.add_trace(go.Bar(x=d.year.astype(str), y=d.level, name=n, marker_color=col, hovertemplate="%{y:,.0f}"))
    layout(fig, "Yearly base level of Revenue (seasonality and promotions removed)", 340, ytitle="VND / day")
    pe_ = pd.DataFrame([{"Program": n, "During the promo (middle days)": coefs.effect_pct[f"promo_{k}"],
                         "First 3 days (additional)": coefs.effect_pct[f"promo_{k}_first3"], "Last 3 days (additional)": coefs.effect_pct[f"promo_{k}_last3"]}
                        for k, n in [("spring", "Spring Sale"), ("midyear", "Mid-Year Sale"), ("fall", "Fall Launch"), ("yearend", "Year-End Sale"),
                                     ("urban", "Urban Blowout (odd years)"), ("rural", "Rural Special (odd years)")]])
    body += fig_html(fig) + "<h3>Promotion effects on Revenue (log-linear coefficients, %)</h3>" \
            + table_html(pe_, {c: "+.0f" for c in pe_.columns[1:]})
    body += note("Promotion coefficients are <b>conditional correlations, not causal effects</b>: each program runs in exactly the same fixed date window every year, so it is confounded with the seasonality "
                 "of that window (a negative “during the promo” coefficient does not mean promotions reduce revenue). The reliable part is the <b>shape within the promo</b>: "
                 "revenue jumps in the first 3 and last 3 days.")
    B["ex_decomp"] = body

    # ---------------------------------------------------------------- 9. final forecast
    hist = sales.loc["2021-01-01":]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc.index, y=fc.Revenue_hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.Revenue_lo, line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.15)", name="Empirical 80% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.Revenue, name="History", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.Revenue, name="Forecast", line=dict(color=BLUE, width=2)))
    layout(fig, "Daily Revenue: 2021–2022 history and 2023-01-01 → 2024-07-01 forecast", 420, ytitle="VND / day")
    body = fig_html(fig)
    fm = fc[["Revenue", "COGS"]].resample("MS").sum()
    # like-for-like: sum history over the same calendar days (handles the 1-day month 2024-07)
    def same_days(years):
        v = sales.Revenue.reindex(fc.index - pd.DateOffset(years=years))
        return pd.Series(v.values, index=fc.index).resample("MS").sum(min_count=1).values
    prev2, prev1 = same_days(2), same_days(1)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=fm.index, y=prev2, name="Same month, 2 years earlier (same parity)", marker_color=GREY, hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Bar(x=fm.index, y=fm.Revenue, name="Forecast", marker_color=BLUE, hovertemplate="%{y:,.0f}"))
    layout(fig, "Monthly Revenue: forecast versus the same days 2 years earlier (July 2024 has only 1 day)", 360, ytitle="VND / month")
    fig.update_layout(barmode="group", bargap=0.2)
    body += fig_html(fig)
    tb = pd.DataFrame({"Month": [m.strftime("%Y-%m") + (" (1 day)" if m == fm.index[-1] else "") for m in fm.index], "Forecast Revenue": fm.Revenue.values, "Forecast COGS": fm.COGS.values,
                       "COGS/Revenue": (fm.COGS / fm.Revenue).values, "Revenue 1 year earlier": prev1, "Revenue 2 years earlier": prev2})
    tb["vs 2 years earlier %"] = (tb["Forecast Revenue"] / tb["Revenue 2 years earlier"] - 1) * 100
    body += table_html(tb, {"Forecast Revenue": ",.0f", "Forecast COGS": ",.0f", "COGS/Revenue": ".3f", "Revenue 1 year earlier": ",.0f",
                            "Revenue 2 years earlier": ",.0f", "vs 2 years earlier %": "+.1f"})
    ratio_y = (sales.COGS.groupby(sales.index.year).sum() / sales.Revenue.groupby(sales.index.year).sum())
    lo, hi = fc.Revenue_lo.iloc[0] / fc.Revenue.iloc[0], fc.Revenue_hi.iloc[0] / fc.Revenue.iloc[0]
    f23 = fc[fc.index.year == 2023]
    body += f"""<h3>Sanity checks (in place of a labelled test evaluation)</h3><ul>
<li>Submission file: {len(fc)} rows, same date order and columns as the sample file, no missing or negative values.</li>
<li>Mean forecast Revenue for 2023 is {M(f23.Revenue.mean())}/day versus {M(sales.loc['2022'].Revenue.mean())}/day in 2022 and {M(sales.loc['2021'].Revenue.mean())}/day in 2021 (the most recent odd year).
The base level is kept at its 2022 value; the difference comes from the odd-year promotion structure.</li>
<li>Forecast 2023 COGS/Revenue is {f23.COGS.sum() / f23.Revenue.sum():.3f}; history for odd years: 2019 {ratio_y[2019]:.3f}, 2021 {ratio_y[2021]:.3f}; even years: 2020 {ratio_y[2020]:.3f}, 2022 {ratio_y[2022]:.3f}.</li>
<li>80% band = forecast × [{lo:.2f}, {hi:.2f}], taken from the 10%–90% quantiles of daily (actual / forecast) over the CV folds and the holdout. The band reflects daily noise under normal conditions
and does not include a structural-break scenario like 2019.</li></ul>"""
    B["forecast"] = body

    # ---------------------------------------------------------------- 10. limitations
    body = f"""<ul>
<li><b>The competition metric has not been confirmed.</b> The pipeline optimises RMSE and also reports MAE and MAPE. If the official metric is MAPE, the model should be reselected by MAPE
(rerun <code>02_backtest.py --reuse</code> after changing the criterion).</li>
<li><b>The base level is an assumption, not a forecast:</b> 2023–2024 is assumed to stay at the 2022 level. History shows that the level can change by 10% (normal) to 39% (2019) from one year to the next.</li>
<li><b>The future promo calendar is a projection</b> of the yearly recurring pattern (including the odd-year rule). If the actual calendar is available, using it instead will be more accurate.</li>
<li><b>There are only {len(cv)} folds for model selection</b> and the leading models are less than 2% apart — the ranking within the top group is not statistically meaningful; this is why an ensemble is used.</li>
<li><b>The ensemble-preference rule was set after the holdout had been seen</b> (<a href="#models/leaderboard">see the leaderboard</a>). The holdout figures of the single models are not affected.</li>
<li><b>SARIMAX</b> is estimated with a limited number of iterations (with non-convergence warnings) and <b>Prophet/ETS</b> use sensible default settings without deep tuning;
their results are reference points, not upper bounds for each method.</li>
<li><b>Deep learning</b> is limited to one small MLP on calendar features; sequence architectures (N-BEATS, TFT) were not tried because the data is a single series of ~3,800 days.</li>
<li><b>Local models</b> are only built at category level (4 series); product level is not forecast because the submission only needs totals and product series are too noisy over 548 days.</li>
</ul>"""
    B["limitations"] = body

    # ================================================================ new pipeline pages
    P = project_promotions(load_promotions(), (2023, 2024))
    full_idx = pd.date_range(sales.index[0], TEST_END)
    FEAT = build_features(full_idx, P)
    DM = design_matrix(FEAT)
    LD = lin_design(FEAT)
    DAY = 86400000.0

    def span_bar(fig, y, a, b, color, name, shown, text):
        """Horizontal bar from date a to date b on row y (one legend entry per name)."""
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        fig.add_trace(go.Bar(y=[y], x=[((b - a).days + 1) * DAY], base=[a.strftime("%Y-%m-%d")], orientation="h", marker_color=color,
                             name=name, legendgroup=name, showlegend=name not in shown, customdata=[text],
                             hovertemplate="%{customdata}<extra></extra>"))
        shown.add(name)

    def lab(k):
        return MODEL_LABELS.get(k, k)

    # ---------------------------------------------------------------- page 2: problem
    out_spec = pd.DataFrame([
        {"Column": "<code>Date</code>", "Meaning": "Forecast date", "Notes": f"{TEST_START.date()} → {TEST_END.date()}, continuous, {HORIZON} rows"},
        {"Column": "<code>Revenue</code>", "Meaning": "Company-wide net revenue for the day", "Notes": "Non-negative; forecast by the hybrid ensemble"},
        {"Column": "<code>COGS</code>", "Meaning": "Company-wide cost of goods sold for the day", "Notes": "Non-negative; = forecast Revenue × forecast COGS/Revenue ratio"},
    ])
    B["outputs"] = ("<p>The final product of the pipeline is <code>submission/submission.csv</code>, with the same row order and columns as <code>sample_submission.csv</code>.</p>"
                  + table_html(out_spec)
                  + """<ul><li><b>A single forecast origin:</b> all 548 days are forecast from information available up to 2022-12-31; no new data arrives during the period.</li>
<li><b>Consequence:</b> every feature must be computable for any future day from the calendar and known patterns alone. Revenue lags, order counts and web traffic
do not exist for the forecast period, so they are excluded from the start (<a href="#features/excluded">Feature Engineering page</a>).</li>
<li><b>The two columns must be consistent:</b> COGS and Revenue are tied through the COGS/Revenue ratio so that the forecast margin stays plausible (<a href="#models/cogs">details</a>).</li></ul>""")
    mdef = pd.DataFrame([
        {"Metric": "<b>nRMSE</b>", "Formula": "RMSE / mean actual of the fold", "Used for": "<b>Model selection criterion</b>: comparable between folds with different revenue levels"},
        {"Metric": "RMSE", "Formula": "√ mean (forecast − actual)²", "Used for": "Error in currency units; heavily penalises days with large errors (start/end-of-month peaks)"},
        {"Metric": "MAE", "Formula": "mean |forecast − actual|", "Used for": "Typical error of one day, less sensitive to outliers than RMSE"},
        {"Metric": "MAPE", "Formula": "mean |error| / actual × 100", "Used for": "Relative daily error; inflates low-revenue days"},
        {"Metric": "WAPE", "Formula": "Σ|error| / Σ actual × 100", "Used for": "Revenue-weighted relative error"},
        {"Metric": "Monthly WAPE", "Formula": "WAPE computed on monthly totals", "Used for": "Accuracy at planning level (daily noise cancels out)"},
        {"Metric": "Bias%", "Formula": "Σ(forecast − actual) / Σ actual × 100", "Used for": "Systematic offset: positive = over-forecast, negative = under-forecast"},
        {"Metric": "R²", "Formula": "1 − Σ error² / Σ(actual − mean)²", "Used for": "Share of daily variation explained"},
    ])
    B["metrics"] = table_html(mdef) + note(
        "<b>The official competition metric has not been confirmed.</b> The pipeline selects models by nRMSE (equivalent to RMSE after per-fold normalisation) and reports all the other metrics "
        "so that the choice can be revisited quickly if the criterion differs (<a href='#limitations'>Limitations &amp; Notes page</a>).", warn=True)

    # ---------------------------------------------------------------- page 4: strategy
    lvR = levels[(levels.target == "Revenue") & (levels.kind == "history")].set_index("year").level
    roll = sales.Revenue.rolling(28, center=True, min_periods=14).mean()
    fa = make_subplots(rows=1, cols=2, shared_xaxes=True, horizontal_spacing=0.09,
                       subplot_titles=("Revenue (28-day moving average), VND/day", "After dividing by the year's base level (1.0 = base level)"))
    seen = set()
    for yr in range(2013, 2023):
        s = roll[roll.index.year == yr]
        name, col = ("Odd year", ORANGE) if yr % 2 else ("Even year", BLUE)
        for j, v in enumerate([s.values, s.values / lvR[yr]], 1):
            fa.add_trace(go.Scatter(x=s.index.dayofyear, y=v, mode="lines", line=dict(color=col, width=1.6), opacity=0.75, name=name, legendgroup=name,
                                    showlegend=(name not in seen and j == 1), text=[str(yr)] * len(s),
                                    hovertemplate="%{text} · day %{x}: " + ("%{y:,.0f}" if j == 1 else "×%{y:.2f}") + "<extra></extra>"), 1, j)
        seen.add(name)
    layout(fa, "", 400)
    fa.update_layout(margin=dict(t=70), hovermode="closest", legend=dict(y=1.1))
    fa.update_annotations(font=dict(size=13, color="#191919"))
    fa.update_xaxes(title_text="Day of year")
    spread_raw = roll.groupby(roll.index.year).mean().loc[2013:2022]
    B["core_idea"] = ('<div class="formula">ŷ(day t) = L̂(year of t) × s(t)<small>L̂ = yearly base level (extrapolated) · s(t) = within-year shape index, learned from known-in-advance variables</small></div>'
                   + fig_html(fa)
                   + f"""<ul><li><b>Left:</b> each line is one year (2013–2022). Revenue levels differ between years by a factor of up to {spread_raw.max() / spread_raw.min():.1f}
(the 2019 break), so a model trained directly on raw values has to learn both the level and the shape.</li>
<li><b>Right:</b> after dividing each year by its own base level, the lines overlap and only split by <b>even / odd year</b> (different promo calendars).
The within-year shape is stable → a model can learn it; the base level changes erratically → it must be extrapolated separately and cautiously.</li>
<li>The <b>base level</b> is estimated with a log-linear regression with year effects (seasonality and promotions removed); for future years “last year's level” is used
— the winner among 4 extrapolation methods (<a href="#models/base-level">comparison</a>).</li>
<li><b>COGS</b> is not forecast independently but through the COGS/Revenue ratio, because this ratio depends almost only on the promo calendar (<a href="#models/cogs">comparison of the two methods</a>).</li></ul>""")

    fam_def = [
        ("Benchmark", ["naive_1y", "naive_2y", "ma_index"], "The minimum bar to beat: repeat last year, or the latest level × a seasonal index."),
        ("Classical time series", ["ets_monthly", "sarimax", "prophet"], "Checks whether standard statistical models are good enough at a 548-day range."),
        ("Direct ML", ["lgb_direct"], "Boosted trees trained directly on log(revenue) — the control for the level-split idea."),
        ("Hybrid base level × shape", HYBRID_FAMILIES, "The main idea: extrapolate the base level separately, let the model learn only the normalised shape."),
        ("Ensemble", ["ens_top3", "ens_top3_w", "ens_hybrid"], "Average of the best hybrids, to depend less on a single algorithm."),
    ]
    rows = []
    for fam, ks, why in fam_def:
        ks = [k for k in ks if k in wR.index]
        if not ks:
            continue
        b = wR.loc[ks, "CV"].idxmin()
        rows.append({"Group": f"<b>{fam}</b>", "Models": len(ks), "Role": why, "Best in group": lab(b), "nRMSE CV": wR.loc[b, "CV"], "nRMSE holdout": wR.loc[b, "HOLDOUT"]})
    fam_t = pd.DataFrame(rows)
    B["model_groups"] = ("<p>Five groups of models are run on the same folds, with the same features and the same metrics, so that the final choice rests on evidence rather than on preconceptions about algorithms.</p>"
                     + table_html(fam_t, {"Models": ".0f", "nRMSE CV": ".3f", "nRMSE holdout": ".3f"}, highlight=int(fam_t["nRMSE CV"].idxmin()))
                     + '<p>Configuration of each model and detailed results: <a href="#models">Models &amp; Results page</a>.</p>')
    B["workflow"] = """<div class="flow">
<div class="step"><b>Data Quality</b><span><code>01b_quality.py</code> — completeness, duplicates, valid ranges, foreign keys, date order, outliers.</span></div>
<div class="step"><b>EDA</b><span><code>01_eda.py</code> — data reconciliation, seasonality, promotions, Tet, the 2019 break.</span></div>
<div class="step"><b>Known-in-advance features</b><span><code>common.py</code> — calendar, position in month, promo calendar projected into the future.</span></div>
<div class="step"><b>Rolling-origin backtest</b><span><code>02_backtest.py</code> — 5 forecast origins × 548 days, every model, LightGBM tuning.</span></div>
<div class="step"><b>Model selection</b><span>Mean nRMSE over the CV folds; the holdout is for evaluation only.</span></div>
<div class="step"><b>Retraining &amp; forecast</b><span><code>03_final_forecast.py</code> — all data up to 2022-12-31 → <code>submission.csv</code>, SHAP.</span></div>
<div class="step"><b>Report</b><span><code>04_report.py</code> — combines the quality checks, the EDA and the model results into this file.</span></div>
</div>"""

    # ---------------------------------------------------------------- page 5: data split
    ft = go.Figure()
    shown = set()
    t0 = sales.index[0]
    for f in FOLD_ORDER:
        o = pd.Timestamp(sel["folds"][f])
        a = preds("Revenue", f)
        span_bar(ft, f, t0, o, BLUE, "Training", shown, f"{f} · training {t0.date()} → {o.date()} ({(o - t0).days + 1:,} days)")
        name, col = {"F3": ("Forecast — 2019 break fold (reported only)", YELLOW), "HOLDOUT": ("Holdout (final evaluation)", GREEN)}.get(f, ("Forecast — CV fold (model selection)", ORANGE))
        span_bar(ft, f, a.index[0], a.index[-1], col, name, shown, f"{f} · forecast {a.index[0].date()} → {a.index[-1].date()} ({len(a)} days)")
    span_bar(ft, "Final model", t0, TRAIN_END, BLUE, "Training", shown, f"Final model · training {t0.date()} → {TRAIN_END.date()} ({len(sales):,} days)")
    span_bar(ft, "Final model", TEST_START, TEST_END, GREY, "Test (no labels)", shown, f"Test · {TEST_START.date()} → {TEST_END.date()} ({HORIZON} days, no labels)")
    layout(ft, "Each row is one training run → 548-day forecast", 380)
    ft.update_layout(barmode="overlay", hovermode="closest", bargap=0.45, margin=dict(l=110, b=120), legend=dict(yanchor="top", y=-0.3, xanchor="left", x=0))
    ft.update_xaxes(type="date", showgrid=True, gridcolor="#e7e7e7")
    ft.update_yaxes(categoryorder="array", categoryarray=(FOLD_ORDER + ["Final model"])[::-1], showgrid=False)
    hold_idx = preds("Revenue", "HOLDOUT").index
    B["split_diagram"] = tiles([
        ("Labelled data", f"{len(sales):,} days", f"{t0.date()} → {TRAIN_END.date()}"),
        ("Model selection folds", f"{len(cv)} folds", ", ".join(cv) + " — 548 days each"),
        ("Holdout", f"{len(hold_idx)} days", f"{hold_idx[0].date()} → {hold_idx[-1].date()}"),
        ("Test", f"{HORIZON} days", f"{TEST_START.date()} → {TEST_END.date()} · no labels"),
    ]) + fig_html(ft) + """<ul><li><b>Why not split at random?</b> Time series are autocorrelated; a random split lets the model “see the future” and reports artificially low errors.</li>
<li><b>Why is every fold exactly 548 days long?</b> Error grows with the forecast range because the base level drifts. Evaluating on a shorter range would be optimistic compared with the real problem.</li>
<li><b>Expanding window:</b> each fold trains on the entire history up to its forecast origin, the same way the final model is trained.</li></ul>"""
    B["leakage"] = """<ul>
<li><b>The future promo calendar</b> in each fold is <i>projected</i> from the years before the forecast origin (using the yearly recurrence and the even/odd-year rule); the actual calendar of the test period is not used.</li>
<li><b>The base level</b> is estimated only from the fold's training data; the level for the forecast period is an extrapolated value.</li>
<li><b>Hyperparameter tuning</b> (LightGBM grid, base level extrapolation method, ensemble members) uses the CV folds only.</li>
<li><b>No lag features</b> and no concurrent variables (orders, traffic, inventory) — this removes the most common source of leakage in forecasting problems.</li>
<li><b>Scaling and correction factors</b> (smearing, MLP input standardisation) are all computed on the fold's training set.</li>
<li><b>The final model</b> keeps the selected configuration, is retrained on all data up to 2022-12-31 (including the holdout period) and then forecasts the test set.</li></ul>""" + note(
        "<b>In one respect the holdout is no longer fully “blind”:</b> the rule “choose the ensemble if it is within "
        f"{sel['ens_tol'] * 100:.0f}% of the best single model” was set after the holdout results had been seen (<a href='#models/leaderboard'>details</a>). "
        "Every other choice was made before the holdout was opened.", warn=True)

    # ---------------------------------------------------------------- page 6: feature engineering
    calc = {
        "odd_year": "year % 2", "month": "1–12", "day": "1–31", "dow": "0 = Monday … 6 = Sunday", "doy": "1–366", "weekofyear": "ISO week 1–53",
        "days_in_month": "28–31", "days_to_month_end": "days in month − day",
        "month_edge": "−(days left) if ≤ 6 days are left; otherwise min(day, 8)", "month_pos": "(day − 1) / (days in month − 1)",
        "tet_delta": "signed number of days to the nearest Tet, clipped at ±30 (negative = before Tet)", "tet_week": "1 if within 7 days of Tet",
        "is_holiday": "1 on Jan 1, Apr 30, May 1, Sep 2", "is_double_day": "1 if month = day (1.1, 2.2 … 12.12)",
        "promo_discount_pct": "largest % discount among the active percentage programs", "promo_n_active": "number of programs active on the day",
    }
    ig = imp.set_index("feature")
    pk = list(PROMO_KEYS.values())
    rows = []
    for f in TREE_FEATURES:
        if f in calc:
            rows.append({"Group": ig.group.get(f, ""), "Feature": f"<code>{f}</code>", "Meaning": FEATURE_LABELS.get(f, f), "Calculation": calc[f], "Mean |SHAP|": ig.shap_train.get(f, np.nan)})
    for suf, mean, how in [("", "Program is active", "0/1"), ("_day", "Which day of the promo it is", "days since the promo started; −1 if not active"),
                           ("_left", "Days left until the promo ends", "days until the end date; −1 if not active")]:
        fs = [f"promo_{k}{suf}" for k in pk]
        rows.append({"Group": "Promotions", "Feature": f"<code>promo_{{program}}{suf}</code> × {len(fs)}", "Meaning": mean + " (one feature per program)", "Calculation": how,
                     "Mean |SHAP|": float(ig.shap_train.reindex(fs).sum())})
    ftab = pd.DataFrame(rows)
    gorder = list(dict.fromkeys(imp.sort_values("group_shap_forecast", ascending=False).group))
    ftab["_g"] = ftab["Group"].map(lambda g: gorder.index(g) if g in gorder else 99)
    ftab = ftab.sort_values(["_g", "Mean |SHAP|"], ascending=[True, False]).drop(columns="_g").reset_index(drop=True)
    B["fe_tiles"] = tiles([
        ("Features for tree models", f"{len(TREE_FEATURES)}", "raw values, no one-hot encoding"),
        ("Linear design columns", f"{LD.shape[1]}", "Fourier + dummies, for Ridge / MLP / Prophet / SARIMAX"),
        ("Lag features", "0", "not available at a 548-day range"),
        ("Promotion programs", f"{len(pk)}", f"{int(P.projected.sum())} promos projected for 2023–2024"),
    ]) + """<p>There is a single principle: <b>every feature must be computable for 2024-07-01 from information available on 2022-12-31</b>. All features are therefore functions of
the date and of the promo calendar (which repeats every year and can be projected into the future).</p>"""
    B["fe_list"] = ("<p>The Mean |SHAP| column is the feature's mean absolute contribution in the LightGBM member (unit: shape index; 0.10 ≈ shifts the forecast by 10% of the base level). "
                    "The per-program promotion features are merged into three template rows, where |SHAP| is the sum over 6 features.</p>"
                    + table_html(ftab, {"Mean |SHAP|": ".3f"})
                    + '<p>Full importance analysis (permutation, gain, by group): <a href="#explainability">Model Explainability page</a>.</p>')

    pref = [("fy_", "Annual Fourier (sin/cos, order 6)", "Smooth within-year seasonality"), ("m_", "Month dummies", "Jumps between months that Fourier cannot capture"),
            ("edge_", "Position dummies around the month boundary", "End-of-month / start-of-month peaks"), ("dow_", "Day-of-week dummies", "Weekly cycle"),
            ("promo_", "Promotions: active / first 3 days / last 3 days", "Shape of revenue within the promo"),
            ("odd_m_", "Odd year × month interaction", "Seasonal differences between even and odd years")]
    rows, used = [], set()
    for p_, name, why in pref:
        cols = [c for c in DM.columns if c.startswith(p_) and c not in used]
        used.update(cols)
        rows.append({"Block": name, "Prefix": f"<code>{p_}*</code>", "Columns (full)": len(cols), "Columns (linear models)": sum(c in LD.columns for c in cols), "Effect captured": why})
    rest = [c for c in DM.columns if c not in used]
    rows.append({"Block": "Tet and holidays", "Prefix": ", ".join(f"<code>{c}</code>" for c in rest), "Columns (full)": len(rest),
                 "Columns (linear models)": sum(c in LD.columns for c in rest), "Effect captured": "Tet week, the 3 weeks before Tet, fixed holidays, double days"})
    extra = [c for c in LD.columns if c not in DM.columns]
    if extra:
        rows.append({"Block": "Added for linear models", "Prefix": ", ".join(f"<code>{c}</code>" for c in extra), "Columns (full)": 0,
                     "Columns (linear models)": len(extra), "Effect captured": "Linear trend from the start to the end of the month"})
    dtab = pd.DataFrame(rows)
    dtab.loc[len(dtab)] = {"Block": "<b>Total</b>", "Prefix": "", "Columns (full)": DM.shape[1], "Columns (linear models)": LD.shape[1], "Effect captured": ""}
    B["fe_linear"] = ("<p>Tree models find thresholds and interactions on their own, so they receive raw features. Linear models (the base level model, Ridge, MLP, Prophet, SARIMAX) need the effects "
                         "expanded into columns beforehand:</p>"
                         + table_html(dtab, {"Columns (full)": ".0f", "Columns (linear models)": ".0f"}, highlight=len(dtab) - 1)
                         + "<p>The version used for linear models drops the odd year × month interaction block (it easily fits noise with ~10 years of data); odd-year differences enter through the flags of the "
                           "two programs that only run in odd years (Urban Blowout, Rural Special).</p>")

    fp = go.Figure()
    shown = set()
    for r in P.sort_values("start_date").itertuples():
        name, col = ("Projected for 2023–2024", ORANGE) if r.projected else ("Actual calendar", BLUE)
        disc = f"{r.discount_value:g}%" if r.promo_type == "percentage" else f"{r.discount_value:g} (fixed)"
        span_bar(fp, r.stem, r.start_date, r.end_date, col, name, shown,
                 f"{r.promo_name}<br>{r.start_date.date()} → {r.end_date.date()} ({(r.end_date - r.start_date).days + 1} days) · discount {disc}")
    layout(fp, "Promo calendar: history and projection into the future", 360)
    fp.update_layout(barmode="overlay", hovermode="closest", bargap=0.4, margin=dict(l=120))
    fp.update_xaxes(type="date", showgrid=True, gridcolor="#e7e7e7")
    fp.update_yaxes(categoryorder="array", categoryarray=list(PROMO_KEYS)[::-1], showgrid=False)
    pj = P[P.projected].sort_values("start_date")
    pj_t = pd.DataFrame({"Promo (projected)": pj.promo_name.values, "Start": pj.start_date.dt.date.values, "End": pj.end_date.dt.date.values,
                         "Days": ((pj.end_date - pj.start_date).dt.days + 1).values,
                         "Discount": [f"{v:g}%" if t == "percentage" else f"{v:g} (fixed)" for v, t in zip(pj.discount_value, pj.promo_type)]})
    B["fe_promo"] = ("<p>Promotion data only goes up to 2022. Six programs recur on almost exactly the same dates every year (two of them only in odd years), so the 2023–2024 calendar is rebuilt "
                  "from that pattern. In the backtest, the projection only uses the years before the forecast origin.</p>"
                  + fig_html(fp) + table_html(pj_t, {"Days": ".0f"})
                  + note("This is an <b>assumption</b>, not a fact: if the actual 2023–2024 calendar differs (shifted dates, dropped programs), the forecast around those promos will be off. "
                         "Once the actual calendar is available, just replace the promotions table and rerun the forecast step.", warn=True))

    dts = [d for d in pd.to_datetime(["2023-01-01", "2023-01-22", "2023-03-31", "2023-06-30", "2023-11-11", "2024-07-01"]) if d in FEAT.index]
    show = ["odd_year", "month", "day", "dow", "doy", "days_to_month_end", "month_edge", "month_pos", "tet_delta", "tet_week", "is_holiday", "is_double_day",
            "promo_n_active", "promo_discount_pct", "promo_spring", "promo_spring_day", "promo_spring_left", "promo_midyear", "promo_midyear_day", "promo_midyear_left"]
    show = [c for c in show if c in FEAT.columns]
    smp = FEAT.loc[dts, show].T
    smp.columns = [d.strftime("%Y-%m-%d") for d in dts]
    smp = smp.map(lambda v: f"{float(v):.3g}")
    smp.insert(0, "Meaning", [FEATURE_LABELS.get(c, c) for c in smp.index])
    smp.insert(0, "Feature", [f"<code>{c}</code>" for c in smp.index])
    B["fe_examples"] = ("<p>Feature values for a few days in the forecast period (first day, Tet 2023, month end during the Spring Sale, month end during the Mid-Year Sale, the 11.11 double day, last day):</p>"
                    + table_html(smp.reset_index(drop=True)))
    B["fe_target"] = """<div class="formula">log y(t) = a(year) + x(t)·β + ε &nbsp;→&nbsp; L(year) = exp(a(year)) &nbsp;→&nbsp; r(t) = y(t) / L(year)<small>The shape model learns r(t); forecast = r̂(t) × L̂(future year)</small></div>
<ul><li><b>Base level model:</b> log-linear regression with free year effects and a ridge-penalised seasonal part (α = 3). The year effect is the base level with seasonality and promotions removed.</li>
<li><b>Target of the shape model:</b> r(t) = daily revenue / the year's base level. This series is stationary across years, so the trees do not need to extrapolate beyond the range they have seen.</li>
<li><b>Correction when converting from log back to the original scale:</b> Duan's smearing factor (the mean of the exponentiated residuals), so that the forecast is not biased downwards.</li>
<li><b>COGS:</b> the third target is the COGS/Revenue ratio, which goes through the same pipeline; COGS = forecast Revenue × forecast ratio.</li>
<li><b>Bottom-up by category:</b> each product category has its own base level and shape model, and the forecasts are summed.</li></ul>"""
    B["fe_excluded"] = table_html(pd.DataFrame([
        {"Feature": "Lags and moving averages of Revenue / COGS", "Reason for exclusion": "At a range of 2–548 days there are no actual values to compute them from; recursive forecasting would accumulate error"},
        {"Feature": "Web traffic, order count, average order value", "Reason for exclusion": "Concurrent variables, not known in advance for the forecast period; the EDA shows they do not lead revenue"},
        {"Feature": "Inventory, stockouts, shipping, returns", "Reason for exclusion": "No future values; weak monthly correlation with revenue"},
        {"Feature": "<code>year</code> in the hybrid models", "Reason for exclusion": "The year is already absorbed into the base level; giving it to the trees would make them memorise individual years and fail to extrapolate"},
        {"Feature": "Discount value of fixed-amount programs", "Reason for exclusion": "Different unit from % discounts; the effect is already captured by the program's own flag"},
    ]))

    # ---------------------------------------------------------------- page 7: catalogue + per-model detail
    lp = sel["lgb_params"]
    lgb_cfg = f"{lp['n_estimators']} trees, lr {lp['learning_rate']}, {lp['num_leaves']} leaves, min_child {lp['min_child_samples']}, subsample 0.8, colsample 0.8"
    cat_def = [
        ("Benchmark", "naive_1y", "Takes the value of the same day last year (going further back if not available).", "—"),
        ("Benchmark", "naive_2y", "Same day 2 years earlier (same even/odd year parity).", "—"),
        ("Benchmark", "ma_index", "Mean of the last 365 days × a seasonal index by (month, day).", "Index = y / centred 365-day moving average"),
        ("Time series", "ets_monthly", "Holt-Winters on monthly totals, then allocated to days with a month position × weekday index.", "Damped additive trend, multiplicative seasonality, period 12"),
        ("Time series", "sarimax", "Regression of log y on the seasonal design matrix with ARIMA errors.", "ARIMA(1,1,1), at most 40 iterations"),
        ("Time series", "prophet", "Piecewise linear trend × multiplicative seasonality, with promotion and month position regressors.", "Yearly seasonality of order 10, weekly; changepoint_range 0.9"),
        ("Direct ML", "lgb_direct", "LightGBM learns log y directly from calendar features + the year.", lgb_cfg),
        ("Hybrid", "ridge", "Shape = the seasonal part of the log-linear base level model itself.", "Ridge α = 3 on the seasonal part"),
        ("Hybrid", "lgb", "LightGBM learns the shape index y / base level.", lgb_cfg),
        ("Hybrid", "lgb_w", "As above, with sample weights that decay with the age of the data.", "Half-life of 3 years"),
        ("Hybrid", "xgb", "XGBoost learns the shape index.", "600 trees, lr 0.03, depth 5, subsample 0.8, colsample 0.8, min_child_weight 5"),
        ("Hybrid", "cat", "CatBoost learns the shape index.", "800 iterations, lr 0.05, depth 6"),
        ("Hybrid", "mlp", "A small neural network learns log(y / base level) on the standardised design matrix.", "64-32-1, ReLU, AdamW, 500 epochs, mean of 5 seeds"),
        ("Hybrid", "lgb_cat", "One base level + one LightGBM shape model per product category; the forecasts are summed.", lgb_cfg),
        ("Ensemble", "ens_top3", "Simple mean of the 3 hybrids with the best CV.", "Members: " + ", ".join(R["top3"])),
        ("Ensemble", "ens_top3_w", "As above, with weights inversely proportional to the CV error.", "Weights: " + ", ".join(f"{k} {v:.2f}" for k, v in R["top3_weights"].items()) if isinstance(R.get("top3_weights"), dict) else "Weights 1/CV error"),
        ("Ensemble", "ens_hybrid", "Mean of all hybrid models.", f"{len(HYBRID_FAMILIES)} members"),
    ]
    ct = pd.DataFrame([{"Group": g, "Model": f"<b>{lab(k)}</b>", "How it works": how, "Configuration": cfg,
                        "nRMSE CV": wR.loc[k, "CV"] if k in wR.index else np.nan} for g, k, how, cfg in cat_def])
    fin_i = [k for _, k, _, _ in cat_def].index(R["final"])
    B["catalogue"] = (f"<p>{len(cat_def)} models in 5 groups. All hybrid models share the base level model and the extrapolation method “{LEVEL_LABELS.get(R['best_level'], R['best_level'])}”; "
                    "they differ only in how they learn the within-year shape. The highlighted row is the selected model.</p>"
                    + table_html(ct, {"nRMSE CV": ".3f"}, highlight=fin_i))

    trn = met[(met.target == "Revenue") & (met.split == "train") & met.fold.isin(cv)]
    trn = trn[trn.level.isna() | (trn.level == R["best_level"])].groupby("model")[["nRMSE", "MAPE", "R2"]].mean()
    tcv = test_rows("Revenue")
    tcv = tcv[tcv.fold.isin(cv)].groupby("model")[["nRMSE", "MAPE", "R2"]].mean()
    tho = test_rows("Revenue")
    tho = tho[tho.fold == "HOLDOUT"].set_index("model")
    rows = []
    for k in wR.index:
        has = k in trn.index
        rows.append({"Model": f'<span style="white-space:nowrap">{lab(k)}</span>',
                     "Train nRMSE": trn.nRMSE[k] if has else np.nan, "Train MAPE %": trn.MAPE[k] if has else np.nan, "Train R²": trn.R2[k] if has else np.nan,
                     "CV nRMSE": tcv.nRMSE[k], "CV MAPE %": tcv.MAPE[k], "CV R²": tcv.R2[k],
                     "CV / Train": tcv.nRMSE[k] / trn.nRMSE[k] if has else np.nan,
                     "Holdout nRMSE": tho.nRMSE[k], "Holdout MAPE %": tho.MAPE[k], "Holdout Bias%": tho["Bias%"][k]})
    det = pd.DataFrame(rows)
    fd = go.Figure()
    Hs = H.rolling(7, center=True, min_periods=1).mean()
    fd.add_trace(go.Scatter(x=H.index, y=Hs.actual, name="Actual", line=dict(color=GREY, width=2), hovertemplate="%{y:,.0f}"))
    opts = []
    for k in wR.index:
        col = f"{k}|{R['best_level']}" if k in HYBRID_FAMILIES else k
        if col in H.columns:
            opts.append(k)
            fd.add_trace(go.Scatter(x=H.index, y=Hs[col], name=lab(k), line=dict(color=BLUE, width=2), visible=(k == R["final"]), hovertemplate="%{y:,.0f}"))
    buttons = [dict(label=f"{lab(k)} — nRMSE {wR.loc[k, 'HOLDOUT']:.3f}", method="update",
                    args=[{"visible": [True] + [j == i for j in range(len(opts))]}]) for i, k in enumerate(opts)]
    layout(fd, "", 420, ytitle="VND / day (7-day moving average)")
    fd.update_layout(margin=dict(t=74), legend=dict(y=1.0),
                     updatemenus=[dict(type="dropdown", buttons=buttons, active=opts.index(R["final"]), x=0, xanchor="left", y=1.22, yanchor="top",
                                       bgcolor="#ffffff", bordercolor="#c2c2c2", font=dict(color="#191919", size=12.5))])
    B["details"] = ("<p><b>Train</b> = in-sample error (mean over the CV folds); <b>CV</b> = error over the 548 days ahead, mean of " + ", ".join(cv)
                    + "; the larger <b>CV / Train</b> is, the more the model overfits or depends on an already known base level. Ensembles have no train error of their own.</p>"
                    + table_html(det, {"Train nRMSE": ".3f", "Train MAPE %": ".1f", "Train R²": ".3f", "CV nRMSE": ".3f", "CV MAPE %": ".1f", "CV R²": ".3f",
                                       "CV / Train": ".2f", "Holdout nRMSE": ".3f", "Holdout MAPE %": ".1f", "Holdout Bias%": "+.1f"},
                                 highlight=list(wR.index).index(R["final"]))
                    + "<h3>View each model on the holdout</h3><p>Pick a model from the list to compare it with the actuals (7-day moving average, "
                    + f"{H.index[0].date()} → {H.index[-1].date()}).</p>" + fig_html(fd))

    # ---------------------------------------------------------------- page 9: final recipe + member agreement
    RT = sel["targets"]["Ratio"]
    recipe = pd.DataFrame([
        {"Component": "<b>Revenue</b>", "Choice": lab(R["final"]), "Details": "Arithmetic mean of: " + "; ".join(lab(m) for m in R["top3"])},
        {"Component": "2023–2024 base level", "Choice": LEVEL_LABELS.get(R["best_level"], R["best_level"]),
         "Details": f"Kept at the estimated 2022 level: {float(lv[(lv.kind == 'forecast')].level.iloc[0]):,.0f} VND/day (seasonality and promotions removed)"},
        {"Component": "LightGBM", "Choice": f"Configuration “{sel['lgb_config']}”", "Details": lgb_cfg},
        {"Component": "<b>COGS</b>", "Choice": "Forecast Revenue × forecast COGS/Revenue ratio",
         "Details": f"Ratio: {lab(RT['final'])} ({', '.join(RT['top3'])}); nRMSE CV {sel['cogs']['via_ratio_cv']:.4f} versus {sel['cogs']['direct_cv']:.4f} when forecast directly"},
        {"Component": "Training data", "Choice": f"{sales.index[0].date()} → {TRAIN_END.date()}", "Details": f"{len(sales):,} days, including the holdout period"},
        {"Component": "Uncertainty band", "Choice": "Empirical 80%", "Details": "10%–90% quantiles of daily (actual / forecast) over the CV folds and the holdout"},
        {"Component": "Output", "Choice": "<code>submission/submission.csv</code>", "Details": f"{len(fc)} rows: Date, Revenue, COGS"},
    ])
    B["recipe"] = table_html(recipe) + f"""<p>The model was selected by mean nRMSE over {", ".join(cv)} (<a href="#models/leaderboard">leaderboard</a>);
the holdout confirms it with nRMSE {hR.nRMSE:.3f} and MAPE {hR.MAPE:.1f}% (<a href="#models/holdout">diagnostics</a>).</p>"""
    mem = [m for m in R["top3"] if f"Revenue__{m}" in fc.columns]
    fm_ = go.Figure()
    for m, col in zip(mem, [ORANGE, GREEN, YELLOW]):
        fm_.add_trace(go.Scatter(x=fc.index, y=fc[f"Revenue__{m}"].rolling(7, center=True, min_periods=1).mean(), name=lab(m), line=dict(color=col, width=1.5), hovertemplate="%{y:,.0f}"))
    fm_.add_trace(go.Scatter(x=fc.index, y=fc.Revenue.rolling(7, center=True, min_periods=1).mean(), name="Ensemble (final forecast)", line=dict(color=BLUE, width=2.5), hovertemplate="%{y:,.0f}"))
    layout(fm_, "Forecasts of each member and of the ensemble (7-day moving average)", 400, ytitle="VND / day")
    mm = fc[[f"Revenue__{m}" for m in mem]]
    sp = (mm.max(axis=1) - mm.min(axis=1)) / fc.Revenue * 100
    B["members"] = fig_html(fm_) + f"""<ul><li>The three members learn the same structure: the gap between the highest and lowest member has a median of {sp.median():.1f}% of the daily forecast
(90% quantile: {sp.quantile(0.9):.1f}%). The largest disagreements are on the start/end-of-month peak days and at the boundaries of promos.</li>
<li>This agreement is <b>not</b> a measure of certainty: all three share one extrapolated base level, so if the base level is wrong, all three are wrong together
(<a href="#limitations">Limitations &amp; Notes page</a>).</li></ul>"""

    # ================================================================ assemble
    cards = [("problem", "Problem Statement", "What is forecast, outputs, metrics"), ("quality", "Data &amp; Quality", "Data sources, reconciliation, quality checks"),
             ("eda", "Exploratory Data Analysis", "Seasonality, promotions, Tet, the 2019 break"),
             ("strategy", "Modelling Strategy", "From EDA findings to the hybrid design"), ("data-split", "Data Split", "Train, CV folds, holdout, test"),
             ("features", "Feature Engineering", f"{len(TREE_FEATURES)} known-in-advance features"), ("models", "Models &amp; Results", f"{len(cat_def)} models, train – CV – holdout"),
             ("explainability", "Model Explainability", "SHAP, permutation, decomposition"), ("forecast", "Final Model &amp; Forecast", "Final recipe, 548-day forecast"),
             ("limitations", "Limitations &amp; Notes", "Assumptions and points to note")]
    road = '<div class="cards">' + "".join(f'<a class="pcard" href="#{i}"><b>{t}</b><span>{d}</span></a>' for i, t, d in cards) + "</div>"

    pages = [
        dict(id="summary", nav="Executive Summary", title="Executive Summary",
             lead="Main results of the whole pipeline that forecasts daily Revenue and COGS for the next 548 days.",
             sections=[("results", "Main Results", B["summary"]), ("contents", "Report Contents", road)]),
        dict(id="problem", nav="Problem Statement", title="What Is the Problem?",
             lead="What is forecast, for which period, under which constraints, and how accuracy is measured.",
             sections=[("overview", "Problem Overview", E["problem"]), ("outputs", "Outputs and Constraints", B["outputs"]), ("metrics", "Evaluation Metrics", B["metrics"])]),
        dict(id="quality", nav="Data & Quality", title="Input Data and Data Quality",
             lead="The 13 input files, how they reconcile with the target, and the quality checks run before any modelling.",
             sections=[("data", "Input Data", E["data"]), ("quality-summary", "Quality Summary", Q["summary"]),
                       ("completeness", "Completeness &amp; Uniqueness", Q["completeness"]), ("checks", "Quality Checks", Q["checks"]),
                       ("reconciliation", "Reconciliation with the Target", E["recon"]), ("outliers", "Outliers in Revenue", Q["outliers"]),
                       ("verdict", "Verdict", Q["verdict"])]),
        dict(id="eda", nav="Exploratory Data Analysis", title="Exploratory Data Analysis",
             lead="The revenue and cost patterns (trend, seasonality, promotions, Tet, the 2019 break) that determine the model design.",
             sections=[("series", "Revenue &amp; COGS Series", E["series"]),
                       ("seasonality", "Seasonality", E["season"]), ("promotions", "Promotions", E["promo"]), ("tet", "Tet &amp; Holidays", E["tet"]),
                       ("cogs", "COGS &amp; Margin", E["cogs"]), ("correlation", "Correlation", E["corr"]), ("break", "The 2019 Break", E["break"]),
                       ("operations", "Operational Data", E["ops"])]),
        dict(id="strategy", nav="Modelling Strategy", title="Modelling Strategy after the EDA",
             lead="Each EDA finding leads to a design decision; the result is a hybrid base level × shape model.",
             sections=[("from-eda", "From Findings to Decisions", E["conc"]), ("core-idea", "Core Idea: Separate Base Level and Shape", B["core_idea"]),
                       ("model-groups", "Model Groups Tested", B["model_groups"]), ("workflow", "Workflow", B["workflow"])]),
        dict(id="data-split", nav="Data Split", title="Data Split: Training – Hold-out – Testing",
             lead="The rolling-origin backtest reproduces the real problem: train up to an origin date, then forecast 548 days in one go.",
             sections=[("diagram", "Data Split Diagram", B["split_diagram"]), ("folds", "Fold Details", B["folds"]), ("leakage", "Preventing Data Leakage", B["leakage"])]),
        dict(id="features", nav="Feature Engineering", title="Feature Engineering",
             lead="All features are known in advance: calendar, position in month, Tet, and the promo calendar projected into the future.",
             sections=[("principle", "Principle", B["fe_tiles"]), ("list", "Feature List", B["fe_list"]), ("linear-design", "Linear Design Matrix", B["fe_linear"]),
                       ("promo-calendar", "Promo Calendar Projection", B["fe_promo"]), ("examples", "Example Values", B["fe_examples"]), ("target", "Target Transformation", B["fe_target"]),
                       ("excluded", "Excluded Features", B["fe_excluded"])]),
        dict(id="models", nav="Models & Results", title="Models, Training Results and Hold-out Diagnostics",
             lead="Model catalogue, ranking by fold, train – CV – holdout results of each model, and error diagnostics of the selected model.",
             sections=[("catalogue", "Model Catalogue", B["catalogue"]), ("leaderboard", "Leaderboard", B["leaderboard"]), ("details", "Results per Model", B["details"]),
                       ("overfit", "Train – CV – Holdout", B["overfit"]), ("base-level", "Base Level &amp; Tuning", B["base_level"]),
                       ("holdout", "Holdout Diagnostics", B["holdout"]), ("cogs", "COGS Forecast", B["cogs"])]),
        dict(id="explainability", nav="Model Explainability", title="Feature Importance and Explainability",
             lead="Which features the model relies on, in which direction each one pushes the forecast, and how the forecast decomposes.",
             sections=[("importance", "Feature Importance", B["ex_imp"]), ("effects", "How Features Act", B["ex_dep"]),
                       ("decomposition", "Forecast Decomposition", B["ex_decomp"])]),
        dict(id="forecast", nav="Final Model & Forecast", title="Final Model and Future Forecast",
             lead=f"The final recipe, how far the members agree, and the forecast for {TEST_START.date()} → {TEST_END.date()}.",
             sections=[("recipe", "Final Recipe", B["recipe"]), ("members", "Ensemble Members", B["members"]),
                       ("results", "Forecast and Sanity Checks", B["forecast"])]),
        dict(id="limitations", nav="Limitations & Notes", title="Limitations and Points to Note",
             lead="The assumptions behind the figures in this report, and when they stop holding.",
             sections=[("", "", B["limitations"])]),
    ]
    html = paged("Revenue & COGS Forecast",
                 f"Pipeline report · forecast period {TEST_START.date()} → {TEST_END.date()} · trained on {sales.index[0].date()} → {sales.index[-1].date()}", pages)
    (REPORTS / "pipeline_report.html").write_text(html, encoding="utf-8")
    print("wrote", REPORTS / "pipeline_report.html", f"{len(html) / 1e6:.1f} MB,", len(pages), "pages")
    print("bias 2021H2 %.1f, 2022 %.1f" % (b21, b22))


if __name__ == "__main__":
    main()
