"""Step 4: the single pipeline report (problem, EDA, strategy, data split, features, models, explainability, forecast, limits).

Reads outputs/eda_sections.json (01_eda.py) and the artefacts of 02_backtest.py and 03_final_forecast.py,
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
    return f"{v / 1e6:,.2f} tr"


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

    # ---------------------------------------------------------------- 1. summary
    members = ", ".join(m.upper() if m != "lgb_cat" else "LightGBM theo danh mục" for m in R["top3"])
    gain_vs_naive = (1 - wR.loc[R["final"], "CV"] / wR.loc["naive_1y", "CV"]) * 100
    body = tiles([
        ("Mô hình cuối (Revenue)", "Ensemble top-3", f"Hybrid mức nền × ({members})"),
        ("nRMSE kiểm định chéo", f"{wR.loc[R['final'], 'CV']:.3f}", f"Naive năm trước: {wR.loc['naive_1y', 'CV']:.3f} (tốt hơn {gain_vs_naive:.0f}%)"),
        ("Holdout Revenue — RMSE", M(hR.RMSE), f"nRMSE {hR.nRMSE:.3f} · MAE {M(hR.MAE)}"),
        ("Holdout Revenue — MAPE", f"{hR.MAPE:.1f}%", f"WAPE theo tháng {hR.mWAPE:.1f}% · Bias {hR['Bias%']:+.1f}%"),
        ("Holdout COGS — RMSE", M(hC.RMSE), f"MAPE {hC.MAPE:.1f}% · nRMSE {hC.nRMSE:.3f}"),
        ("Dự báo 2023-01 → 2024-07", M(fc.Revenue.mean()) + "/ngày", f"Tổng {fc.Revenue.sum() / 1e9:,.2f} tỷ · COGS/Revenue {fc.COGS.sum() / fc.Revenue.sum():.3f}"),
    ])
    body += f"""<ul>
<li><b>Bài toán:</b> dự báo dài hạn 548 ngày (2023-01-01 → 2024-07-01) theo ngày cho <b>Revenue</b> và <b>COGS</b>. Ở tầm xa này chỉ dùng được
các biến <i>biết trước</i> (lịch, vị trí trong tháng, lịch khuyến mãi lặp lại, năm chẵn/lẻ); không dùng lag hay web traffic.</li>
<li><b>Cách tiếp cận thắng:</b> tách chuỗi thành <b>mức nền theo năm</b> × <b>hình dạng trong năm</b>. Mức nền được ngoại suy bằng “mức của năm gần nhất”;
hình dạng (mùa vụ, đầu/cuối tháng, thứ, khuyến mãi) do mô hình cây học trên dữ liệu đã chuẩn hoá về mức nền.</li>
<li><b>Độ chính xác:</b> sai số ngày còn lớn (MAPE ≈ {hR.MAPE:.0f}%) vì nhiễu ngày cao, nhưng tổng theo tháng lệch ≈ {hR.mWAPE:.0f}%.
So với naive “cùng ngày năm trước”, RMSE holdout giảm {(1 - hR.RMSE / naive_h.RMSE) * 100:.0f}%.</li>
<li><b>Rủi ro lớn nhất không nằm ở hình dạng mà ở mức nền:</b> khi mức nền gãy như năm 2019 (−39%), mọi mô hình dựa trên mức nền đều sai nặng
(fold F3: nRMSE ≈ {wR.loc[R['final'], 'F3']:.2f}). Dải 80% trong báo cáo <u>không</u> bao phủ kịch bản gãy cấu trúc.</li>
</ul>"""
    body += note("<b>Tập test không có nhãn.</b> File <code>sample_submission.csv</code> chỉ chứa giá trị giữ chỗ, nên “kiểm nghiệm trên test” ở đây là "
                 "kiểm tra hợp lý của dự báo (<a href='#du-bao/ket-qua'>trang Mô hình cuối &amp; dự báo</a>). Độ chính xác thật được ước lượng bằng holdout 548 ngày cuối và backtest cuốn chiếu.", warn=True)
    B["tomtat"] = body

    # ---------------------------------------------------------------- 2. validation design
    rows = []
    for f in FOLD_ORDER:
        o = pd.Timestamp(sel["folds"][f])
        a = preds("Revenue", f)
        role = {"F3": "Chỉ báo cáo — gốc dự báo nằm ngay trước cú gãy 2019", "HOLDOUT": "Đánh giá cuối — không dùng để chọn hay tinh chỉnh"}.get(f, "Chọn mô hình (CV)")
        rows.append({"Fold": f, "Train đến": o.date(), "Dự báo từ": a.index[0].date(), "đến": a.index[-1].date(),
                     "Số ngày": len(a), "Revenue TB/ngày": a.actual.mean(), "Vai trò": role})
    body = "<p>Mỗi fold mô phỏng đúng tình huống thật: huấn luyện đến ngày gốc, dự báo liền <b>548 ngày</b> phía sau, chỉ dùng thông tin có tại ngày gốc " \
           "(lịch khuyến mãi tương lai được <i>chiếu</i> từ các năm trước ngày gốc, không dùng lịch thật).</p>"
    body += table_html(pd.DataFrame(rows), {"Số ngày": ".0f", "Revenue TB/ngày": ",.0f"})
    body += f"""<ul><li><b>Tiêu chí chọn:</b> trung bình nRMSE (= RMSE / doanh thu trung bình) trên {", ".join(cv)}. Chuẩn hoá để các fold có mức doanh thu khác nhau đóng góp ngang nhau.</li>
<li><b>Chỉ số báo cáo:</b> RMSE, MAE, MAPE, WAPE, Bias% (= Σ(dự báo − thực tế) / Σ thực tế), R², và WAPE của tổng theo tháng.</li>
<li><b>Train</b> = sai số in-sample của chính fold đó, dùng để đo mức overfit (<a href="#mo-hinh/overfit">Train – CV – Holdout</a>).</li></ul>"""
    B["kiemdinh"] = body

    # ---------------------------------------------------------------- 3. leaderboard
    def board(w, final):
        t = w.reset_index()
        t.insert(0, "Mô hình", t.pop("model").map(lambda k: MODEL_LABELS.get(k, k)))
        hl = list(w.index).index(final)
        return table_html(t.rename(columns={"CV": "CV (F1,F2,F4)", "F3": "F3 (gãy)", "HOLDOUT": "Holdout"}),
                          {c: ".3f" for c in ["CV (F1,F2,F4)", "F1", "F2", "F3 (gãy)", "F4", "Holdout"]}, highlight=hl)

    d = wR.iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["CV"], y=[MODEL_LABELS.get(k, k) for k in d.index], mode="markers", name="CV (F1, F2, F4)",
                             marker=dict(size=11, color=BLUE), hovertemplate="%{x:.3f}"))
    fig.add_trace(go.Scatter(x=d["HOLDOUT"], y=[MODEL_LABELS.get(k, k) for k in d.index], mode="markers", name="Holdout",
                             marker=dict(size=11, color=ORANGE, symbol="diamond"), hovertemplate="%{x:.3f}"))
    layout(fig, "Revenue — nRMSE theo mô hình (thấp hơn = tốt hơn)", 560, xtitle="nRMSE")
    fig.update_layout(margin=dict(l=360), hovermode="y unified")
    fig.update_yaxes(showgrid=True)
    body = fig_html(fig)
    body += "<h3>Revenue — nRMSE theo fold</h3>" + board(wR, R["final"])
    hold = test_rows("Revenue")
    hold = hold[hold.fold == "HOLDOUT"].set_index("model").loc[wR.index, ["RMSE", "MAE", "MAPE", "WAPE", "mWAPE", "Bias%", "R2"]].reset_index()
    hold.insert(0, "Mô hình", hold.pop("model").map(lambda k: MODEL_LABELS.get(k, k)))
    body += "<h3>Revenue — đầy đủ chỉ số trên holdout (2021-07-02 → 2022-12-31)</h3>" + table_html(
        hold.rename(columns={"mWAPE": "WAPE tháng", "MAPE": "MAPE %", "WAPE": "WAPE %"}),
        {"RMSE": ",.0f", "MAE": ",.0f", "MAPE %": ".1f", "WAPE %": ".1f", "WAPE tháng": ".1f", "Bias%": "+.1f", "R2": ".3f"},
        highlight=list(wR.index).index(R["final"]))
    best, spread = R["best_single"], wR.loc[R["final"], "CV"] / wR.loc[R["best_single"], "CV"] - 1
    body += note(f"<b>Vì sao chọn ensemble chứ không phải mô hình đơn tốt nhất?</b> {MODEL_LABELS[best]} có điểm CV thấp nhất ({wR.loc[best, 'CV']:.4f}), "
                 f"ensemble top-3 kém hơn {spread * 100:.1f}% — nhỏ hơn nhiều so với dao động giữa các fold. Quy tắc áp dụng: nếu ensemble nằm trong "
                 f"{sel['ens_tol'] * 100:.0f}% của mô hình tốt nhất thì chọn ensemble (ổn định hơn, ít phụ thuộc một thuật toán). "
                 "<b>Lưu ý minh bạch:</b> quy tắc này được thêm vào <i>sau khi</i> đã nhìn thấy kết quả holdout, nên holdout không còn hoàn toàn “mù” đối với "
                 "lựa chọn ensemble-hay-đơn. Chênh lệch giữa hai lựa chọn trên holdout là "
                 f"{abs(wR.loc[R['final'], 'HOLDOUT'] - wR.loc[best, 'HOLDOUT']):.4f} nRMSE — nằm trong nhiễu.", warn=True)
    body += """<ul><li>Nhóm <b>hybrid mức nền × cây</b> (XGBoost, LightGBM, CatBoost, bottom-up theo danh mục) dẫn đầu và gần như ngang nhau.</li>
<li><b>LightGBM trực tiếp</b> (không tách mức nền) kém hơn: cây không ngoại suy được mức nền của năm chưa thấy.</li>
<li><b>MLP</b> khớp train rất sát nhưng kém hơn cây ngoài mẫu; với ~3.800 điểm dữ liệu, deep learning không có lợi thế.</li>
<li><b>Mô hình chuỗi thời gian thuần</b> (ETS, SARIMAX, Prophet) thua xa trên tầm 548 ngày. Prophet hỏng ở F4 vì ngoại suy tuyến tính đà giảm 2019.
Riêng ở fold gãy F3, SARIMAX và Prophet lại ít sai hơn vì chúng không neo vào mức năm 2018.</li>
<li><b>Croston</b> không được dùng: không có nhu cầu ngắt quãng ở mức tổng hay mức danh mục (mọi ngày đều có doanh thu).</li></ul>"""
    B["xephang"] = body

    # ---------------------------------------------------------------- 4. train vs test
    tr = met[(met.target == "Revenue") & (met.split == "train") & met.fold.isin(cv)].groupby("model").nRMSE.mean()
    keys = [k for k in wR.index if k in tr.index]
    fig = go.Figure()
    lab = [MODEL_LABELS[k] for k in keys][::-1]
    fig.add_trace(go.Bar(y=lab, x=tr[keys].values[::-1], orientation="h", name="Train (in-sample)", marker_color=BLUE, hovertemplate="%{x:.3f}"))
    fig.add_trace(go.Bar(y=lab, x=wR.loc[keys, "CV"].values[::-1], orientation="h", name="CV (548 ngày phía trước)", marker_color=ORANGE, hovertemplate="%{x:.3f}"))
    fig.add_trace(go.Bar(y=lab, x=wR.loc[keys, "HOLDOUT"].values[::-1], orientation="h", name="Holdout", marker_color=GREEN, hovertemplate="%{x:.3f}"))
    layout(fig, "Revenue — nRMSE trên train, CV và holdout", 640, xtitle="nRMSE")
    fig.update_layout(margin=dict(l=360), barmode="group", bargap=0.25, hovermode="y unified")
    body = fig_html(fig)
    body += f"""<ul><li>Các mô hình cây có nRMSE train ≈ {tr['lgb']:.2f} so với ≈ {wR.loc['lgb', 'CV']:.2f} ngoài mẫu. Khoảng cách này phần lớn đến từ
<b>sai số mức nền</b> (train biết mức nền thật của từng năm, ngoài mẫu phải đoán), không chỉ do overfit hình dạng.</li>
<li>MLP có khoảng cách lớn nhất (train {tr['mlp']:.2f} → CV {wR.loc['mlp', 'CV']:.2f}): overfit rõ.</li>
<li>CV và holdout nhất quán với nhau về thứ hạng — dấu hiệu lựa chọn mô hình không khớp quá mức vào các fold.</li></ul>"""
    B["overfit"] = body

    # ---------------------------------------------------------------- 5. level + tuning
    lt = pd.DataFrame(R["level_table"]).rename(index=MODEL_LABELS, columns=LEVEL_LABELS)
    lt.loc["Trung bình"] = lt.mean()
    body = "<p>Mức nền của năm tương lai là thứ duy nhất mô hình phải <i>ngoại suy</i>. Bốn cách ngoại suy được so sánh bằng nRMSE CV:</p>"
    body += table_html(lt.reset_index(names="Mô hình hình dạng"), {c: ".3f" for c in lt.columns})
    body += "<p>“Mức của năm gần nhất” tốt nhất và đơn giản nhất; lấy trung bình 2 năm hoặc san bằng mũ phản ứng chậm sau cú gãy 2019 nên kém hẳn.</p>"
    tw = tune.pivot_table(index=["config", "n_estimators", "learning_rate", "num_leaves", "min_child_samples"], columns="fold", values="nRMSE").reset_index()
    tw["CV"] = tw[cv].mean(axis=1)
    tw = tw.sort_values("CV").reset_index(drop=True)
    body += "<h3>Tinh chỉnh LightGBM (chỉ trên các fold CV)</h3>" + table_html(
        tw, {"n_estimators": ".0f", "num_leaves": ".0f", "min_child_samples": ".0f", "learning_rate": ".2f", **{c: ".4f" for c in cv + ["CV"]}},
        highlight=int(tw.index[tw.config == sel["lgb_config"]][0]))
    body += "<p>Lưới nhỏ có chủ đích: với 3 fold, tìm kiếm rộng hơn sẽ khớp vào nhiễu của chính các fold. XGBoost, CatBoost và MLP dùng cấu hình bảo thủ cố định.</p>"
    B["mucnen"] = body

    # ---------------------------------------------------------------- 6. holdout diagnostics
    H = preds("Revenue", "HOLDOUT")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=H.index, y=H.actual, name="Thực tế", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=H.index, y=H[R["final"]], name="Dự báo (ensemble top-3)", line=dict(color=BLUE, width=2)))
    layout(fig, "Holdout — Revenue theo ngày: thực tế và dự báo", 400, ytitle="VND / ngày")
    body = fig_html(fig)
    mth = H[["actual", R["final"], "naive_1y"]].resample("MS").sum()
    fig = go.Figure()
    for c, n, col in [("actual", "Thực tế", GREY), (R["final"], "Ensemble top-3", BLUE), ("naive_1y", "Naive năm trước", ORANGE)]:
        fig.add_trace(go.Bar(x=mth.index, y=mth[c], name=n, marker_color=col, hovertemplate="%{y:,.0f}"))
    layout(fig, "Holdout — Revenue tổng theo tháng", 380, ytitle="VND / tháng")
    fig.update_layout(barmode="group", bargap=0.2)
    body += fig_html(fig)

    err = (H[R["final"]] - H.actual)
    pe = err / H.actual * 100
    bym = (err.groupby(H.index.month).sum() / H.actual.groupby(H.index.month).sum() * 100)
    byd = (err.groupby(H.index.dayofweek).sum() / H.actual.groupby(H.index.dayofweek).sum() * 100)
    f1 = go.Figure(go.Bar(x=[f"T{m}" for m in bym.index], y=bym.values, marker_color=BLUE, hovertemplate="%{y:+.1f}%<extra></extra>"))
    layout(f1, "Bias theo tháng (dự báo − thực tế, % thực tế)", 320, ytitle="%")
    f2 = go.Figure(go.Bar(x=["T2", "T3", "T4", "T5", "T6", "T7", "CN"], y=byd.values, marker_color=BLUE, hovertemplate="%{y:+.1f}%<extra></extra>"))
    layout(f2, "Bias theo thứ trong tuần", 320, ytitle="%")
    f3 = go.Figure(go.Histogram(x=pe.clip(-80, 120), nbinsx=50, marker_color=BLUE, hovertemplate="%{x}%: %{y} ngày<extra></extra>"))
    layout(f3, "Phân phối sai số % theo ngày", 320, xtitle="(dự báo − thực tế) / thực tế, %", ytitle="Số ngày")
    lim = [0, float(max(H.actual.max(), H[R["final"]].max()))]
    f4 = go.Figure()
    f4.add_trace(go.Scatter(x=H.actual, y=H[R["final"]], mode="markers", marker=dict(size=5, color=BLUE, opacity=0.5), name="Ngày",
                            hovertemplate="Thực tế %{x:,.0f}<br>Dự báo %{y:,.0f}<extra></extra>"))
    f4.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=GREY, width=1, dash="dot"), name="Dự báo = thực tế", hoverinfo="skip"))
    layout(f4, "Dự báo so với thực tế", 320, xtitle="Thực tế", ytitle="Dự báo")
    f4.update_layout(hovermode="closest")
    body += f'<div class="grid2">{fig_html(f1)}{fig_html(f2)}</div><div class="grid2">{fig_html(f3)}{fig_html(f4)}</div>'
    y21, y22 = H.loc["2021"], H.loc["2022"]
    b21 = (y21[R["final"]].sum() / y21.actual.sum() - 1) * 100
    b22 = (y22[R["final"]].sum() / y22.actual.sum() - 1) * 100
    body += f"""<ul><li>Dự báo bám tốt nhịp mùa vụ và các đỉnh đầu/cuối tháng; sai số còn lại chủ yếu là <b>lệch mức</b>: bias {hR['Bias%']:+.1f}% trên toàn holdout
({b21:+.1f}% trong nửa cuối 2021, {b22:+.1f}% trong 2022). Năm 2022 doanh thu hồi phục cao hơn mức nền ước lượng tại gốc dự báo (giữa 2021) mà mô hình neo vào.</li>
<li>Bias theo thứ gần như đồng đều → hiệu ứng thứ trong tuần đã được học đúng; bias theo tháng dao động → hình dạng mùa vụ thay đổi nhẹ giữa các năm.</li></ul>"""
    P3 = preds("Revenue", "F3")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=P3.index, y=P3.actual.rolling(7).mean(), name="Thực tế", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=P3.index, y=P3[R["final"]].rolling(7).mean(), name="Ensemble top-3", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=P3.index, y=P3["sarimax"].rolling(7).mean(), name="SARIMAX", line=dict(color=ORANGE, width=2)))
    layout(fig, "Fold F3 (gốc 2018-12-31, ngay trước cú gãy) — trung bình trượt 7 ngày", 360, ytitle="VND / ngày")
    body += "<h3>Trường hợp xấu: gãy cấu trúc</h3>" + fig_html(fig)
    body += note(f"Ở F3 hình dạng vẫn đúng nhưng mức nền thật thấp hơn ~39% → nRMSE {wR.loc[R['final'], 'F3']:.2f}, gấp gần 3 lần bình thường. "
                 "Không biến biết-trước nào trong dữ liệu báo hiệu cú gãy này, nên không mô hình nào trong bộ này phòng được. "
                 "Khi vận hành thật nên cập nhật mức nền ngay khi có vài tuần dữ liệu mới.", warn=True)
    B["holdout"] = body

    # ---------------------------------------------------------------- 7. COGS
    keep = [k for k in ["via_ratio", "ens_top3", "ens_hybrid", "xgb", "lgb", "lgb_cat", "lgb_direct", "sarimax", "naive_1y"] if k in wC.index]
    t = wC.loc[keep].sort_values("CV").reset_index()
    names = {**MODEL_LABELS, "ens_top3": "COGS trực tiếp: " + MODEL_LABELS["ens_top3"]}
    t.insert(0, "Cách dự báo COGS", t.pop("model").map(lambda k: names.get(k, k)))
    body = "<p>Hai chiến lược: (a) dự báo <b>COGS trực tiếp</b> bằng cùng pipeline; (b) dự báo <b>tỷ lệ COGS/Revenue</b> rồi nhân với Revenue dự báo.</p>"
    body += table_html(t.rename(columns={"CV": "CV (F1,F2,F4)", "F3": "F3 (gãy)", "HOLDOUT": "Holdout"}),
                       {c: ".3f" for c in ["CV (F1,F2,F4)", "F1", "F2", "F3 (gãy)", "F4", "Holdout"]}, highlight=int(t.index[t["Cách dự báo COGS"] == names[cogs_final]][0]))
    HR = preds("Ratio", "HOLDOUT")
    rr = row("Ratio", sel["targets"]["Ratio"]["final"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=HR.index, y=HR.actual.rolling(7).mean(), name="Thực tế", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=HR.index, y=HR[sel["targets"]["Ratio"]["final"]].rolling(7).mean(), name="Dự báo", line=dict(color=BLUE, width=2)))
    layout(fig, "Holdout — tỷ lệ COGS/Revenue (trung bình trượt 7 ngày)", 340, ytitle="COGS / Revenue")
    body += fig_html(fig)
    body += f"""<ul><li>Hai chiến lược <b>hoà nhau</b> về CV ({sel['cogs']['via_ratio_cv']:.4f} so với {sel['cogs']['direct_cv']:.4f}). Chọn <b>qua tỷ lệ</b> vì nó giữ cho biên lợi nhuận
dự báo nhất quán giữa hai cột của file nộp (COGS không thể “đi lệch” khỏi Revenue).</li>
<li>Tỷ lệ COGS/Revenue rất dễ dự báo (MAPE holdout {rr.MAPE:.1f}%): nó gần như chỉ phụ thuộc vào lịch khuyến mãi — ≈ 0,80 khi không có khuyến mãi, cao hơn khi giảm giá,
và năm lẻ cao hơn năm chẵn do có thêm Urban Blowout và Rural Special.</li></ul>"""
    B["cogs"] = body

    # ---------------------------------------------------------------- 8. explainability
    top = imp.sort_values("shap_train", ascending=False).head(15).iloc[::-1]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=("TreeSHAP: |đóng góp| trung bình", "Hoán vị trên holdout: RMSE tăng %", "Gain: % tổng gain"))
    for i, (c, f) in enumerate([("shap_train", ".3f"), ("perm_rmse_increase_pct", ".1f"), ("gain_pct", ".1f")], 1):
        fig.add_trace(go.Bar(y=top.label, x=top[c], orientation="h", marker_color=BLUE, showlegend=False,
                             hovertemplate="%{y}: %{x:" + f + "}<extra></extra>"), 1, i)
    layout(fig, "", 520)
    fig.update_layout(margin=dict(l=250, t=40), hovermode="closest")
    fig.update_annotations(font=dict(size=13, color="#191919"))
    fig.update_xaxes(showgrid=True, gridcolor="#e7e7e7")
    fig.update_yaxes(showgrid=False)
    body = "<p>Giải thích dựa trên thành viên LightGBM của ensemble (mục tiêu: <b>chỉ số hình dạng</b> = doanh thu ngày / mức nền năm; 1,0 nghĩa là bằng mức nền). " \
           "Ba thước đo độc lập: TreeSHAP (đóng góp vào từng dự báo), hoán vị trên holdout (mất bao nhiêu độ chính xác nếu xáo trộn biến), và gain (mức dùng khi tách cây).</p>"
    body += "<h3>Top 15 đặc trưng</h3>" + fig_html(fig)
    g = imp.groupby("group").agg(n=("feature", "size"), perm=("group_perm_rmse_increase_pct", "first"), shap=("group_shap_forecast", "first"),
                                 gain=("gain_pct", "sum")).sort_values("perm", ascending=False).reset_index()
    g.columns = ["Nhóm đặc trưng", "Số biến", "Hoán vị cả nhóm: RMSE holdout tăng %", "|SHAP| TB của nhóm (kỳ dự báo)", "Gain %"]
    body += "<h3>Theo nhóm</h3>" + table_html(g, {"Số biến": ".0f", "Hoán vị cả nhóm: RMSE holdout tăng %": ".1f", "|SHAP| TB của nhóm (kỳ dự báo)": ".3f", "Gain %": ".1f"})
    body += note("<b>Đọc đúng bảng xếp hạng:</b> các biến lịch tương quan mạnh với nhau (ngày trong năm, tuần, tháng, khoảng cách tới Tết cùng mô tả “đang ở đâu trong năm”), "
                 "nên mô hình chia công giữa chúng và thứ hạng từng biến riêng lẻ không ổn định. Bảng theo nhóm (hoán vị đồng thời cả nhóm) đáng tin hơn. "
                 "<code>Khoảng cách tới Tết</code> đứng đầu không có nghĩa Tết tác động mạnh: EDA cho thấy tuần Tết gần như không khác thường; "
                 "biến này được cây dùng như một trục “vị trí trong năm” thứ hai.")
    B["gt_imp"] = body

    feats = [f for f in ["doy", "month_edge", "days_to_month_end", "dow"] if f in set(dep.feature)]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[FEATURE_LABELS.get(f, f) for f in feats], vertical_spacing=0.16, horizontal_spacing=0.08)
    for i, f in enumerate(feats):
        d = dep[dep.feature == f]
        if f == "doy":
            for odd, col, n in [(0, BLUE, "Năm chẵn"), (1, ORANGE, "Năm lẻ")]:
                a = d[d.odd_year == odd].groupby("value").shap.mean().rolling(7, center=True, min_periods=1).mean()
                fig.add_trace(go.Scatter(x=a.index, y=a.values, mode="lines", line=dict(color=col, width=2), name=n), 1, 1)
        else:
            a = d.groupby("value").shap.mean()
            fig.add_trace(go.Bar(x=a.index, y=a.values, marker_color=BLUE, showlegend=False,
                                 hovertemplate="%{x}: %{y:+.3f}<extra></extra>"), i // 2 + 1, i % 2 + 1)
    layout(fig, "", 620, )
    fig.update_layout(margin=dict(t=90), hovermode="closest", legend=dict(y=1.09, x=0, xanchor="left"))
    fig.update_annotations(font=dict(size=13, color="#191919"))
    fig.update_yaxes(title_text="Đóng góp SHAP", col=1)
    body = "<p>SHAP trung bình theo từng giá trị của đặc trưng: dương = đẩy dự báo lên trên mức nền, âm = kéo xuống.</p>" + fig_html(fig)
    body += """<ul><li><b>Ngày trong năm:</b> đóng góp dương mạnh từ tháng 3 đến tháng 6 (mùa cao điểm), âm từ tháng 10 đến tháng 1. Năm lẻ và năm chẵn tách nhau quanh tháng 8
— dấu vết của Urban Blowout chỉ chạy vào năm lẻ.</li>
<li><b>Ranh giới tháng</b> (giá trị âm = số ngày còn lại đến cuối tháng, dương = ngày thứ mấy của tháng): doanh thu dồn vào 3 ngày cuối và ngày đầu tháng, rồi hụt trong tuần đầu.</li>
<li><b>Thứ trong tuần</b> (0 = thứ Hai): thứ Sáu – Chủ nhật thấp hơn đầu tuần, biên độ nhỏ.</li></ul>"""
    B["gt_dep"] = body

    # transparent log-linear view
    F = comp[comp.period == "forecast"]
    fig = go.Figure()
    for c, col in zip([c for c in comp.columns if c not in ("level_log", "period")], PALETTE):
        fig.add_trace(go.Scatter(x=F.index, y=np.exp(F[c]).rolling(7, center=True, min_periods=1).mean(), name=c, line=dict(color=col, width=2),
                                 hovertemplate="×%{y:.2f}"))
    layout(fig, "Phân rã dự báo theo mô hình log-tuyến tính: hệ số nhân của từng nhóm (TB trượt 7 ngày)", 420, ytitle="Hệ số nhân (1,0 = trung tính)")
    body = '<div class="formula">dự báo = mức nền × mùa vụ × vị trí tháng × thứ × khuyến mãi × lễ</div>'
    body += "<p>Mô hình log-tuyến tính (Ridge) trong cùng họ hybrid cho một cách đọc cộng tính minh bạch. Nó không phải mô hình cuối, nhưng mô tả cùng cấu trúc mà các mô hình cây tinh chỉnh thêm.</p>"
    body += fig_html(fig)

    lv = levels[levels.target == "Revenue"]
    fig = go.Figure()
    for k, n, col in [("history", "Ước lượng từ lịch sử", BLUE), ("forecast", "Ngoại suy cho kỳ dự báo", ORANGE)]:
        d = lv[lv.kind == k]
        fig.add_trace(go.Bar(x=d.year.astype(str), y=d.level, name=n, marker_color=col, hovertemplate="%{y:,.0f}"))
    layout(fig, "Mức nền theo năm của Revenue (đã loại mùa vụ và khuyến mãi)", 340, ytitle="VND / ngày")
    pe_ = pd.DataFrame([{"Chương trình": n, "Trong đợt (ngày giữa)": coefs.effect_pct[f"promo_{k}"],
                         "3 ngày đầu (cộng thêm)": coefs.effect_pct[f"promo_{k}_first3"], "3 ngày cuối (cộng thêm)": coefs.effect_pct[f"promo_{k}_last3"]}
                        for k, n in [("spring", "Spring Sale"), ("midyear", "Mid-Year Sale"), ("fall", "Fall Launch"), ("yearend", "Year-End Sale"),
                                     ("urban", "Urban Blowout (năm lẻ)"), ("rural", "Rural Special (năm lẻ)")]])
    body += fig_html(fig) + "<h3>Hiệu ứng khuyến mãi lên Revenue (hệ số log-tuyến tính, %)</h3>" \
            + table_html(pe_, {c: "+.0f" for c in pe_.columns[1:]})
    body += note("Hệ số khuyến mãi là <b>tương quan có điều kiện, không phải tác động nhân quả</b>: mỗi chương trình chạy đúng một khung ngày cố định hằng năm nên bị trộn lẫn với mùa vụ "
                 "của chính khung ngày đó (hệ số âm “trong đợt” không có nghĩa khuyến mãi làm giảm doanh thu). Phần đáng tin là <b>hình dạng trong đợt</b>: "
                 "doanh thu tăng vọt ở 3 ngày đầu và 3 ngày cuối.")
    B["gt_decomp"] = body

    # ---------------------------------------------------------------- 9. final forecast
    hist = sales.loc["2021-01-01":]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc.index, y=fc.Revenue_hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.Revenue_lo, line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.15)", name="Dải 80% thực nghiệm", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.Revenue, name="Lịch sử", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.Revenue, name="Dự báo", line=dict(color=BLUE, width=2)))
    layout(fig, "Revenue theo ngày: lịch sử 2021–2022 và dự báo 2023-01-01 → 2024-07-01", 420, ytitle="VND / ngày")
    body = fig_html(fig)
    fm = fc[["Revenue", "COGS"]].resample("MS").sum()
    # like-for-like: sum history over the same calendar days (handles the 1-day month 2024-07)
    def same_days(years):
        v = sales.Revenue.reindex(fc.index - pd.DateOffset(years=years))
        return pd.Series(v.values, index=fc.index).resample("MS").sum(min_count=1).values
    prev2, prev1 = same_days(2), same_days(1)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=fm.index, y=prev2, name="Cùng tháng, 2 năm trước (cùng chẵn/lẻ)", marker_color=GREY, hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Bar(x=fm.index, y=fm.Revenue, name="Dự báo", marker_color=BLUE, hovertemplate="%{y:,.0f}"))
    layout(fig, "Revenue theo tháng: dự báo so với cùng các ngày 2 năm trước (tháng 7/2024 chỉ có 1 ngày)", 360, ytitle="VND / tháng")
    fig.update_layout(barmode="group", bargap=0.2)
    body += fig_html(fig)
    tb = pd.DataFrame({"Tháng": [m.strftime("%Y-%m") + (" (1 ngày)" if m == fm.index[-1] else "") for m in fm.index], "Revenue dự báo": fm.Revenue.values, "COGS dự báo": fm.COGS.values,
                       "COGS/Revenue": (fm.COGS / fm.Revenue).values, "Revenue 1 năm trước": prev1, "Revenue 2 năm trước": prev2})
    tb["So với 2 năm trước %"] = (tb["Revenue dự báo"] / tb["Revenue 2 năm trước"] - 1) * 100
    body += table_html(tb, {"Revenue dự báo": ",.0f", "COGS dự báo": ",.0f", "COGS/Revenue": ".3f", "Revenue 1 năm trước": ",.0f",
                            "Revenue 2 năm trước": ",.0f", "So với 2 năm trước %": "+.1f"})
    ratio_y = (sales.COGS.groupby(sales.index.year).sum() / sales.Revenue.groupby(sales.index.year).sum())
    lo, hi = fc.Revenue_lo.iloc[0] / fc.Revenue.iloc[0], fc.Revenue_hi.iloc[0] / fc.Revenue.iloc[0]
    f23 = fc[fc.index.year == 2023]
    body += f"""<h3>Kiểm tra hợp lý (thay cho kiểm nghiệm có nhãn trên test)</h3><ul>
<li>File nộp: {len(fc)} dòng, đúng thứ tự ngày và cột của file mẫu, không có giá trị thiếu hay âm.</li>
<li>Revenue trung bình 2023 dự báo {M(f23.Revenue.mean())}/ngày so với {M(sales.loc['2022'].Revenue.mean())}/ngày năm 2022 và {M(sales.loc['2021'].Revenue.mean())}/ngày năm 2021 (năm lẻ gần nhất).
Mức nền giữ nguyên như 2022; chênh lệch đến từ cấu trúc khuyến mãi năm lẻ.</li>
<li>COGS/Revenue 2023 dự báo {f23.COGS.sum() / f23.Revenue.sum():.3f}; lịch sử năm lẻ: 2019 {ratio_y[2019]:.3f}, 2021 {ratio_y[2021]:.3f}; năm chẵn: 2020 {ratio_y[2020]:.3f}, 2022 {ratio_y[2022]:.3f}.</li>
<li>Dải 80% = dự báo × [{lo:.2f}; {hi:.2f}], lấy từ phân vị 10%–90% của (thực tế / dự báo) theo ngày trên các fold CV và holdout. Dải này phản ánh nhiễu ngày trong điều kiện bình thường,
không bao gồm kịch bản gãy cấu trúc như 2019.</li></ul>"""
    B["dubao"] = body

    # ---------------------------------------------------------------- 10. limitations
    body = f"""<ul>
<li><b>Chỉ số của cuộc thi chưa được xác nhận.</b> Pipeline tối ưu theo RMSE và báo cáo thêm MAE, MAPE. Nếu chỉ số chính thức là MAPE, nên chọn lại mô hình theo MAPE
(chạy lại <code>02_backtest.py --reuse</code> sau khi đổi tiêu chí).</li>
<li><b>Mức nền là giả định, không phải dự báo:</b> 2023–2024 được giả định giữ mức 2022. Lịch sử cho thấy mức nền có thể đổi 10% (bình thường) đến 39% (2019) giữa hai năm.</li>
<li><b>Lịch khuyến mãi tương lai là phép chiếu</b> từ quy luật lặp lại hằng năm (kể cả quy luật năm lẻ). Nếu có lịch thật, thay vào sẽ chính xác hơn.</li>
<li><b>Chỉ có {len(cv)} fold để chọn mô hình</b> và các mô hình dẫn đầu cách nhau dưới 2% — thứ hạng trong nhóm đầu không có ý nghĩa thống kê; đó là lý do dùng ensemble.</li>
<li><b>Quy tắc ưu tiên ensemble được đặt sau khi đã thấy holdout</b> (<a href="#mo-hinh/xephang">xem bảng xếp hạng</a>). Các con số holdout của mô hình đơn không bị ảnh hưởng.</li>
<li><b>SARIMAX</b> được ước lượng với số vòng lặp giới hạn (có cảnh báo chưa hội tụ) và <b>Prophet/ETS</b> dùng cấu hình mặc định hợp lý, không tinh chỉnh sâu;
kết quả của chúng là mốc so sánh, không phải giới hạn trên của từng phương pháp.</li>
<li><b>Deep learning</b> chỉ thử một MLP nhỏ trên đặc trưng lịch; chưa thử kiến trúc chuỗi (N-BEATS, TFT) vì dữ liệu chỉ có một chuỗi ~3.800 ngày.</li>
<li><b>Mô hình local</b> chỉ làm ở mức danh mục (4 chuỗi); mức sản phẩm không được dự báo vì file nộp chỉ cần tổng và chuỗi sản phẩm quá nhiễu cho tầm 548 ngày.</li>
</ul>"""
    B["gioihan"] = body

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
        {"Cột": "<code>Date</code>", "Ý nghĩa": "Ngày dự báo", "Ghi chú": f"{TEST_START.date()} → {TEST_END.date()}, liên tục, {HORIZON} dòng"},
        {"Cột": "<code>Revenue</code>", "Ý nghĩa": "Doanh thu thuần của cả công ty trong ngày", "Ghi chú": "Không âm; dự báo bằng ensemble hybrid"},
        {"Cột": "<code>COGS</code>", "Ý nghĩa": "Giá vốn hàng bán của cả công ty trong ngày", "Ghi chú": "Không âm; = Revenue dự báo × tỷ lệ COGS/Revenue dự báo"},
    ])
    B["daura"] = ("<p>Sản phẩm cuối của pipeline là file <code>submission/submission.csv</code>, cùng thứ tự dòng và cột với <code>sample_submission.csv</code>.</p>"
                  + table_html(out_spec)
                  + """<ul><li><b>Một gốc dự báo duy nhất:</b> toàn bộ 548 ngày được dự báo từ thông tin có đến hết 2022-12-31; không có dữ liệu mới bổ sung giữa kỳ.</li>
<li><b>Hệ quả:</b> mọi đặc trưng phải tính được cho một ngày bất kỳ trong tương lai chỉ từ lịch và các quy luật đã biết. Lag doanh thu, số đơn hàng, web traffic
đều không tồn tại cho kỳ dự báo nên bị loại ngay từ đầu (<a href="#dac-trung/loai-bo">trang Feature Engineering</a>).</li>
<li><b>Hai cột phải nhất quán:</b> COGS và Revenue được ràng buộc qua tỷ lệ COGS/Revenue để biên lợi nhuận dự báo không phi lý (<a href="#mo-hinh/cogs">chi tiết</a>).</li></ul>""")
    mdef = pd.DataFrame([
        {"Chỉ số": "<b>nRMSE</b>", "Công thức": "RMSE / trung bình thực tế của fold", "Dùng để": "<b>Tiêu chí chọn mô hình</b>: so sánh được giữa các fold có mức doanh thu khác nhau"},
        {"Chỉ số": "RMSE", "Công thức": "√ trung bình (dự báo − thực tế)²", "Dùng để": "Sai số theo đơn vị tiền, phạt nặng các ngày sai lớn (đỉnh đầu/cuối tháng)"},
        {"Chỉ số": "MAE", "Công thức": "trung bình |dự báo − thực tế|", "Dùng để": "Sai số điển hình của một ngày, ít nhạy với ngoại lệ hơn RMSE"},
        {"Chỉ số": "MAPE", "Công thức": "trung bình |sai số| / thực tế × 100", "Dùng để": "Sai số tương đối theo ngày; phóng đại các ngày doanh thu thấp"},
        {"Chỉ số": "WAPE", "Công thức": "Σ|sai số| / Σ thực tế × 100", "Dùng để": "Sai số tương đối có trọng số theo doanh thu"},
        {"Chỉ số": "WAPE tháng", "Công thức": "WAPE tính trên tổng theo tháng", "Dùng để": "Độ chính xác ở cấp lập kế hoạch (nhiễu ngày đã triệt tiêu)"},
        {"Chỉ số": "Bias%", "Công thức": "Σ(dự báo − thực tế) / Σ thực tế × 100", "Dùng để": "Lệch hệ thống: dương = dự báo cao, âm = dự báo thấp"},
        {"Chỉ số": "R²", "Công thức": "1 − Σ sai số² / Σ(thực tế − trung bình)²", "Dùng để": "Tỷ lệ biến động ngày được giải thích"},
    ])
    B["thuocdo"] = table_html(mdef) + note(
        "<b>Chỉ số chính thức của cuộc thi chưa được xác nhận.</b> Pipeline chọn mô hình theo nRMSE (tương đương RMSE sau khi chuẩn hoá theo fold) và báo cáo đầy đủ các chỉ số còn lại "
        "để có thể chọn lại nhanh nếu tiêu chí khác đi (<a href='#gioi-han'>trang Giới hạn</a>).", warn=True)

    # ---------------------------------------------------------------- page 4: strategy
    lvR = levels[(levels.target == "Revenue") & (levels.kind == "history")].set_index("year").level
    roll = sales.Revenue.rolling(28, center=True, min_periods=14).mean()
    fa = make_subplots(rows=1, cols=2, shared_xaxes=True, horizontal_spacing=0.09,
                       subplot_titles=("Revenue (TB trượt 28 ngày), VND/ngày", "Sau khi chia cho mức nền của năm (1,0 = mức nền)"))
    seen = set()
    for yr in range(2013, 2023):
        s = roll[roll.index.year == yr]
        name, col = ("Năm lẻ", ORANGE) if yr % 2 else ("Năm chẵn", BLUE)
        for j, v in enumerate([s.values, s.values / lvR[yr]], 1):
            fa.add_trace(go.Scatter(x=s.index.dayofyear, y=v, mode="lines", line=dict(color=col, width=1.6), opacity=0.75, name=name, legendgroup=name,
                                    showlegend=(name not in seen and j == 1), text=[str(yr)] * len(s),
                                    hovertemplate="%{text} · ngày %{x}: " + ("%{y:,.0f}" if j == 1 else "×%{y:.2f}") + "<extra></extra>"), 1, j)
        seen.add(name)
    layout(fa, "", 400)
    fa.update_layout(margin=dict(t=70), hovermode="closest", legend=dict(y=1.1))
    fa.update_annotations(font=dict(size=13, color="#191919"))
    fa.update_xaxes(title_text="Ngày trong năm")
    spread_raw = roll.groupby(roll.index.year).mean().loc[2013:2022]
    B["ytuong"] = ('<div class="formula">ŷ(ngày t) = L̂(năm của t) × s(t)<small>L̂ = mức nền theo năm (ngoại suy) · s(t) = chỉ số hình dạng trong năm, học từ các biến biết trước</small></div>'
                   + fig_html(fa)
                   + f"""<ul><li><b>Trái:</b> mỗi đường là một năm (2013–2022). Mức doanh thu giữa các năm chênh nhau tới {spread_raw.max() / spread_raw.min():.1f} lần
(cú gãy 2019), nên một mô hình học trực tiếp trên giá trị gốc phải vừa học mức vừa học hình dạng.</li>
<li><b>Phải:</b> chia mỗi năm cho mức nền của chính nó thì các đường chồng lên nhau, chỉ còn tách theo <b>năm chẵn / năm lẻ</b> (lịch khuyến mãi khác nhau).
Hình dạng trong năm ổn định → học được bằng mô hình; mức nền thay đổi thất thường → phải ngoại suy riêng và thận trọng.</li>
<li><b>Mức nền</b> được ước lượng bằng hồi quy log-tuyến tính có hiệu ứng năm (đã loại mùa vụ và khuyến mãi); với năm tương lai dùng “mức của năm gần nhất”
— phương án thắng trong 4 cách ngoại suy (<a href="#mo-hinh/mucnen">so sánh</a>).</li>
<li><b>COGS</b> không dự báo độc lập mà qua tỷ lệ COGS/Revenue, vì tỷ lệ này gần như chỉ phụ thuộc lịch khuyến mãi (<a href="#mo-hinh/cogs">so sánh hai cách</a>).</li></ul>""")

    fam_def = [
        ("Benchmark", ["naive_1y", "naive_2y", "ma_index"], "Mốc tối thiểu phải vượt: lặp lại năm trước, hoặc mức gần nhất × chỉ số mùa vụ."),
        ("Chuỗi thời gian cổ điển", ["ets_monthly", "sarimax", "prophet"], "Kiểm tra xem mô hình thống kê chuẩn có đủ dùng ở tầm 548 ngày không."),
        ("ML trực tiếp", ["lgb_direct"], "Cây tăng cường học thẳng log(doanh thu) — đối chứng cho ý tưởng tách mức nền."),
        ("Hybrid mức nền × hình dạng", HYBRID_FAMILIES, "Ý tưởng chính: mức nền ngoại suy riêng, mô hình chỉ học hình dạng đã chuẩn hoá."),
        ("Ensemble", ["ens_top3", "ens_top3_w", "ens_hybrid"], "Trung bình các hybrid tốt nhất để giảm phụ thuộc vào một thuật toán."),
    ]
    rows = []
    for fam, ks, why in fam_def:
        ks = [k for k in ks if k in wR.index]
        if not ks:
            continue
        b = wR.loc[ks, "CV"].idxmin()
        rows.append({"Nhóm": f"<b>{fam}</b>", "Số mô hình": len(ks), "Vai trò": why, "Tốt nhất trong nhóm": lab(b), "nRMSE CV": wR.loc[b, "CV"], "nRMSE holdout": wR.loc[b, "HOLDOUT"]})
    fam_t = pd.DataFrame(rows)
    B["homohinh"] = ("<p>Năm nhóm mô hình được chạy trên cùng các fold, cùng đặc trưng và cùng thước đo, để lựa chọn cuối dựa trên bằng chứng chứ không phải định kiến về thuật toán.</p>"
                     + table_html(fam_t, {"Số mô hình": ".0f", "nRMSE CV": ".3f", "nRMSE holdout": ".3f"}, highlight=int(fam_t["nRMSE CV"].idxmin()))
                     + '<p>Cấu hình từng mô hình và kết quả chi tiết: <a href="#mo-hinh">trang Mô hình &amp; kết quả</a>.</p>')
    B["quytrinh"] = """<div class="flow">
<div class="step"><b>EDA</b><span><code>01_eda.py</code> — đối soát dữ liệu, mùa vụ, khuyến mãi, Tết, cú gãy 2019.</span></div>
<div class="step"><b>Đặc trưng biết trước</b><span><code>common.py</code> — lịch, vị trí trong tháng, lịch khuyến mãi chiếu về tương lai.</span></div>
<div class="step"><b>Backtest cuốn chiếu</b><span><code>02_backtest.py</code> — 5 gốc dự báo × 548 ngày, mọi mô hình, tinh chỉnh LightGBM.</span></div>
<div class="step"><b>Chọn mô hình</b><span>nRMSE trung bình trên các fold CV; holdout chỉ để đánh giá.</span></div>
<div class="step"><b>Huấn luyện lại &amp; dự báo</b><span><code>03_final_forecast.py</code> — toàn bộ dữ liệu đến 2022-12-31 → <code>submission.csv</code>, SHAP.</span></div>
<div class="step"><b>Báo cáo</b><span><code>04_report.py</code> — ghép EDA và kết quả mô hình thành file này.</span></div>
</div>"""

    # ---------------------------------------------------------------- page 5: data split
    ft = go.Figure()
    shown = set()
    t0 = sales.index[0]
    for f in FOLD_ORDER:
        o = pd.Timestamp(sel["folds"][f])
        a = preds("Revenue", f)
        span_bar(ft, f, t0, o, BLUE, "Huấn luyện", shown, f"{f} · huấn luyện {t0.date()} → {o.date()} ({(o - t0).days + 1:,} ngày)")
        name, col = {"F3": ("Dự báo — fold gãy 2019 (chỉ báo cáo)", YELLOW), "HOLDOUT": ("Holdout (đánh giá cuối)", GREEN)}.get(f, ("Dự báo — fold CV (chọn mô hình)", ORANGE))
        span_bar(ft, f, a.index[0], a.index[-1], col, name, shown, f"{f} · dự báo {a.index[0].date()} → {a.index[-1].date()} ({len(a)} ngày)")
    span_bar(ft, "Mô hình cuối", t0, TRAIN_END, BLUE, "Huấn luyện", shown, f"Mô hình cuối · huấn luyện {t0.date()} → {TRAIN_END.date()} ({len(sales):,} ngày)")
    span_bar(ft, "Mô hình cuối", TEST_START, TEST_END, GREY, "Test (không có nhãn)", shown, f"Test · {TEST_START.date()} → {TEST_END.date()} ({HORIZON} ngày, không có nhãn)")
    layout(ft, "Mỗi hàng là một lần huấn luyện → dự báo 548 ngày", 380)
    ft.update_layout(barmode="overlay", hovermode="closest", bargap=0.45, margin=dict(l=110, b=120), legend=dict(yanchor="top", y=-0.3, xanchor="left", x=0))
    ft.update_xaxes(type="date", showgrid=True, gridcolor="#e7e7e7")
    ft.update_yaxes(categoryorder="array", categoryarray=(FOLD_ORDER + ["Mô hình cuối"])[::-1], showgrid=False)
    hold_idx = preds("Revenue", "HOLDOUT").index
    B["sodo"] = tiles([
        ("Dữ liệu có nhãn", f"{len(sales):,} ngày", f"{t0.date()} → {TRAIN_END.date()}"),
        ("Fold chọn mô hình", f"{len(cv)} fold", ", ".join(cv) + " — mỗi fold 548 ngày"),
        ("Holdout", f"{len(hold_idx)} ngày", f"{hold_idx[0].date()} → {hold_idx[-1].date()}"),
        ("Test", f"{HORIZON} ngày", f"{TEST_START.date()} → {TEST_END.date()} · không có nhãn"),
    ]) + fig_html(ft) + """<ul><li><b>Vì sao không chia ngẫu nhiên?</b> Chuỗi thời gian có tự tương quan; chia ngẫu nhiên cho mô hình “nhìn thấy tương lai” và báo sai số thấp giả tạo.</li>
<li><b>Vì sao mỗi fold dài đúng 548 ngày?</b> Sai số tăng theo tầm dự báo vì mức nền trôi dần. Đánh giá trên tầm ngắn hơn sẽ lạc quan so với bài toán thật.</li>
<li><b>Cửa sổ mở rộng:</b> mỗi fold huấn luyện trên toàn bộ lịch sử tới gốc dự báo, giống cách mô hình cuối được huấn luyện.</li></ul>"""
    B["rori"] = """<ul>
<li><b>Lịch khuyến mãi tương lai</b> trong mỗi fold được <i>chiếu</i> từ các năm trước gốc dự báo (theo quy luật lặp lại hằng năm và năm chẵn/lẻ), không dùng lịch thật của kỳ kiểm định.</li>
<li><b>Mức nền</b> chỉ ước lượng từ dữ liệu huấn luyện của fold; mức của kỳ dự báo là giá trị ngoại suy.</li>
<li><b>Tinh chỉnh siêu tham số</b> (lưới LightGBM, cách ngoại suy mức nền, thành viên ensemble) chỉ dùng các fold CV.</li>
<li><b>Không có đặc trưng lag</b> hay biến đồng thời (đơn hàng, traffic, tồn kho) — loại bỏ nguồn rò rỉ phổ biến nhất của bài toán dự báo.</li>
<li><b>Chuẩn hoá và hệ số hiệu chỉnh</b> (smearing, chuẩn hoá đầu vào MLP) đều tính trên tập huấn luyện của fold.</li>
<li><b>Mô hình cuối</b> giữ nguyên cấu hình đã chọn, huấn luyện lại trên toàn bộ dữ liệu đến 2022-12-31 (gồm cả giai đoạn holdout) rồi dự báo tập test.</li></ul>""" + note(
        "<b>Một điểm holdout không còn “mù” hoàn toàn:</b> quy tắc “chọn ensemble nếu nằm trong "
        f"{sel['ens_tol'] * 100:.0f}% của mô hình đơn tốt nhất” được đặt sau khi đã xem kết quả holdout (<a href='#mo-hinh/xephang'>chi tiết</a>). "
        "Mọi lựa chọn khác đều được quyết định trước khi mở holdout.", warn=True)

    # ---------------------------------------------------------------- page 6: feature engineering
    calc = {
        "odd_year": "năm % 2", "month": "1–12", "day": "1–31", "dow": "0 = thứ Hai … 6 = Chủ nhật", "doy": "1–366", "weekofyear": "tuần ISO 1–53",
        "days_in_month": "28–31", "days_to_month_end": "số ngày của tháng − ngày",
        "month_edge": "−(số ngày còn lại) nếu còn ≤ 6 ngày; ngược lại min(ngày, 8)", "month_pos": "(ngày − 1) / (số ngày của tháng − 1)",
        "tet_delta": "số ngày có dấu tới Tết gần nhất, cắt ở ±30 (âm = trước Tết)", "tet_week": "1 nếu cách Tết ≤ 7 ngày",
        "is_holiday": "1 vào 1/1, 30/4, 1/5, 2/9", "is_double_day": "1 nếu tháng = ngày (1.1, 2.2 … 12.12)",
        "promo_discount_pct": "mức giảm % lớn nhất trong các chương trình giảm theo % đang chạy", "promo_n_active": "số chương trình đang chạy trong ngày",
    }
    ig = imp.set_index("feature")
    pk = list(PROMO_KEYS.values())
    rows = []
    for f in TREE_FEATURES:
        if f in calc:
            rows.append({"Nhóm": ig.group.get(f, ""), "Biến": f"<code>{f}</code>", "Ý nghĩa": FEATURE_LABELS.get(f, f), "Cách tính": calc[f], "|SHAP| TB": ig.shap_train.get(f, np.nan)})
    for suf, mean, how in [("", "Chương trình đang chạy", "0/1"), ("_day", "Đang ở ngày thứ mấy của đợt", "số ngày kể từ khi đợt bắt đầu; −1 nếu không chạy"),
                           ("_left", "Còn mấy ngày đến hết đợt", "số ngày tới ngày kết thúc; −1 nếu không chạy")]:
        fs = [f"promo_{k}{suf}" for k in pk]
        rows.append({"Nhóm": "Khuyến mãi", "Biến": f"<code>promo_{{chương trình}}{suf}</code> × {len(fs)}", "Ý nghĩa": mean + " (mỗi chương trình một biến)", "Cách tính": how,
                     "|SHAP| TB": float(ig.shap_train.reindex(fs).sum())})
    ftab = pd.DataFrame(rows)
    gorder = list(dict.fromkeys(imp.sort_values("group_shap_forecast", ascending=False).group))
    ftab["_g"] = ftab["Nhóm"].map(lambda g: gorder.index(g) if g in gorder else 99)
    ftab = ftab.sort_values(["_g", "|SHAP| TB"], ascending=[True, False]).drop(columns="_g").reset_index(drop=True)
    B["fe_tiles"] = tiles([
        ("Đặc trưng cho mô hình cây", f"{len(TREE_FEATURES)}", "giá trị thô, không mã hoá one-hot"),
        ("Cột thiết kế tuyến tính", f"{LD.shape[1]}", "Fourier + dummy, cho Ridge / MLP / Prophet / SARIMAX"),
        ("Đặc trưng lag", "0", "không tồn tại ở tầm 548 ngày"),
        ("Chương trình khuyến mãi", f"{len(pk)}", f"{int(P.projected.sum())} đợt được chiếu cho 2023–2024"),
    ]) + """<p>Nguyên tắc duy nhất: <b>mọi đặc trưng phải tính được cho ngày 2024-07-01 từ thông tin có vào 2022-12-31</b>. Vì vậy toàn bộ đặc trưng là hàm của
ngày tháng và của lịch khuyến mãi (lịch này lặp lại hằng năm nên chiếu được về tương lai).</p>"""
    B["fe_bang"] = ("<p>Cột |SHAP| TB là đóng góp tuyệt đối trung bình của biến trong thành viên LightGBM (đơn vị: chỉ số hình dạng; 0,10 ≈ dịch dự báo 10% mức nền). "
                    "Biến khuyến mãi theo từng chương trình được gộp thành ba dòng mẫu, |SHAP| là tổng của 6 biến.</p>"
                    + table_html(ftab, {"|SHAP| TB": ".3f"})
                    + '<p>Phân tích tầm quan trọng đầy đủ (hoán vị, gain, theo nhóm): <a href="#giai-thich">trang Giải thích mô hình</a>.</p>')

    pref = [("fy_", "Fourier theo năm (sin/cos, 6 bậc)", "Mùa vụ trơn trong năm"), ("m_", "Dummy tháng", "Bước nhảy giữa các tháng mà Fourier không bắt được"),
            ("edge_", "Dummy vị trí quanh ranh giới tháng", "Đỉnh cuối tháng / đầu tháng"), ("dow_", "Dummy thứ trong tuần", "Chu kỳ tuần"),
            ("promo_", "Khuyến mãi: đang chạy / 3 ngày đầu / 3 ngày cuối", "Hình dạng doanh thu trong đợt"),
            ("odd_m_", "Tương tác năm lẻ × tháng", "Khác biệt mùa vụ giữa năm chẵn và năm lẻ")]
    rows, used = [], set()
    for p_, name, why in pref:
        cols = [c for c in DM.columns if c.startswith(p_) and c not in used]
        used.update(cols)
        rows.append({"Khối": name, "Tiền tố": f"<code>{p_}*</code>", "Số cột (đầy đủ)": len(cols), "Số cột (mô hình tuyến tính)": sum(c in LD.columns for c in cols), "Bắt hiệu ứng": why})
    rest = [c for c in DM.columns if c not in used]
    rows.append({"Khối": "Tết và ngày lễ", "Tiền tố": ", ".join(f"<code>{c}</code>" for c in rest), "Số cột (đầy đủ)": len(rest),
                 "Số cột (mô hình tuyến tính)": sum(c in LD.columns for c in rest), "Bắt hiệu ứng": "Tuần Tết, 3 tuần trước Tết, lễ cố định, ngày đôi"})
    extra = [c for c in LD.columns if c not in DM.columns]
    if extra:
        rows.append({"Khối": "Bổ sung cho mô hình tuyến tính", "Tiền tố": ", ".join(f"<code>{c}</code>" for c in extra), "Số cột (đầy đủ)": 0,
                     "Số cột (mô hình tuyến tính)": len(extra), "Bắt hiệu ứng": "Xu hướng tuyến tính từ đầu đến cuối tháng"})
    dtab = pd.DataFrame(rows)
    dtab.loc[len(dtab)] = {"Khối": "<b>Tổng</b>", "Tiền tố": "", "Số cột (đầy đủ)": DM.shape[1], "Số cột (mô hình tuyến tính)": LD.shape[1], "Bắt hiệu ứng": ""}
    B["fe_tuyentinh"] = ("<p>Mô hình cây tự tìm ngưỡng và tương tác nên nhận biến thô. Mô hình tuyến tính (mô hình mức nền, Ridge, MLP, Prophet, SARIMAX) cần các hiệu ứng "
                         "được khai triển sẵn thành cột:</p>"
                         + table_html(dtab, {"Số cột (đầy đủ)": ".0f", "Số cột (mô hình tuyến tính)": ".0f"}, highlight=len(dtab) - 1)
                         + "<p>Bản dùng cho mô hình tuyến tính bỏ khối tương tác năm lẻ × tháng (dễ khớp nhiễu với ~10 năm dữ liệu); khác biệt năm lẻ đi vào qua cờ của "
                           "hai chương trình chỉ chạy năm lẻ (Urban Blowout, Rural Special).</p>")

    fp = go.Figure()
    shown = set()
    for r in P.sort_values("start_date").itertuples():
        name, col = ("Chiếu cho 2023–2024", ORANGE) if r.projected else ("Lịch thật", BLUE)
        disc = f"{r.discount_value:g}%" if r.promo_type == "percentage" else f"{r.discount_value:g} (cố định)"
        span_bar(fp, r.stem, r.start_date, r.end_date, col, name, shown,
                 f"{r.promo_name}<br>{r.start_date.date()} → {r.end_date.date()} ({(r.end_date - r.start_date).days + 1} ngày) · giảm {disc}")
    layout(fp, "Lịch khuyến mãi: lịch sử và phần chiếu về tương lai", 360)
    fp.update_layout(barmode="overlay", hovermode="closest", bargap=0.4, margin=dict(l=120))
    fp.update_xaxes(type="date", showgrid=True, gridcolor="#e7e7e7")
    fp.update_yaxes(categoryorder="array", categoryarray=list(PROMO_KEYS)[::-1], showgrid=False)
    pj = P[P.projected].sort_values("start_date")
    pj_t = pd.DataFrame({"Đợt (chiếu)": pj.promo_name.values, "Bắt đầu": pj.start_date.dt.date.values, "Kết thúc": pj.end_date.dt.date.values,
                         "Số ngày": ((pj.end_date - pj.start_date).dt.days + 1).values,
                         "Mức giảm": [f"{v:g}%" if t == "percentage" else f"{v:g} (cố định)" for v, t in zip(pj.discount_value, pj.promo_type)]})
    B["fe_km"] = ("<p>Dữ liệu khuyến mãi chỉ có đến 2022. Sáu chương trình lặp lại gần như đúng ngày mỗi năm (hai chương trình chỉ chạy năm lẻ), nên lịch 2023–2024 được dựng lại "
                  "từ chính quy luật đó. Trong backtest, phép chiếu chỉ dùng các năm trước gốc dự báo.</p>"
                  + fig_html(fp) + table_html(pj_t, {"Số ngày": ".0f"})
                  + note("Đây là <b>giả định</b>, không phải dữ kiện: nếu lịch 2023–2024 thật khác đi (dời ngày, bỏ chương trình), dự báo quanh các đợt đó sẽ lệch. "
                         "Khi có lịch thật chỉ cần thay bảng khuyến mãi và chạy lại bước dự báo.", warn=True))

    dts = [d for d in pd.to_datetime(["2023-01-01", "2023-01-22", "2023-03-31", "2023-06-30", "2023-11-11", "2024-07-01"]) if d in FEAT.index]
    show = ["odd_year", "month", "day", "dow", "doy", "days_to_month_end", "month_edge", "month_pos", "tet_delta", "tet_week", "is_holiday", "is_double_day",
            "promo_n_active", "promo_discount_pct", "promo_spring", "promo_spring_day", "promo_spring_left", "promo_midyear", "promo_midyear_day", "promo_midyear_left"]
    show = [c for c in show if c in FEAT.columns]
    smp = FEAT.loc[dts, show].T
    smp.columns = [d.strftime("%Y-%m-%d") for d in dts]
    smp = smp.map(lambda v: f"{float(v):.3g}")
    smp.insert(0, "Ý nghĩa", [FEATURE_LABELS.get(c, c) for c in smp.index])
    smp.insert(0, "Biến", [f"<code>{c}</code>" for c in smp.index])
    B["fe_vidu"] = ("<p>Giá trị đặc trưng của vài ngày trong kỳ dự báo (ngày đầu kỳ, Tết 2023, cuối tháng trong đợt Spring Sale, cuối tháng trong đợt Mid-Year Sale, ngày đôi 11.11, ngày cuối kỳ):</p>"
                    + table_html(smp.reset_index(drop=True)))
    B["fe_muctieu"] = """<div class="formula">log y(t) = a(năm) + x(t)·β + ε &nbsp;→&nbsp; L(năm) = exp(a(năm)) &nbsp;→&nbsp; r(t) = y(t) / L(năm)<small>Mô hình hình dạng học r(t); dự báo = r̂(t) × L̂(năm tương lai)</small></div>
<ul><li><b>Mô hình mức nền:</b> hồi quy log-tuyến tính với hiệu ứng năm tự do và phần mùa vụ có phạt ridge (α = 3). Hiệu ứng năm chính là mức nền đã loại mùa vụ và khuyến mãi.</li>
<li><b>Mục tiêu của mô hình hình dạng:</b> r(t) = doanh thu ngày / mức nền của năm. Chuỗi này dừng theo năm nên cây không cần ngoại suy ra ngoài khoảng đã thấy.</li>
<li><b>Hiệu chỉnh khi đổi từ log về giá trị gốc:</b> hệ số smearing của Duan (trung bình của exp phần dư) để dự báo không bị chệch xuống.</li>
<li><b>COGS:</b> mục tiêu thứ ba là tỷ lệ COGS/Revenue, đi qua cùng pipeline; COGS = Revenue dự báo × tỷ lệ dự báo.</li>
<li><b>Bottom-up theo danh mục:</b> mỗi danh mục sản phẩm có mức nền và mô hình hình dạng riêng, dự báo được cộng lại.</li></ul>"""
    B["fe_loaibo"] = table_html(pd.DataFrame([
        {"Đặc trưng": "Lag và trung bình trượt của Revenue / COGS", "Lý do loại": "Ở tầm 2–548 ngày không có giá trị thật để tính; dự báo đệ quy sẽ tích luỹ sai số"},
        {"Đặc trưng": "Web traffic, số đơn hàng, giỏ hàng trung bình", "Lý do loại": "Biến đồng thời, không biết trước cho kỳ dự báo; EDA cho thấy không dẫn trước doanh thu"},
        {"Đặc trưng": "Tồn kho, hết hàng, vận chuyển, hoàn trả", "Lý do loại": "Không có giá trị tương lai; tương quan theo tháng với doanh thu yếu"},
        {"Đặc trưng": "<code>year</code> trong mô hình hybrid", "Lý do loại": "Năm đã được hấp thụ vào mức nền; đưa vào cây sẽ khiến cây ghi nhớ từng năm và không ngoại suy được"},
        {"Đặc trưng": "Giá trị giảm giá của chương trình giảm cố định", "Lý do loại": "Khác đơn vị với giảm theo %; hiệu ứng đã được bắt qua cờ riêng của chương trình"},
    ]))

    # ---------------------------------------------------------------- page 7: catalogue + per-model detail
    lp = sel["lgb_params"]
    lgb_cfg = f"{lp['n_estimators']} cây, lr {lp['learning_rate']}, {lp['num_leaves']} lá, min_child {lp['min_child_samples']}, subsample 0,8, colsample 0,8"
    cat_def = [
        ("Benchmark", "naive_1y", "Lấy giá trị cùng ngày của năm trước (lùi xa hơn nếu chưa có).", "—"),
        ("Benchmark", "naive_2y", "Cùng ngày 2 năm trước (cùng tính chẵn/lẻ của năm).", "—"),
        ("Benchmark", "ma_index", "Trung bình 365 ngày cuối × chỉ số mùa vụ theo (tháng, ngày).", "Chỉ số = y / trung bình trượt 365 ngày có tâm"),
        ("Chuỗi thời gian", "ets_monthly", "Holt-Winters trên tổng theo tháng, rồi phân bổ về ngày bằng chỉ số vị trí tháng × thứ.", "Xu hướng cộng có giảm chấn, mùa vụ nhân, chu kỳ 12"),
        ("Chuỗi thời gian", "sarimax", "Hồi quy log y trên ma trận thiết kế mùa vụ với sai số ARIMA.", "ARIMA(1,1,1), tối đa 40 vòng lặp"),
        ("Chuỗi thời gian", "prophet", "Xu hướng tuyến tính từng đoạn × mùa vụ nhân, có biến khuyến mãi và vị trí tháng.", "Mùa vụ năm bậc 10, tuần; changepoint_range 0,9"),
        ("ML trực tiếp", "lgb_direct", "LightGBM học thẳng log y từ đặc trưng lịch + biến năm.", lgb_cfg),
        ("Hybrid", "ridge", "Hình dạng = phần mùa vụ của chính mô hình mức nền log-tuyến tính.", "Ridge α = 3 trên phần mùa vụ"),
        ("Hybrid", "lgb", "LightGBM học chỉ số hình dạng y / mức nền.", lgb_cfg),
        ("Hybrid", "lgb_w", "Như trên, trọng số mẫu giảm dần theo tuổi dữ liệu.", "Chu kỳ bán rã 3 năm"),
        ("Hybrid", "xgb", "XGBoost học chỉ số hình dạng.", "600 cây, lr 0,03, sâu 5, subsample 0,8, colsample 0,8, min_child_weight 5"),
        ("Hybrid", "cat", "CatBoost học chỉ số hình dạng.", "800 vòng, lr 0,05, sâu 6"),
        ("Hybrid", "mlp", "Mạng nơ-ron nhỏ học log(y / mức nền) trên ma trận thiết kế đã chuẩn hoá.", "64-32-1, ReLU, AdamW, 500 epoch, trung bình 5 seed"),
        ("Hybrid", "lgb_cat", "Mỗi danh mục sản phẩm một mức nền + một LightGBM hình dạng; cộng các dự báo.", lgb_cfg),
        ("Ensemble", "ens_top3", "Trung bình đơn giản của 3 hybrid có CV tốt nhất.", "Thành viên: " + ", ".join(R["top3"])),
        ("Ensemble", "ens_top3_w", "Như trên, trọng số tỷ lệ nghịch với sai số CV.", "Trọng số: " + ", ".join(f"{k} {v:.2f}" for k, v in R["top3_weights"].items()) if isinstance(R.get("top3_weights"), dict) else "Trọng số 1/sai số CV"),
        ("Ensemble", "ens_hybrid", "Trung bình của mọi mô hình hybrid.", f"{len(HYBRID_FAMILIES)} thành viên"),
    ]
    ct = pd.DataFrame([{"Nhóm": g, "Mô hình": f"<b>{lab(k)}</b>", "Cách hoạt động": how, "Cấu hình": cfg,
                        "nRMSE CV": wR.loc[k, "CV"] if k in wR.index else np.nan} for g, k, how, cfg in cat_def])
    fin_i = [k for _, k, _, _ in cat_def].index(R["final"])
    B["danhmuc"] = (f"<p>{len(cat_def)} mô hình thuộc 5 nhóm. Mọi mô hình hybrid dùng chung mô hình mức nền và cách ngoại suy “{LEVEL_LABELS.get(R['best_level'], R['best_level'])}”; "
                    "chúng chỉ khác nhau ở cách học hình dạng trong năm. Dòng tô đậm là mô hình được chọn.</p>"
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
        rows.append({"Mô hình": f'<span style="white-space:nowrap">{lab(k)}</span>',
                     "Train nRMSE": trn.nRMSE[k] if has else np.nan, "Train MAPE %": trn.MAPE[k] if has else np.nan, "Train R²": trn.R2[k] if has else np.nan,
                     "CV nRMSE": tcv.nRMSE[k], "CV MAPE %": tcv.MAPE[k], "CV R²": tcv.R2[k],
                     "CV / Train": tcv.nRMSE[k] / trn.nRMSE[k] if has else np.nan,
                     "Holdout nRMSE": tho.nRMSE[k], "Holdout MAPE %": tho.MAPE[k], "Holdout Bias%": tho["Bias%"][k]})
    det = pd.DataFrame(rows)
    fd = go.Figure()
    Hs = H.rolling(7, center=True, min_periods=1).mean()
    fd.add_trace(go.Scatter(x=H.index, y=Hs.actual, name="Thực tế", line=dict(color=GREY, width=2), hovertemplate="%{y:,.0f}"))
    opts = []
    for k in wR.index:
        col = f"{k}|{R['best_level']}" if k in HYBRID_FAMILIES else k
        if col in H.columns:
            opts.append(k)
            fd.add_trace(go.Scatter(x=H.index, y=Hs[col], name=lab(k), line=dict(color=BLUE, width=2), visible=(k == R["final"]), hovertemplate="%{y:,.0f}"))
    buttons = [dict(label=f"{lab(k)} — nRMSE {wR.loc[k, 'HOLDOUT']:.3f}", method="update",
                    args=[{"visible": [True] + [j == i for j in range(len(opts))]}]) for i, k in enumerate(opts)]
    layout(fd, "", 420, ytitle="VND / ngày (TB trượt 7 ngày)")
    fd.update_layout(margin=dict(t=74), legend=dict(y=1.0),
                     updatemenus=[dict(type="dropdown", buttons=buttons, active=opts.index(R["final"]), x=0, xanchor="left", y=1.22, yanchor="top",
                                       bgcolor="#ffffff", bordercolor="#c2c2c2", font=dict(color="#191919", size=12.5))])
    B["chitiet"] = ("<p><b>Train</b> = sai số trong mẫu (trung bình các fold CV); <b>CV</b> = sai số 548 ngày phía trước, trung bình " + ", ".join(cv)
                    + "; <b>CV / Train</b> càng lớn thì mô hình càng khớp quá mức hoặc càng phụ thuộc vào mức nền đã biết. Ensemble không có sai số train riêng.</p>"
                    + table_html(det, {"Train nRMSE": ".3f", "Train MAPE %": ".1f", "Train R²": ".3f", "CV nRMSE": ".3f", "CV MAPE %": ".1f", "CV R²": ".3f",
                                       "CV / Train": ".2f", "Holdout nRMSE": ".3f", "Holdout MAPE %": ".1f", "Holdout Bias%": "+.1f"},
                                 highlight=list(wR.index).index(R["final"]))
                    + "<h3>Xem từng mô hình trên holdout</h3><p>Chọn mô hình trong danh sách để so với thực tế (trung bình trượt 7 ngày, "
                    + f"{H.index[0].date()} → {H.index[-1].date()}).</p>" + fig_html(fd))

    # ---------------------------------------------------------------- page 9: final recipe + member agreement
    RT = sel["targets"]["Ratio"]
    recipe = pd.DataFrame([
        {"Thành phần": "<b>Revenue</b>", "Lựa chọn": lab(R["final"]), "Chi tiết": "Trung bình cộng của: " + "; ".join(lab(m) for m in R["top3"])},
        {"Thành phần": "Mức nền 2023–2024", "Lựa chọn": LEVEL_LABELS.get(R["best_level"], R["best_level"]),
         "Chi tiết": f"Giữ bằng mức ước lượng của 2022: {float(lv[(lv.kind == 'forecast')].level.iloc[0]):,.0f} VND/ngày (đã loại mùa vụ và khuyến mãi)"},
        {"Thành phần": "LightGBM", "Lựa chọn": f"Cấu hình “{sel['lgb_config']}”", "Chi tiết": lgb_cfg},
        {"Thành phần": "<b>COGS</b>", "Lựa chọn": "Revenue dự báo × tỷ lệ COGS/Revenue dự báo",
         "Chi tiết": f"Tỷ lệ: {lab(RT['final'])} ({', '.join(RT['top3'])}); nRMSE CV {sel['cogs']['via_ratio_cv']:.4f} so với {sel['cogs']['direct_cv']:.4f} khi dự báo trực tiếp"},
        {"Thành phần": "Dữ liệu huấn luyện", "Lựa chọn": f"{sales.index[0].date()} → {TRAIN_END.date()}", "Chi tiết": f"{len(sales):,} ngày, gồm cả giai đoạn holdout"},
        {"Thành phần": "Dải bất định", "Lựa chọn": "80% thực nghiệm", "Chi tiết": "Phân vị 10%–90% của (thực tế / dự báo) theo ngày trên các fold CV và holdout"},
        {"Thành phần": "Đầu ra", "Lựa chọn": "<code>submission/submission.csv</code>", "Chi tiết": f"{len(fc)} dòng: Date, Revenue, COGS"},
    ])
    B["congthuc"] = table_html(recipe) + f"""<p>Mô hình được chọn theo nRMSE trung bình trên {", ".join(cv)} (<a href="#mo-hinh/xephang">bảng xếp hạng</a>);
holdout xác nhận lại với nRMSE {hR.nRMSE:.3f} và MAPE {hR.MAPE:.1f}% (<a href="#mo-hinh/holdout">chẩn đoán</a>).</p>"""
    mem = [m for m in R["top3"] if f"Revenue__{m}" in fc.columns]
    fm_ = go.Figure()
    for m, col in zip(mem, [ORANGE, GREEN, YELLOW]):
        fm_.add_trace(go.Scatter(x=fc.index, y=fc[f"Revenue__{m}"].rolling(7, center=True, min_periods=1).mean(), name=lab(m), line=dict(color=col, width=1.5), hovertemplate="%{y:,.0f}"))
    fm_.add_trace(go.Scatter(x=fc.index, y=fc.Revenue.rolling(7, center=True, min_periods=1).mean(), name="Ensemble (dự báo cuối)", line=dict(color=BLUE, width=2.5), hovertemplate="%{y:,.0f}"))
    layout(fm_, "Dự báo của từng thành viên và của ensemble (TB trượt 7 ngày)", 400, ytitle="VND / ngày")
    mm = fc[[f"Revenue__{m}" for m in mem]]
    sp = (mm.max(axis=1) - mm.min(axis=1)) / fc.Revenue * 100
    B["thanhvien"] = fig_html(fm_) + f"""<ul><li>Ba thành viên học cùng một cấu trúc: độ lệch giữa thành viên cao nhất và thấp nhất có trung vị {sp.median():.1f}% dự báo theo ngày
(phân vị 90%: {sp.quantile(0.9):.1f}%). Bất đồng lớn nhất nằm ở các ngày đỉnh đầu/cuối tháng và ranh giới các đợt khuyến mãi.</li>
<li>Sự đồng thuận này <b>không</b> phải là thước đo độ chắc chắn: cả ba dùng chung một mức nền ngoại suy, nên nếu mức nền sai thì cả ba cùng sai
(<a href="#gioi-han">trang Giới hạn</a>).</li></ul>"""

    # ================================================================ assemble
    cards = [("bai-toan", "Bài toán", "Dự báo gì, đầu ra, thước đo"), ("eda", "Dữ liệu &amp; EDA", "Nguồn dữ liệu, mùa vụ, khuyến mãi, cú gãy 2019"),
             ("chien-luoc", "Chiến lược mô hình", "Từ phát hiện EDA đến thiết kế hybrid"), ("chia-du-lieu", "Chia dữ liệu", "Train, các fold CV, holdout, test"),
             ("dac-trung", "Feature Engineering", f"{len(TREE_FEATURES)} đặc trưng biết trước"), ("mo-hinh", "Mô hình &amp; kết quả", f"{len(cat_def)} mô hình, train – CV – holdout"),
             ("giai-thich", "Giải thích mô hình", "SHAP, hoán vị, phân rã"), ("du-bao", "Mô hình cuối &amp; dự báo", "Công thức chốt, dự báo 548 ngày"),
             ("gioi-han", "Giới hạn", "Giả định và điều cần lưu ý")]
    road = '<div class="cards">' + "".join(f'<a class="pcard" href="#{i}"><b>{t}</b><span>{d}</span></a>' for i, t, d in cards) + "</div>"

    pages = [
        dict(id="tom-tat", nav="Tóm tắt điều hành", title="Tóm tắt điều hành",
             lead="Kết quả chính của toàn bộ pipeline dự báo Revenue và COGS theo ngày cho 548 ngày tới.",
             sections=[("ket-qua", "Kết quả chính", B["tomtat"]), ("lo-trinh", "Nội dung báo cáo", road)]),
        dict(id="bai-toan", nav="Bài toán", title="Bài toán đặt ra là gì?",
             lead="Dự báo gì, cho giai đoạn nào, với ràng buộc nào, và đo độ chính xác bằng gì.",
             sections=[("tong-quan", "Tổng quan bài toán", E["problem"]), ("dau-ra", "Đầu ra và ràng buộc", B["daura"]), ("thuoc-do", "Thước đo đánh giá", B["thuocdo"])]),
        dict(id="eda", nav="Dữ liệu & EDA", title="Dữ liệu đầu vào và kết quả EDA",
             lead="Các bảng dữ liệu, kiểm tra đối soát, và những quy luật của doanh thu quyết định thiết kế mô hình.",
             sections=[("du-lieu", "Dữ liệu đầu vào", E["data"]), ("doi-soat", "Đối soát", E["recon"]), ("chuoi", "Chuỗi Revenue &amp; COGS", E["series"]),
                       ("mua-vu", "Mùa vụ", E["season"]), ("khuyen-mai", "Khuyến mãi", E["promo"]), ("tet", "Tết &amp; ngày lễ", E["tet"]),
                       ("cogs", "COGS &amp; biên lợi nhuận", E["cogs"]), ("tuong-quan", "Tương quan", E["corr"]), ("co-cau", "Cú gãy 2019", E["break"]),
                       ("van-hanh", "Dữ liệu vận hành", E["ops"])]),
        dict(id="chien-luoc", nav="Chiến lược mô hình", title="Chiến lược mô hình sau EDA",
             lead="Mỗi phát hiện của EDA dẫn tới một quyết định thiết kế; kết quả là mô hình hybrid mức nền × hình dạng.",
             sections=[("tu-eda", "Từ phát hiện đến quyết định", E["conc"]), ("y-tuong", "Ý tưởng cốt lõi: tách mức nền và hình dạng", B["ytuong"]),
                       ("ho-mo-hinh", "Các nhóm mô hình được thử", B["homohinh"]), ("quy-trinh", "Quy trình thực hiện", B["quytrinh"])]),
        dict(id="chia-du-lieu", nav="Chia dữ liệu", title="Chia dữ liệu: training – hold-out – testing",
             lead="Backtest cuốn chiếu mô phỏng đúng bài toán thật: huấn luyện tới một ngày gốc rồi dự báo liền 548 ngày.",
             sections=[("so-do", "Sơ đồ chia dữ liệu", B["sodo"]), ("cac-fold", "Chi tiết các fold", B["kiemdinh"]), ("ro-ri", "Chống rò rỉ dữ liệu", B["rori"])]),
        dict(id="dac-trung", nav="Feature Engineering", title="Feature Engineering",
             lead="Toàn bộ đặc trưng là thông tin biết trước: lịch, vị trí trong tháng, Tết, và lịch khuyến mãi chiếu về tương lai.",
             sections=[("tong-quan", "Nguyên tắc", B["fe_tiles"]), ("danh-sach", "Danh sách đặc trưng", B["fe_bang"]), ("tuyen-tinh", "Ma trận thiết kế tuyến tính", B["fe_tuyentinh"]),
                       ("lich-km", "Chiếu lịch khuyến mãi", B["fe_km"]), ("vi-du", "Ví dụ giá trị", B["fe_vidu"]), ("muc-tieu", "Biến đổi mục tiêu", B["fe_muctieu"]),
                       ("loai-bo", "Đặc trưng bị loại", B["fe_loaibo"])]),
        dict(id="mo-hinh", nav="Mô hình & kết quả", title="Các mô hình, kết quả huấn luyện và chẩn đoán trên hold-out",
             lead="Danh mục mô hình, xếp hạng theo fold, kết quả train – CV – holdout của từng mô hình, và chẩn đoán sai số của mô hình được chọn.",
             sections=[("danh-muc", "Danh mục mô hình", B["danhmuc"]), ("xephang", "Xếp hạng", B["xephang"]), ("chi-tiet", "Kết quả từng mô hình", B["chitiet"]),
                       ("overfit", "Train – CV – Holdout", B["overfit"]), ("mucnen", "Mức nền &amp; tinh chỉnh", B["mucnen"]),
                       ("holdout", "Chẩn đoán trên holdout", B["holdout"]), ("cogs", "Dự báo COGS", B["cogs"])]),
        dict(id="giai-thich", nav="Giải thích mô hình", title="Feature importance và khả năng giải thích",
             lead="Mô hình dựa vào đặc trưng nào, mỗi đặc trưng đẩy dự báo theo hướng nào, và dự báo được phân rã ra sao.",
             sections=[("tam-quan-trong", "Tầm quan trọng của đặc trưng", B["gt_imp"]), ("tac-dong", "Đặc trưng tác động thế nào", B["gt_dep"]),
                       ("phan-ra", "Phân rã dự báo", B["gt_decomp"])]),
        dict(id="du-bao", nav="Mô hình cuối & dự báo", title="Chốt mô hình cuối và dự báo tương lai",
             lead=f"Công thức được chốt, mức đồng thuận giữa các thành viên, và dự báo {TEST_START.date()} → {TEST_END.date()}.",
             sections=[("cong-thuc", "Công thức được chốt", B["congthuc"]), ("thanh-vien", "Các thành viên của ensemble", B["thanhvien"]),
                       ("ket-qua", "Dự báo và kiểm tra hợp lý", B["dubao"])]),
        dict(id="gioi-han", nav="Giới hạn & lưu ý", title="Giới hạn và những điều cần chú ý",
             lead="Những giả định mà con số trong báo cáo dựa vào, và trường hợp chúng không còn đúng.",
             sections=[("", "", B["gioihan"])]),
    ]
    html = paged("Dự báo Revenue & COGS",
                 f"Báo cáo pipeline · kỳ dự báo {TEST_START.date()} → {TEST_END.date()} · huấn luyện {sales.index[0].date()} → {sales.index[-1].date()}", pages)
    (REPORTS / "pipeline_report.html").write_text(html, encoding="utf-8")
    print("wrote", REPORTS / "pipeline_report.html", f"{len(html) / 1e6:.1f} MB,", len(pages), "pages")
    print("bias 2021H2 %.1f, 2022 %.1f" % (b21, b22))


if __name__ == "__main__":
    main()
