"""Step 1: understand the inputs, reconcile them with the target, and write the EDA sections (outputs/eda_sections.json) used by 04_report.py."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from common import (DATA, HORIZON, OUT, PALETTE, PROMO_KEYS, SEQ_BLUE, TEST_END, TEST_START,
                    TET_DATES, build_features, load_promotions, load_sales, project_promotions)
from report import fig_html, layout, note, table_html, tiles

warnings.filterwarnings("ignore")
B, O, A, Y = PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]
facts: dict = {}

# ------------------------------------------------------------------ load
sales = load_sales()
sales["ratio"] = sales["COGS"] / sales["Revenue"]
rev = sales["Revenue"]
orders = pd.read_csv(DATA / "orders.csv", parse_dates=["order_date"])
items = pd.read_csv(DATA / "order_items.csv", low_memory=False)
products = pd.read_csv(DATA / "products.csv")
geo = pd.read_csv(DATA / "geography.csv")
promos = load_promotions()
web = pd.read_csv(DATA / "web_traffic.csv", parse_dates=["date"]).set_index("date")
inv = pd.read_csv(DATA / "inventory.csv", parse_dates=["snapshot_date"])
returns = pd.read_csv(DATA / "returns.csv", parse_dates=["return_date"])
reviews = pd.read_csv(DATA / "reviews.csv", parse_dates=["review_date"])
customers = pd.read_csv(DATA / "customers.csv", parse_dates=["signup_date"])
payments = pd.read_csv(DATA / "payments.csv")
shipments = pd.read_csv(DATA / "shipments.csv", parse_dates=["ship_date", "delivery_date"])

items["revenue"] = items["quantity"] * items["unit_price"]
it = (items.merge(products[["product_id", "price", "cogs", "category", "segment"]], on="product_id", how="left")
      .merge(orders[["order_id", "order_date", "zip", "order_status", "order_source", "device_type"]], on="order_id")
      .merge(geo[["zip", "region"]].drop_duplicates("zip"), on="zip", how="left"))
it["cogs_total"] = it["quantity"] * it["cogs"]
it["has_promo"] = it["promo_id"].notna()
it["price_ratio"] = it["unit_price"] / it["price"]
it["year"] = it["order_date"].dt.year

# ------------------------------------------------------------------ 1. problem
years = rev.groupby(rev.index.year).agg(["sum", "size"])
sec_problem = tiles([
    ("Dữ liệu huấn luyện", f"{len(rev):,} ngày", f"{rev.index.min():%d/%m/%Y} → {rev.index.max():%d/%m/%Y}, không thiếu ngày"),
    ("Cần dự báo", f"{HORIZON} ngày", f"{TEST_START:%d/%m/%Y} → {TEST_END:%d/%m/%Y} (≈18 tháng)"),
    ("Biến mục tiêu", "2", "Revenue và COGS theo ngày, mức toàn công ty"),
    ("Doanh thu TB/ngày 2022", f"{rev['2022'].mean() / 1e6:.2f} triệu", f"đỉnh 2016: {rev['2016'].mean() / 1e6:.2f} triệu/ngày"),
]) + """
<p><b>Phân loại bài toán.</b> Đầu ra theo ngày (độ chi tiết vận hành) nhưng tầm dự báo dài 18 tháng
(tầm chiến thuật – chiến lược). Hệ quả trực tiếp:</p>
<ul>
<li>Không dùng được độ trễ ngắn (hôm qua, tuần trước) – tại ngày dự báo thứ 500, giá trị gần nhất đã biết cách đó 500 ngày.</li>
<li>Mô hình phải dựa vào những gì <b>biết trước cho mọi ngày tương lai</b>: lịch, vị trí trong tháng, lễ Tết, lịch khuyến mãi lặp lại, và một ước lượng <b>mức nền</b> của giai đoạn tới.</li>
<li>Các bảng giao dịch (đơn hàng, traffic, tồn kho…) kết thúc ngày 31/12/2022 nên chỉ dùng để <b>hiểu</b> nhu cầu, không dùng làm biến đầu vào trực tiếp.</li>
</ul>"""

# ------------------------------------------------------------------ 2. data dictionary
def rng(s):
    return f"{s.min():%Y-%m-%d} → {s.max():%Y-%m-%d}"


dd = pd.DataFrame([
    ["sales.csv", len(sales), rng(sales.index), "Ngày", "<b>Biến mục tiêu</b>: Revenue, COGS theo ngày", "Mục tiêu"],
    ["orders.csv", len(orders), rng(orders.order_date), "Đơn hàng", "Ngày đặt, khách, trạng thái, thanh toán, thiết bị, nguồn đơn", "Phân rã / hiểu nhu cầu"],
    ["order_items.csv", len(items), "–", "Dòng đơn hàng", "Sản phẩm, số lượng, đơn giá thực bán, giảm giá, mã KM", "Đối soát mục tiêu, chuỗi theo danh mục"],
    ["products.csv", len(products), "–", "Sản phẩm", "Danh mục, phân khúc, size, màu, giá niêm yết, giá vốn", "Đối soát COGS, phân cấp"],
    ["promotions.csv", len(promos), f"{promos.start_date.min():%Y-%m-%d} → {promos.end_date.max():%Y-%m-%d}", "Chương trình KM", "Loại, mức giảm, ngày bắt đầu/kết thúc, danh mục áp dụng", "<b>Biến đầu vào</b> (ngoại suy được)"],
    ["web_traffic.csv", len(web), rng(web.index), "Ngày", "Sessions, visitors, page views, bounce rate, nguồn traffic", "Hiểu nhu cầu (không biết trước)"],
    ["inventory.csv", len(inv), rng(inv.snapshot_date), "Tháng × sản phẩm", "Tồn kho, nhập, bán, số ngày hết hàng, fill rate", "Hiểu ràng buộc cung"],
    ["customers.csv", len(customers), rng(customers.signup_date), "Khách hàng", "Thành phố, ngày đăng ký, giới tính, nhóm tuổi, kênh", "Hiểu tệp khách"],
    ["geography.csv", len(geo), "–", "Mã zip", "Thành phố, vùng, quận", "Phân rã theo vùng"],
    ["payments.csv", len(payments), "–", "Đơn hàng", "Phương thức, giá trị thanh toán, số kỳ trả góp", "Tham khảo"],
    ["shipments.csv", len(shipments), rng(shipments.ship_date), "Đơn hàng", "Ngày giao, ngày nhận, phí vận chuyển", "Tham khảo"],
    ["returns.csv", len(returns), rng(returns.return_date), "Lượt trả hàng", "Lý do, số lượng, tiền hoàn", "Tham khảo (không trừ vào Revenue)"],
    ["reviews.csv", len(reviews), rng(reviews.review_date), "Đánh giá", "Điểm, tiêu đề", "Tham khảo"],
], columns=["File", "Số dòng", "Khoảng thời gian", "Mỗi dòng là", "Nội dung", "Vai trò trong dự báo"])
sec_data = "<p>13 file đầu vào, tất cả kết thúc trước hoặc đúng ngày 31/12/2022.</p>" + table_html(dd, {"Số dòng": ",.0f"})

# ------------------------------------------------------------------ 3. reconciliation
daily = it.groupby("order_date").agg(rev=("revenue", "sum"), cogs=("cogs_total", "sum"), orders=("order_id", "nunique"),
                                     qty=("quantity", "sum"), promo_share=("has_promo", "mean"),
                                     price_ratio=("price_ratio", "mean"),
                                     discount=("discount_amount", "sum")).reindex(sales.index)
rec_rev = float((daily.rev - sales.Revenue).abs().max())
rec_cogs = float((daily.cogs - sales.COGS).abs().max())
status = orders.order_status.value_counts(normalize=True)
facts["reconcile_max_abs_diff"] = {"revenue": rec_rev, "cogs": rec_cogs}
sec_recon = f"""
<p>Tái tạo biến mục tiêu từ dữ liệu giao dịch để biết chính xác mình đang dự báo cái gì:</p>
<ul>
<li><code>Revenue(ngày) = Σ quantity × unit_price</code> của <b>mọi</b> đơn đặt trong ngày – sai lệch lớn nhất so với sales.csv: <b>{rec_rev:,.2f}</b>.</li>
<li><code>COGS(ngày) = Σ quantity × products.cogs</code> – sai lệch lớn nhất: <b>{rec_cogs:,.2f}</b>.</li>
</ul>
{note(f'''<b>Ý nghĩa.</b> Revenue là giá trị đặt hàng gộp theo <b>ngày đặt</b>, tính cả đơn bị huỷ ({status.get("cancelled", 0):.1%} số đơn)
và đơn trả lại ({status.get("returned", 0):.1%}); không trừ <code>discount_amount</code>. Vì vậy trạng thái đơn, giao hàng, trả hàng
<b>không ảnh hưởng</b> tới mục tiêu. <code>unit_price</code> đã là giá sau khuyến mãi, nên khuyến mãi tác động lên Revenue qua giá bán,
còn COGS tính theo giá vốn cố định của sản phẩm – khuyến mãi sâu làm COGS/Revenue tăng vọt.''')}"""

# ------------------------------------------------------------------ 4. series overview
fig = go.Figure()
fig.add_scatter(x=rev.index, y=rev.values, name="Doanh thu ngày", line=dict(color=SEQ_BLUE[1], width=1))
fig.add_scatter(x=rev.index, y=rev.rolling(30, center=True).mean(), name="Trung bình 30 ngày", line=dict(color=B, width=2))
fig.add_scatter(x=rev.index, y=rev.rolling(365, center=True).mean(), name="Trung bình 365 ngày", line=dict(color=O, width=2))
layout(fig, "Doanh thu theo ngày, 2012–2022", 420, "Revenue")
f1 = fig_html(fig)

yr = sales.groupby(sales.index.year).agg(Revenue=("Revenue", "sum"), COGS=("COGS", "sum"), days=("Revenue", "size"))
yr = yr[yr.days >= 365]
fig = go.Figure()
fig.add_bar(x=yr.index, y=yr.Revenue, name="Revenue", marker_color=B)
fig.add_bar(x=yr.index, y=yr.COGS, name="COGS", marker_color=O)
layout(fig, "Tổng Revenue và COGS theo năm (2012 chỉ có nửa năm nên bỏ)", 340, "Tổng năm")
fig.update_layout(bargap=0.25, bargroupgap=0.06)
fig.update_xaxes(dtick=1)
f2 = fig_html(fig)

ya = it.groupby("year").agg(orders=("order_id", "nunique"), qty=("quantity", "sum"), rev=("revenue", "sum"),
                            promo=("has_promo", "mean"))
ya["aov"] = ya.rev / ya.orders
ya["unit_price"] = ya.rev / ya.qty
wy = web.groupby(web.index.year).sessions.sum()
ya["sessions"] = wy
ya["conversion"] = ya.orders / ya.sessions
idx = ya.loc[2013:, ["orders", "aov", "sessions", "conversion"]]
idx = idx / idx.loc[2013] * 100
fig = go.Figure()
for c, lab, col in [("orders", "Số đơn hàng", B), ("aov", "Giá trị TB mỗi đơn", O), ("sessions", "Lượt truy cập web", A),
                    ("conversion", "Tỷ lệ chuyển đổi (đơn / lượt truy cập)", Y)]:
    fig.add_scatter(x=idx.index, y=idx[c], name=lab, mode="lines+markers", line=dict(color=col, width=2), marker=dict(size=8))
layout(fig, "Phân rã doanh thu theo năm – chỉ số, 2013 = 100", 380, "Chỉ số (2013 = 100)")
fig.update_xaxes(dtick=1)
f3 = fig_html(fig)
drop19 = ya.rev[2019] / ya.rev[2018] - 1
ord19 = ya.orders[2019] / ya.orders[2018] - 1
aov_cagr = (ya.aov[2022] / ya.aov[2013]) ** (1 / 9) - 1
lvl = {y: float(rev[str(y)].mean()) for y in range(2019, 2023)}
facts.update(drop_2019=drop19, orders_drop_2019=ord19, aov_cagr=aov_cagr, level_2019_2022=lvl)
sec_series = f1 + f2 + f"""
<p>Chuỗi có ba giai đoạn: tăng tới 2016, đi ngang 2017–2018, rồi <b>gãy mức năm 2019</b> (doanh thu {drop19:+.0%} so với 2018)
và ổn định quanh 1,04–1,17 tỷ/năm từ đó. Biến động theo mùa rất mạnh và lặp lại đều qua các năm.</p>""" + f3 + note(
    f"""<b>Nguyên nhân cú gãy 2019.</b> Số đơn hàng giảm {-ord19:.0%} trong khi lượt truy cập web vẫn tăng đều – tức tỷ lệ chuyển đổi sụp
    (từ {ya.conversion[2018]:.2%} xuống {ya.conversion[2019]:.2%}), không phải do mất traffic hay do COVID (2020). Giá trị mỗi đơn tăng đều
    khoảng {aov_cagr:.1%}/năm. Với mô hình: <b>mức nền là thành phần khó nhất và không suy ra được từ lịch</b>; mùa vụ thì ổn định.
    Dữ liệu trước 2019 vẫn hữu ích để học <i>hình dạng</i> mùa vụ nếu đã chuẩn hoá theo mức của từng năm.""", warn=True)

# ------------------------------------------------------------------ 5. seasonality
norm = rev / rev.groupby(rev.index.year).transform("mean")
full = norm[(norm.index.year >= 2013)]
mp = full.groupby([full.index.year, full.index.month]).mean().unstack(0)
fig = go.Figure()
for i, y in enumerate(mp.columns):
    odd = y % 2 == 1
    fig.add_scatter(x=mp.index, y=mp[y], name="Năm lẻ" if odd else "Năm chẵn", legendgroup=str(odd),
                    showlegend=y in (2013, 2014), mode="lines", line=dict(color=O if odd else B, width=1.6),
                    hovertemplate=f"{y}: %{{y:.2f}}<extra></extra>")
layout(fig, "Hồ sơ mùa vụ theo tháng, mỗi đường là một năm (doanh thu ÷ trung bình năm)", 380, "Chỉ số mùa vụ", "Tháng")
fig.update_xaxes(dtick=1)
f_month = fig_html(fig)

dow = norm.groupby(norm.index.dayofweek).mean()
fig = go.Figure(go.Bar(x=["T2", "T3", "T4", "T5", "T6", "T7", "CN"], y=dow.values, marker_color=B,
                       hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
layout(fig, "Theo thứ trong tuần", 300, "Chỉ số (1 = trung bình)")
fig.update_yaxes(range=[0.8, 1.15])
fig.update_layout(hovermode="closest", bargap=0.3)
f_dow = fig_html(fig)

mnorm = rev / rev.groupby([rev.index.year, rev.index.month]).transform("mean")
dom = mnorm.groupby(mnorm.index.day).mean()
fig = go.Figure(go.Bar(x=dom.index, y=dom.values, marker_color=B, hovertemplate="Ngày %{x}: %{y:.2f}<extra></extra>"))
layout(fig, "Theo ngày trong tháng (doanh thu ÷ trung bình tháng đó)", 300, "Chỉ số (1 = trung bình)", "Ngày trong tháng")
fig.update_layout(hovermode="closest", bargap=0.25)
fig.update_xaxes(dtick=2)
f_dom = fig_html(fig)

hm = norm.groupby([norm.index.month, norm.index.day]).mean().unstack()
fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=[f"Th{m}" for m in hm.index],
                           colorscale=[[i / 6, c] for i, c in enumerate(SEQ_BLUE)], xgap=2, ygap=2,
                           colorbar=dict(title="Chỉ số", thickness=12),
                           hovertemplate="%{y}, ngày %{x}: %{z:.2f}<extra></extra>"))
layout(fig, "Bản đồ nhiệt tháng × ngày trong tháng (doanh thu ÷ trung bình năm)", 400, "", "Ngày trong tháng")
fig.update_layout(hovermode="closest")
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(dtick=1)
f_heat = fig_html(fig)

peak_m = mp.mean(axis=1)
aug = mp.loc[8]
facts["seasonality"] = {"month_index": peak_m.round(3).to_dict(), "dow_index": dow.round(3).tolist(),
                        "dom_index_last": float(dom.iloc[-1]), "dom_index_min": float(dom.min()),
                        "aug_odd": float(aug[aug.index % 2 == 1].mean()), "aug_even": float(aug[aug.index % 2 == 0].mean())}
sec_season = f_month + f"""
<p>Mùa cao điểm tháng 4–6 (chỉ số ≈ {peak_m[[4, 5, 6]].mean():.2f}), thấp điểm tháng 11–1 (≈ {peak_m[[11, 12, 1]].mean():.2f}) – chênh nhau khoảng
{peak_m[[4, 5, 6]].mean() / peak_m[[11, 12, 1]].mean():.1f} lần. <b>Tháng 8 tách thành hai nhánh</b>: năm chẵn ≈ {facts['seasonality']['aug_even']:.2f},
năm lẻ ≈ {facts['seasonality']['aug_odd']:.2f} – trùng với chương trình Urban Blowout chỉ chạy năm lẻ (xem mục khuyến mãi).</p>
<div class="grid2">{f_dow}{f_dom}</div>
<p>Hiệu ứng thứ trong tuần yếu (±9%: cao nhất thứ Tư, thấp nhất thứ Bảy). Hiệu ứng <b>vị trí trong tháng rất mạnh</b>: doanh thu dồn vào
4 ngày cuối và 2 ngày đầu tháng (gấp {dom.iloc[-1]:.2f} lần trung bình vào ngày cuối), chạm đáy vào ngày 4 ({dom.min():.2f}) rồi hồi dần.
Đây là đặc trưng quan trọng nhất ở mức ngày – cần biến "số ngày đến cuối tháng" chứ không chỉ "ngày trong tháng" vì tháng có 28–31 ngày.</p>""" + f_heat

# ------------------------------------------------------------------ 6. promotions
promos_all = project_promotions(promos)
feat = build_features(sales.index, promos)
rows = []
for stem, key in PROMO_KEYS.items():
    g = promos[promos.key == key]
    m = feat[f"promo_{key}"] == 1
    li = it[it.promo_id.isin(g.promo_id)]
    win = it[it.order_date.isin(sales.index[m])]
    rows.append({
        "Chương trình": stem, "Cửa sổ": f"{g.start_date.dt.strftime('%d/%m').mode()[0]} → {g.end_date.dt.strftime('%d/%m').mode()[0]}",
        "Tần suất": "Năm lẻ" if all(y % 2 for y in g.start_date.dt.year) else "Hằng năm",
        "Phạm vi": g.applicable_category.dropna().iloc[0] if g.applicable_category.notna().any() else "Tất cả",
        "Giảm": f"{g.discount_value.iloc[0]:.0f}{'%' if g.promo_type.iloc[0] == 'percentage' else ' (cố định)'}",
        "Dòng đơn dùng KM (%)": win.has_promo.mean() * 100,
        "Giá bán / giá niêm yết": li.price_ratio.mean(),
        "COGS / Revenue trong cửa sổ": sales.COGS[m].sum() / sales.Revenue[m].sum(),
    })
ptab = pd.DataFrame(rows)
base_ratio = sales.COGS[feat.promo_n_active == 0].sum() / sales.Revenue[feat.promo_n_active == 0].sum()
start_jitter = promos.groupby("key").start_date.apply(lambda s: s.dt.dayofyear.max() - s.dt.dayofyear.min()).max()

# Aug profile odd vs even: index vs mean of June 1-20 (no-promo stretch of same year)
def window_profile(lo, hi):
    out = {}
    for y in range(2013, 2023):
        seg = rev[f"{y}-{lo}":f"{y}-{hi}"]
        out[y] = pd.Series(seg.values / rev[str(y)].mean(), index=pd.to_datetime("2001-" + seg.index.strftime("%m-%d")))
    return pd.DataFrame(out)


wp = window_profile("07-01", "09-30").rolling(5, center=True, min_periods=1).mean()
fig = go.Figure()
fig.add_scatter(x=wp.index, y=wp[[c for c in wp if c % 2 == 0]].mean(axis=1), name="Năm chẵn (không có Urban Blowout)", line=dict(color=B, width=2))
fig.add_scatter(x=wp.index, y=wp[[c for c in wp if c % 2 == 1]].mean(axis=1), name="Năm lẻ (Urban Blowout 30/07 → 02/09)", line=dict(color=O, width=2))
fig.add_vrect(x0="2001-07-30", x1="2001-09-02", fillcolor="#efefef", opacity=0.6, line_width=0, layer="below")
layout(fig, "Doanh thu tháng 7–9: năm chẵn so với năm lẻ (÷ trung bình năm, làm mượt 5 ngày)", 360, "Chỉ số", "")
fig.update_xaxes(tickformat="%d/%m", dtick=14 * 86400000, hoverformat="%d/%m")
f_urban = fig_html(fig)
facts["promo_table"] = ptab.round(3).to_dict("records")
facts["base_cogs_ratio_no_promo"] = float(base_ratio)
sec_promo = f"""
<p>50 chương trình trong 10 năm, thực chất là <b>6 chương trình lặp lại theo lịch cố định</b> (ngày bắt đầu lệch nhau tối đa {start_jitter} ngày giữa các năm).
Vì vậy lịch khuyến mãi 2023–2024 ngoại suy được: 2023 (năm lẻ) có đủ 6 chương trình, nửa đầu 2024 có Spring Sale và Mid-Year Sale.</p>
{table_html(ptab, {"Dòng đơn dùng KM (%)": ".1f", "Giá bán / giá niêm yết": ".2f", "COGS / Revenue trong cửa sổ": ".3f"})}
<p>Ngoài khuyến mãi, COGS/Revenue ≈ {base_ratio:.3f}. Urban Blowout bán Streetwear ở khoảng nửa giá niêm yết: sản lượng không tăng tương ứng
nên <b>Revenue tháng 8 năm lẻ giảm mạnh</b> còn COGS vượt Revenue.</p>{f_urban}"""

# ------------------------------------------------------------------ 7. Tet & holidays
base = rev.rolling(61, center=True).median()
rel = rev / base
ev = {}
for t in TET_DATES:
    if rev.index.min() + pd.Timedelta(days=60) < t < rev.index.max() - pd.Timedelta(days=60):
        seg = rel[t - pd.Timedelta(days=21): t + pd.Timedelta(days=21)]
        ev[t.year] = pd.Series(seg.values, index=range(-21, 22))
ev = pd.DataFrame(ev)
fig = go.Figure()
fig.add_scatter(x=ev.index, y=ev.mean(axis=1), name="Quanh mùng 1 Tết (TB 10 năm)", line=dict(color=B, width=2))
fig.add_hline(y=1, line=dict(color="#c2c2c2", width=1, dash="dot"))
layout(fig, "Doanh thu quanh Tết so với mức nền 61 ngày (trung bình 10 năm; 1 = bằng mức nền)", 340, "Doanh thu ÷ trung vị 61 ngày", "Số ngày so với mùng 1 Tết")
fig.update_layout(showlegend=False)
fig.update_yaxes(range=[0.5, 1.5])
f_tet = fig_html(fig)
hol = {}
for name, md in [("Tết Dương lịch 01/01", "01-01"), ("30/04", "04-30"), ("01/05", "05-01"), ("02/09", "09-02"),
                 ("11/11", "11-11"), ("12/12", "12-12")]:
    hol[name] = float(rel[rel.index.strftime("%m-%d") == md].mean())
tet_week = float(ev.loc[-3:7].mean().mean())
facts["tet_week_index"] = tet_week
facts["holiday_index"] = hol
sec_tet = f_tet + f"""
<p>Trong tuần Tết (−3 đến +7 ngày) doanh thu bằng {tet_week:.2f} lần mức nền – đường gần như phẳng quanh 1, không có cú sụt
trong kỳ nghỉ hay cú tăng mua sắm trước Tết. Các gợn nhỏ là hiệu ứng cuối tháng còn sót lại sau khi lấy trung bình. Các ngày lễ dương lịch so với mức nền:
{", ".join(f"{k}: {v:.2f}" for k, v in hol.items())} – những ngày đầu/cuối tháng (01/01, 30/04, 01/05) cao là do vị trí trong tháng chứ không phải do lễ.
Kết luận: <b>Tết và lễ không phải động lực chính</b> của chuỗi này; vẫn giữ biến Tết trong mô hình để mô hình tự quyết định.</p>"""

# ------------------------------------------------------------------ 8. COGS ratio
mr = sales.resample("MS").sum()
mr["ratio"] = mr.COGS / mr.Revenue
mr = mr["2013":]
piv = mr.groupby([mr.index.month, mr.index.year % 2]).ratio.mean().unstack()
fig = go.Figure()
fig.add_scatter(x=piv.index, y=piv[0], name="Năm chẵn", mode="lines+markers", line=dict(color=B, width=2), marker=dict(size=8))
fig.add_scatter(x=piv.index, y=piv[1], name="Năm lẻ", mode="lines+markers", line=dict(color=O, width=2), marker=dict(size=8))
layout(fig, "COGS / Revenue theo tháng (trung bình 2013–2022)", 340, "COGS / Revenue", "Tháng")
fig.update_xaxes(dtick=1)
f_ratio = fig_html(fig)
yr_ratio = (yr.COGS / yr.Revenue)
ratio_np = sales[feat.promo_n_active == 0].groupby(sales[feat.promo_n_active == 0].index.year).apply(lambda d: d.COGS.sum() / d.Revenue.sum())
fig = go.Figure()
fig.add_scatter(x=yr_ratio.index, y=yr_ratio.values, name="Cả năm", mode="lines+markers", line=dict(color=B, width=2), marker=dict(size=8))
fig.add_scatter(x=ratio_np.index[1:], y=ratio_np.values[1:], name="Chỉ những ngày không có KM", mode="lines+markers", line=dict(color=O, width=2), marker=dict(size=8))
layout(fig, "COGS / Revenue theo năm", 340, "COGS / Revenue")
fig.update_xaxes(dtick=1)
f_ratio_y = fig_html(fig)
facts["cogs_ratio_by_year"] = yr_ratio.round(4).to_dict()
facts["cogs_ratio_nopromo_by_year"] = ratio_np.round(4).to_dict()
sec_cogs = f"""<div class="grid2">{f_ratio}{f_ratio_y}</div>
<p>Tỷ lệ COGS/Revenue có cấu trúc rất rõ theo lịch khuyến mãi: ≈0,80 khi không có KM, tăng trong các đợt giảm giá, gần 1,0 vào tháng 12
(Year-End Sale 20%) và vượt 1,3 vào tháng 8 năm lẻ. Tỷ lệ gần như không phụ thuộc thứ trong tuần. Từ 2021 biên lợi nhuận nền mỏng dần
(tỷ lệ ngày không KM: {ratio_np[2020]:.3f} → {ratio_np[2022]:.3f}). Vì ổn định hơn nhiều so với mức doanh thu, dự báo <b>tỷ lệ</b> rồi nhân với Revenue
là một phương án đáng thử cho COGS, bên cạnh dự báo COGS trực tiếp.</p>"""

# ------------------------------------------------------------------ 9. drivers / correlation
dl = np.log(rev / rev.groupby(rev.index.year).transform("mean"))


def eta2(x: pd.Series, y: pd.Series = dl) -> float:
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    if pd.api.types.is_numeric_dtype(d.x) and d.x.nunique() > 40:
        d["x"] = pd.qcut(d.x, 20, duplicates="drop")
    g = d.groupby("x", observed=True).y
    return float((g.transform("mean") - d.y.mean()).pow(2).sum() / (d.y - d.y.mean()).pow(2).sum())


web_n = web[["sessions", "unique_visitors", "page_views", "bounce_rate", "avg_session_duration_sec"]]
web_n = web_n / web_n.groupby(web_n.index.year).transform("mean")
dn = daily / daily.groupby(daily.index.year).transform("mean")
cands = [
    ("Số đơn hàng trong ngày", dn.orders, False), ("Số lượng sản phẩm bán", dn.qty, False),
    ("Tỷ lệ dòng đơn dùng KM", daily.promo_share, False), ("Giá bán / giá niêm yết (TB ngày)", daily.price_ratio, False),
    ("Web: sessions", web_n.sessions, False), ("Web: page views", web_n.page_views, False),
    ("Web: bounce rate", web_n.bounce_rate, False), ("Web: thời lượng phiên", web_n.avg_session_duration_sec, False),
    ("Web: nguồn traffic chính", web.traffic_source, False),
    ("Tháng", feat.month, True), ("Ngày trong năm (20 nhóm)", feat.doy, True), ("Số ngày đến cuối tháng", feat.days_to_month_end, True),
    ("Vị trí quanh ranh giới tháng", feat.month_edge, True), ("Ngày trong tháng", feat.day, True), ("Thứ trong tuần", feat.dow, True),
    ("Tháng × năm lẻ/chẵn", feat.month * 2 + feat.odd_year, True), ("Số KM đang chạy", feat.promo_n_active, True),
    ("Mức giảm giá đang chạy", feat.promo_discount_pct, True), ("Tuần Tết", feat.tet_week, True), ("Ngày lễ cố định", feat.is_holiday, True),
]
ct = pd.DataFrame([(n, eta2(x), k) for n, x, k in cands], columns=["var", "eta2", "known"]).sort_values("eta2")
fig = go.Figure()
for known, lab, col in [(True, "Biết trước cho tương lai (dùng được làm biến đầu vào)", B), (False, "Không biết trước (chỉ để hiểu nhu cầu)", O)]:
    d = ct[ct.known == known]
    fig.add_bar(y=d["var"], x=d.eta2 * 100, orientation="h", name=lab, marker_color=col,
                text=[f"{v:.0f}%" for v in d.eta2 * 100], textposition="outside", textfont=dict(color="#191919"),
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>")
layout(fig, "Mỗi biến riêng lẻ giải thích được bao nhiêu % biến động doanh thu ngày (đã khử mức năm, thang log)", 640, "", "% phương sai giải thích được (η²)")
fig.update_layout(hovermode="closest", bargap=0.3, yaxis=dict(categoryorder="array", categoryarray=ct["var"].tolist()),
                  margin=dict(l=250, r=50))
fig.update_xaxes(showgrid=True, gridcolor="#e7e7e7", range=[0, 105])
fig.update_yaxes(showgrid=False)
f_corr = fig_html(fig)
# lag usability
s_sess = web_n.sessions.reindex(rev.index)
lagcorr = {l: float(dl.corr(np.log(s_sess).shift(l))) for l in (0, 7, 364, HORIZON)}
facts["eta2"] = ct.set_index("var").eta2.round(3).to_dict()
facts["sessions_lag_corr"] = lagcorr
two = pd.concat([feat.month.astype(str) + "_" + feat.odd_year.astype(str), feat.month_edge.astype(str)], axis=1).agg("|".join, axis=1)
eta_combo = eta2(two)
facts["eta2_month_parity_x_edge"] = eta_combo
sec_corr = f_corr + f"""
<p>Cách đọc: η² là phần biến động của log(doanh thu ngày ÷ trung bình năm) mà một biến tự nó giải thích được (biến số được chia 20 nhóm,
nên bắt được cả quan hệ phi tuyến).</p>
<ul>
<li><b>Số đơn hàng</b> gần như quyết định doanh thu, nhưng nó là "cùng một thứ" với mục tiêu và không biết trước.</li>
<li><b>Traffic web</b> có tương quan vừa phải (log sessions với log doanh thu: {lagcorr[0]:.2f} cùng ngày), nhưng tương quan khi trễ 364 ngày cũng
là {lagcorr[364]:.2f} và đổi dấu thành {lagcorr[HORIZON]:.2f} khi trễ {HORIZON} ngày (lệch nửa chu kỳ mùa) – tức traffic chỉ mang lại thông tin mùa vụ chung mà lịch đã có,
không có giá trị dự báo riêng; bounce rate, thời lượng phiên và nguồn traffic gần như không liên quan.</li>
<li>Trong nhóm biết trước, <b>mùa trong năm</b> (tháng / ngày trong năm) và <b>vị trí trong tháng</b> là hai nguồn thông tin chính. Riêng tổ hợp
"tháng × năm chẵn/lẻ × vị trí quanh ranh giới tháng" đã giải thích {eta_combo:.0%} biến động.</li>
<li>Thứ trong tuần, Tết và ngày lễ đóng góp rất nhỏ.</li>
</ul>"""

# ------------------------------------------------------------------ 10. breakdowns
def share_fig(col, title, order=None):
    g = it[it.year >= 2013].groupby(["year", col]).revenue.sum().unstack().fillna(0)
    g = g[order or g.sum().sort_values(ascending=False).index]
    sh = g.div(g.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for i, c in enumerate(sh.columns):
        fig.add_bar(x=sh.index, y=sh[c], name=str(c), marker_color=PALETTE[i], marker_line=dict(color="#fff", width=2),
                    hovertemplate=f"{c}: %{{y:.1f}}%<extra></extra>")
    layout(fig, title, 340, "% doanh thu")
    fig.update_layout(barmode="stack", bargap=0.25, margin=dict(b=70),
                      legend=dict(orientation="h", x=0, xanchor="left", y=-0.12, yanchor="top", traceorder="normal"))
    fig.update_xaxes(dtick=1)
    return fig_html(fig), sh


f_cat, sh_cat = share_fig("category", "Cơ cấu doanh thu theo danh mục")
f_reg, sh_reg = share_fig("region", "Cơ cấu doanh thu theo vùng")
f_src, sh_src = share_fig("order_source", "Cơ cấu doanh thu theo nguồn đơn")
f_dev, sh_dev = share_fig("device_type", "Cơ cấu doanh thu theo thiết bị")
catd = it.groupby(["order_date", "category"]).revenue.sum().unstack().fillna(0)
catn = catd / catd.groupby(catd.index.year).transform("mean")
catm = catn["2013":].groupby(catn["2013":].index.month).mean()
fig = go.Figure()
for i, c in enumerate(sh_cat.columns):
    fig.add_scatter(x=catm.index, y=catm[c], name=c, mode="lines", line=dict(color=PALETTE[i], width=2))
layout(fig, "Hồ sơ mùa vụ theo tháng của từng danh mục (÷ trung bình năm của danh mục)", 340, "Chỉ số mùa vụ", "Tháng")
fig.update_xaxes(dtick=1)
f_catseason = fig_html(fig)
facts["category_share_2022"] = sh_cat.loc[2022].round(1).to_dict()
facts["region_share_2022"] = sh_reg.loc[2022].round(1).to_dict()
sec_break = f"""<div class="grid2">{f_cat}{f_reg}</div><div class="grid2">{f_src}{f_dev}</div>
<p>Cơ cấu theo vùng, nguồn đơn và thiết bị gần như không đổi. Cơ cấu danh mục <b>dịch chuyển chậm</b>: Streetwear tăng từ {sh_cat.loc[2013, 'Streetwear']:.0f}% lên
{sh_cat.loc[2022, 'Streetwear']:.0f}%, Outdoor giảm từ {sh_cat.loc[2013, 'Outdoor']:.0f}% xuống {sh_cat.loc[2022, 'Outdoor']:.0f}%. Cú gãy 2019 xảy ra ở mọi danh mục, vùng và kênh –
không có "mảng" nào giải thích riêng được.</p>{f_catseason}
<p>Hàm ý cho chiến lược phân cấp: tách theo danh mục có ích ở chỗ mỗi danh mục có mùa vụ và khuyến mãi riêng (Urban Blowout chỉ cho Streetwear,
Rural Special chỉ cho Outdoor), nhưng vì một danh mục chiếm 80% nên lợi ích so với dự báo trực tiếp trên tổng sẽ hạn chế.
Tách tới mức sản phẩm ({products.product_id.nunique():,} mã, trung bình {len(items) / products.product_id.nunique() / len(rev):.2f} dòng đơn/mã/ngày) là quá thưa cho tầm 18 tháng.</p>"""

# ------------------------------------------------------------------ 11. operations
ops = pd.DataFrame({
    "Số đơn": orders.groupby(orders.order_date.dt.year).size(),
    "Huỷ (%)": orders.groupby(orders.order_date.dt.year).order_status.apply(lambda s: (s == "cancelled").mean() * 100),
    "Trả hàng (%)": orders.groupby(orders.order_date.dt.year).order_status.apply(lambda s: (s == "returned").mean() * 100),
    "Điểm đánh giá TB": reviews.groupby(reviews.review_date.dt.year).rating.mean(),
    "Fill rate TB": inv.groupby(inv.snapshot_date.dt.year).fill_rate.mean(),
    "Mã hàng có hết hàng trong tháng (%)": inv.groupby(inv.snapshot_date.dt.year).stockout_flag.mean() * 100,
    "Khách mới đăng ký": customers.groupby(customers.signup_date.dt.year).size(),
}).loc[2012:2022]
ops.index.name = "Năm"
ship = shipments.merge(orders[["order_id", "order_date"]], on="order_id")
ops["Ngày giao TB"] = ship.assign(d=(ship.delivery_date - ship.order_date).dt.days).groupby(ship.order_date.dt.year).d.mean()
inv_m = inv.groupby("snapshot_date").agg(stockout=("stockout_flag", "mean"), fill=("fill_rate", "mean"))
mrev = rev.resample("ME").sum()
mrev_n = mrev / mrev.groupby(mrev.index.year).transform("mean")
c_stock = float(mrev_n.corr(inv_m.stockout.reindex(mrev.index)))
facts["monthly_corr_rev_stockout"] = c_stock
sec_ops = table_html(ops.reset_index(), {"Năm": ".0f", "Số đơn": ",.0f", "Huỷ (%)": ".1f", "Trả hàng (%)": ".1f", "Điểm đánh giá TB": ".2f",
                                           "Fill rate TB": ".3f", "Mã hàng có hết hàng trong tháng (%)": ".1f",
                                           "Khách mới đăng ký": ",.0f", "Ngày giao TB": ".1f"}) + f"""
<p>Các chỉ số vận hành (tỷ lệ huỷ, trả hàng, điểm đánh giá, thời gian giao, fill rate) hầu như không đổi quanh năm 2019, nên không giải thích
được cú gãy mức. Tương quan theo tháng giữa doanh thu (đã khử mức năm) và tỷ lệ mã hàng hết hàng là {c_stock:+.2f}.
Những bảng này không đưa vào mô hình vì không có giá trị tương lai và không tác động tới cách tính mục tiêu.</p>"""

# ------------------------------------------------------------------ 12. conclusions
sec_conc = f"""
<div class="tblwrap"><table><thead><tr><th>Phát hiện</th><th>Quyết định cho mô hình</th></tr></thead><tbody>
<tr><td>Tầm dự báo {HORIZON} ngày, mọi bảng phụ kết thúc 31/12/2022</td><td>Chỉ dùng biến biết trước: lịch, vị trí trong tháng, Tết/lễ, lịch KM ngoại suy. Không dùng lag ngắn.</td></tr>
<tr><td>Mức nền gãy năm 2019, sau đó đi ngang; mùa vụ ổn định cả 10 năm</td><td>Tách bài toán thành <b>mức nền × hình dạng mùa vụ</b>. Hình dạng học từ toàn bộ lịch sử (đã chuẩn hoá theo năm); mức nền ước lượng từ dữ liệu gần nhất.</td></tr>
<tr><td>Đỉnh cuối tháng/đầu tháng rất mạnh, phi tuyến</td><td>Biến "số ngày đến cuối tháng", "vị trí quanh ranh giới tháng"; ưu tiên mô hình cây (gradient boosting).</td></tr>
<tr><td>Tháng 8 và biên lợi nhuận khác nhau giữa năm chẵn/lẻ do Urban Blowout, Rural Special</td><td>Biến năm chẵn/lẻ và cờ từng chương trình KM (kèm ngày thứ mấy / còn mấy ngày).</td></tr>
<tr><td>COGS/Revenue có cấu trúc theo KM, ổn định hơn mức doanh thu</td><td>So sánh hai cách: dự báo COGS trực tiếp và dự báo tỷ lệ × Revenue.</td></tr>
<tr><td>Streetwear chiếm 80%+, cơ cấu danh mục dịch chuyển chậm</td><td>Thử phân cấp ở mức danh mục (4 chuỗi) rồi cộng lại; không xuống mức sản phẩm.</td></tr>
<tr><td>Chuỗi lệch phải, biến động tỷ lệ với mức</td><td>Mô hình nhân tính (log hoặc tỷ lệ so với mức năm); đánh giá bằng RMSE là chính, kèm MAE, MAPE, WAPE.</td></tr>
<tr><td>Chỉ có 4 năm sau cú gãy</td><td>Backtest với tầm {HORIZON} ngày ở nhiều điểm gốc; fold chứa năm 2019 báo cáo riêng vì không mô hình nào đoán được cú gãy.</td></tr>
</tbody></table></div>"""

(OUT / "eda_sections.json").write_text(json.dumps({
    "problem": sec_problem, "data": sec_data, "recon": sec_recon, "series": sec_series, "season": sec_season,
    "promo": sec_promo, "tet": sec_tet, "cogs": sec_cogs, "corr": sec_corr, "break": sec_break, "ops": sec_ops,
    "conc": sec_conc}, ensure_ascii=False), encoding="utf-8")
(OUT / "eda_facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
# category-level daily series for the hierarchical strategy
cat_rev = catd.reindex(sales.index).fillna(0)
cat_cogs = it.groupby(["order_date", "category"]).cogs_total.sum().unstack().reindex(sales.index).fillna(0)
cat_rev.add_prefix("Revenue__").join(cat_cogs.add_prefix("COGS__")).to_csv(OUT / "category_daily.csv")
print(json.dumps(facts, indent=1, ensure_ascii=False, default=float))
print("wrote", OUT / "eda_sections.json")
