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
    ("Training data", f"{len(rev):,} days", f"{rev.index.min():%Y-%m-%d} → {rev.index.max():%Y-%m-%d}, no missing days"),
    ("To forecast", f"{HORIZON} days", f"{TEST_START:%Y-%m-%d} → {TEST_END:%Y-%m-%d} (≈18 months)"),
    ("Target variables", "2", "Daily Revenue and COGS, company-wide"),
    ("Mean revenue/day 2022", f"{rev['2022'].mean() / 1e6:.2f}M", f"2016 peak: {rev['2016'].mean() / 1e6:.2f}M/day"),
]) + """
<p><b>Problem type.</b> The output is daily (operational granularity) but the forecast horizon is 18 months long
(a tactical to strategic horizon). Direct consequences:</p>
<ul>
<li>Short lags (yesterday, last week) cannot be used: on forecast day 500, the latest known value is 500 days old.</li>
<li>The model must rely on what is <b>known in advance for every future day</b>: the calendar, position in the month, Tet and public holidays, the recurring promotion schedule, and an estimate of the <b>base level</b> of the coming period.</li>
<li>The transaction tables (orders, traffic, inventory…) end on 2022-12-31, so they are used only to <b>understand</b> demand, not as direct model inputs.</li>
</ul>"""

# ------------------------------------------------------------------ 2. data dictionary
def rng(s):
    return f"{s.min():%Y-%m-%d} → {s.max():%Y-%m-%d}"


dd = pd.DataFrame([
    ["sales.csv", len(sales), rng(sales.index), "Day", "<b>Target variables</b>: daily Revenue and COGS", "Target"],
    ["orders.csv", len(orders), rng(orders.order_date), "Order", "Order date, customer, status, payment, device, order source", "Decomposition / understanding demand"],
    ["order_items.csv", len(items), "–", "Order line", "Product, quantity, actual selling price, discount, promo code", "Target reconciliation, category-level series"],
    ["products.csv", len(products), "–", "Product", "Category, segment, size, colour, list price, unit cost", "COGS reconciliation, hierarchy"],
    ["promotions.csv", len(promos), f"{promos.start_date.min():%Y-%m-%d} → {promos.end_date.max():%Y-%m-%d}", "Promotion", "Type, discount, start/end dates, applicable category", "<b>Model input</b> (can be extrapolated)"],
    ["web_traffic.csv", len(web), rng(web.index), "Day", "Sessions, visitors, page views, bounce rate, traffic source", "Understanding demand (not known in advance)"],
    ["inventory.csv", len(inv), rng(inv.snapshot_date), "Month × product", "Stock on hand, received, sold, stockout days, fill rate", "Understanding supply constraints"],
    ["customers.csv", len(customers), rng(customers.signup_date), "Customer", "City, signup date, gender, age group, channel", "Understanding the customer base"],
    ["geography.csv", len(geo), "–", "Zip code", "City, region, district", "Regional breakdown"],
    ["payments.csv", len(payments), "–", "Order", "Method, payment value, number of instalments", "Reference"],
    ["shipments.csv", len(shipments), rng(shipments.ship_date), "Order", "Ship date, delivery date, shipping fee", "Reference"],
    ["returns.csv", len(returns), rng(returns.return_date), "Return", "Reason, quantity, refund amount", "Reference (not deducted from Revenue)"],
    ["reviews.csv", len(reviews), rng(reviews.review_date), "Review", "Rating, title", "Reference"],
], columns=["File", "Rows", "Date range", "One row per", "Contents", "Role in the forecast"])
sec_data = "<p>13 input files, all ending on or before 2022-12-31.</p>" + table_html(dd, {"Rows": ",.0f"})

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
<p>Rebuilding the targets from the transaction data shows exactly what is being forecast:</p>
<ul>
<li><code>Revenue(day) = Σ quantity × unit_price</code> over <b>all</b> orders placed that day; largest deviation from sales.csv: <b>{rec_rev:,.2f}</b>.</li>
<li><code>COGS(day) = Σ quantity × products.cogs</code>; largest deviation: <b>{rec_cogs:,.2f}</b>.</li>
</ul>
{note(f'''<b>What this means.</b> Revenue is the gross order value by <b>order date</b>, including cancelled orders ({status.get("cancelled", 0):.1%} of orders)
and returned orders ({status.get("returned", 0):.1%}); <code>discount_amount</code> is not deducted. Order status, shipping and returns therefore
<b>do not affect</b> the target. <code>unit_price</code> is already the post-promotion price, so promotions act on Revenue through the selling price,
while COGS uses each product's fixed unit cost, so deep promotions make COGS/Revenue jump.''')}"""

# ------------------------------------------------------------------ 4. series overview
fig = go.Figure()
fig.add_scatter(x=rev.index, y=rev.values, name="Daily revenue", line=dict(color=SEQ_BLUE[1], width=1))
fig.add_scatter(x=rev.index, y=rev.rolling(30, center=True).mean(), name="30-day average", line=dict(color=B, width=2))
fig.add_scatter(x=rev.index, y=rev.rolling(365, center=True).mean(), name="365-day average", line=dict(color=O, width=2))
layout(fig, "Daily revenue, 2012–2022", 420, "Revenue")
f1 = fig_html(fig)

yr = sales.groupby(sales.index.year).agg(Revenue=("Revenue", "sum"), COGS=("COGS", "sum"), days=("Revenue", "size"))
yr = yr[yr.days >= 365]
fig = go.Figure()
fig.add_bar(x=yr.index, y=yr.Revenue, name="Revenue", marker_color=B)
fig.add_bar(x=yr.index, y=yr.COGS, name="COGS", marker_color=O)
layout(fig, "Total Revenue and COGS by year (2012 omitted: only half a year)", 340, "Annual total")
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
for c, lab, col in [("orders", "Orders", B), ("aov", "Average order value", O), ("sessions", "Web sessions", A),
                    ("conversion", "Conversion rate (orders / sessions)", Y)]:
    fig.add_scatter(x=idx.index, y=idx[c], name=lab, mode="lines+markers", line=dict(color=col, width=2), marker=dict(size=8))
layout(fig, "Revenue decomposition by year – index, 2013 = 100", 380, "Index (2013 = 100)")
fig.update_xaxes(dtick=1)
f3 = fig_html(fig)
drop19 = ya.rev[2019] / ya.rev[2018] - 1
ord19 = ya.orders[2019] / ya.orders[2018] - 1
aov_cagr = (ya.aov[2022] / ya.aov[2013]) ** (1 / 9) - 1
lvl = {y: float(rev[str(y)].mean()) for y in range(2019, 2023)}
facts.update(drop_2019=drop19, orders_drop_2019=ord19, aov_cagr=aov_cagr, level_2019_2022=lvl)
sec_series = f1 + f2 + f"""
<p>The series has three phases: growth until 2016, a plateau in 2017–2018, then a <b>level break in 2019</b> (revenue {drop19:+.0%} vs 2018)
and stability around 1.04–1.17 billion/year since then. Seasonality is very strong and repeats consistently every year.</p>""" + f3 + note(
    f"""<b>Cause of the 2019 break.</b> The number of orders fell {-ord19:.0%} while web sessions kept growing steadily: the conversion rate collapsed
    (from {ya.conversion[2018]:.2%} to {ya.conversion[2019]:.2%}), so the cause was neither lost traffic nor COVID (2020). Average order value grew steadily
    by about {aov_cagr:.1%}/year. For the model: <b>the base level is the hardest component and cannot be inferred from the calendar</b>, whereas seasonality is stable.
    Data before 2019 is still useful for learning the seasonal <i>shape</i> once normalised by each year's level.""", warn=True)

# ------------------------------------------------------------------ 5. seasonality
norm = rev / rev.groupby(rev.index.year).transform("mean")
full = norm[(norm.index.year >= 2013)]
mp = full.groupby([full.index.year, full.index.month]).mean().unstack(0)
fig = go.Figure()
for i, y in enumerate(mp.columns):
    odd = y % 2 == 1
    fig.add_scatter(x=mp.index, y=mp[y], name="Odd years" if odd else "Even years", legendgroup=str(odd),
                    showlegend=y in (2013, 2014), mode="lines", line=dict(color=O if odd else B, width=1.6),
                    hovertemplate=f"{y}: %{{y:.2f}}<extra></extra>")
layout(fig, "Monthly seasonal profile, one line per year (revenue ÷ annual mean)", 380, "Seasonal index", "Month")
fig.update_xaxes(dtick=1)
f_month = fig_html(fig)

dow = norm.groupby(norm.index.dayofweek).mean()
fig = go.Figure(go.Bar(x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=dow.values, marker_color=B,
                       hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
layout(fig, "By day of week", 300, "Index (1 = average)")
fig.update_yaxes(range=[0.8, 1.15])
fig.update_layout(hovermode="closest", bargap=0.3)
f_dow = fig_html(fig)

mnorm = rev / rev.groupby([rev.index.year, rev.index.month]).transform("mean")
dom = mnorm.groupby(mnorm.index.day).mean()
fig = go.Figure(go.Bar(x=dom.index, y=dom.values, marker_color=B, hovertemplate="Day %{x}: %{y:.2f}<extra></extra>"))
layout(fig, "By day of month (revenue ÷ that month's mean)", 300, "Index (1 = average)", "Day of month")
fig.update_layout(hovermode="closest", bargap=0.25)
fig.update_xaxes(dtick=2)
f_dom = fig_html(fig)

hm = norm.groupby([norm.index.month, norm.index.day]).mean().unstack()
fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=[pd.Timestamp(2001, m, 1).strftime("%b") for m in hm.index],
                           colorscale=[[i / 6, c] for i, c in enumerate(SEQ_BLUE)], xgap=2, ygap=2,
                           colorbar=dict(title="Index", thickness=12),
                           hovertemplate="%{y}, day %{x}: %{z:.2f}<extra></extra>"))
layout(fig, "Heatmap: month × day of month (revenue ÷ annual mean)", 400, "", "Day of month")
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
<p>Peak season is April–June (index ≈ {peak_m[[4, 5, 6]].mean():.2f}) and the low season is November–January (≈ {peak_m[[11, 12, 1]].mean():.2f}), a ratio of about
{peak_m[[4, 5, 6]].mean() / peak_m[[11, 12, 1]].mean():.1f}×. <b>August splits into two branches</b>: even years ≈ {facts['seasonality']['aug_even']:.2f},
odd years ≈ {facts['seasonality']['aug_odd']:.2f}, matching the Urban Blowout promotion that runs only in odd years (see the promotions section).</p>
<div class="grid2">{f_dow}{f_dom}</div>
<p>The day-of-week effect is weak (±9%: highest on Wednesday, lowest on Saturday). The <b>position-in-month effect is very strong</b>: revenue concentrates in
the last 4 and first 2 days of the month ({dom.iloc[-1]:.2f}× the average on the last day), bottoms out on day 4 ({dom.min():.2f}), then gradually recovers.
This is the most important daily-level feature. It needs a "days to month end" variable, not just "day of month", because months have 28–31 days.</p>""" + f_heat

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
        "Promotion": stem, "Window": f"{g.start_date.dt.strftime('%d %b').mode()[0]} → {g.end_date.dt.strftime('%d %b').mode()[0]}",
        "Frequency": "Odd years" if all(y % 2 for y in g.start_date.dt.year) else "Every year",
        "Scope": g.applicable_category.dropna().iloc[0] if g.applicable_category.notna().any() else "All",
        "Discount": f"{g.discount_value.iloc[0]:.0f}{'%' if g.promo_type.iloc[0] == 'percentage' else ' (fixed)'}",
        "Order lines on promo (%)": win.has_promo.mean() * 100,
        "Selling price / list price": li.price_ratio.mean(),
        "COGS / Revenue in window": sales.COGS[m].sum() / sales.Revenue[m].sum(),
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
fig.add_scatter(x=wp.index, y=wp[[c for c in wp if c % 2 == 0]].mean(axis=1), name="Even years (no Urban Blowout)", line=dict(color=B, width=2))
fig.add_scatter(x=wp.index, y=wp[[c for c in wp if c % 2 == 1]].mean(axis=1), name="Odd years (Urban Blowout 30 Jul → 2 Sep)", line=dict(color=O, width=2))
fig.add_vrect(x0="2001-07-30", x1="2001-09-02", fillcolor="#efefef", opacity=0.6, line_width=0, layer="below")
layout(fig, "July–September revenue: even vs odd years (÷ annual mean, 5-day smoothing)", 360, "Index", "")
fig.update_xaxes(tickformat="%d %b", dtick=14 * 86400000, hoverformat="%d %b")
f_urban = fig_html(fig)
facts["promo_table"] = ptab.round(3).to_dict("records")
facts["base_cogs_ratio_no_promo"] = float(base_ratio)
sec_promo = f"""
<p>The 50 promotions over 10 years are really <b>6 programmes repeating on a fixed schedule</b> (start dates differ by at most {start_jitter} days between years).
The 2023–2024 promotion schedule can therefore be extrapolated: 2023 (odd year) has all 6 programmes, and the first half of 2024 has Spring Sale and Mid-Year Sale.</p>
{table_html(ptab, {"Order lines on promo (%)": ".1f", "Selling price / list price": ".2f", "COGS / Revenue in window": ".3f"})}
<p>Outside promotions, COGS/Revenue ≈ {base_ratio:.3f}. Urban Blowout sells Streetwear at about half the list price without a matching increase in volume,
so <b>August Revenue drops sharply in odd years</b> while COGS exceeds Revenue.</p>{f_urban}"""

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
fig.add_scatter(x=ev.index, y=ev.mean(axis=1), name="Around Tet (first day of the lunar year, 10-year mean)", line=dict(color=B, width=2))
fig.add_hline(y=1, line=dict(color="#c2c2c2", width=1, dash="dot"))
layout(fig, "Revenue around Tet vs the 61-day baseline (10-year mean; 1 = at baseline)", 340, "Revenue ÷ 61-day median", "Days relative to the first day of Tet")
fig.update_layout(showlegend=False)
fig.update_yaxes(range=[0.5, 1.5])
f_tet = fig_html(fig)
hol = {}
for name, md in [("New Year's Day (1 Jan)", "01-01"), ("30 Apr", "04-30"), ("1 May", "05-01"), ("2 Sep", "09-02"),
                 ("11 Nov", "11-11"), ("12 Dec", "12-12")]:
    hol[name] = float(rel[rel.index.strftime("%m-%d") == md].mean())
tet_week = float(ev.loc[-3:7].mean().mean())
facts["tet_week_index"] = tet_week
facts["holiday_index"] = hol
sec_tet = f_tet + f"""
<p>During Tet week (−3 to +7 days) revenue is {tet_week:.2f}× the baseline: the line is almost flat around 1, with neither a dip
during the holiday nor a pre-Tet shopping surge. The small ripples are month-end effects that remain after averaging. Fixed-date holidays relative to the baseline:
{", ".join(f"{k}: {v:.2f}" for k, v in hol.items())}. The days at the start or end of a month (1 Jan, 30 Apr, 1 May) are high because of their position in the month, not because of the holiday.
Conclusion: <b>Tet and public holidays are not a main driver</b> of this series; the Tet features stay in the model so that it can decide for itself.</p>"""

# ------------------------------------------------------------------ 8. COGS ratio
mr = sales.resample("MS").sum()
mr["ratio"] = mr.COGS / mr.Revenue
mr = mr["2013":]
piv = mr.groupby([mr.index.month, mr.index.year % 2]).ratio.mean().unstack()
fig = go.Figure()
fig.add_scatter(x=piv.index, y=piv[0], name="Even years", mode="lines+markers", line=dict(color=B, width=2), marker=dict(size=8))
fig.add_scatter(x=piv.index, y=piv[1], name="Odd years", mode="lines+markers", line=dict(color=O, width=2), marker=dict(size=8))
layout(fig, "COGS / Revenue by month (2013–2022 average)", 340, "COGS / Revenue", "Month")
fig.update_xaxes(dtick=1)
f_ratio = fig_html(fig)
yr_ratio = (yr.COGS / yr.Revenue)
ratio_np = sales[feat.promo_n_active == 0].groupby(sales[feat.promo_n_active == 0].index.year).apply(lambda d: d.COGS.sum() / d.Revenue.sum())
fig = go.Figure()
fig.add_scatter(x=yr_ratio.index, y=yr_ratio.values, name="Full year", mode="lines+markers", line=dict(color=B, width=2), marker=dict(size=8))
fig.add_scatter(x=ratio_np.index[1:], y=ratio_np.values[1:], name="Non-promo days only", mode="lines+markers", line=dict(color=O, width=2), marker=dict(size=8))
layout(fig, "COGS / Revenue by year", 340, "COGS / Revenue")
fig.update_xaxes(dtick=1)
f_ratio_y = fig_html(fig)
facts["cogs_ratio_by_year"] = yr_ratio.round(4).to_dict()
facts["cogs_ratio_nopromo_by_year"] = ratio_np.round(4).to_dict()
sec_cogs = f"""<div class="grid2">{f_ratio}{f_ratio_y}</div>
<p>The COGS/Revenue ratio clearly follows the promotion schedule: ≈0.80 with no promotion, higher during sales, close to 1.0 in December
(Year-End Sale, 20%) and above 1.3 in August of odd years. It is almost independent of the day of week. Since 2021 the underlying margin has been thinning
(non-promo-day ratio: {ratio_np[2020]:.3f} → {ratio_np[2022]:.3f}). Because the ratio is much more stable than the revenue level, forecasting the <b>ratio</b> and multiplying by Revenue
is worth testing for COGS alongside a direct COGS forecast.</p>"""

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
    ("Orders per day", dn.orders, False), ("Units sold", dn.qty, False),
    ("Share of order lines on promo", daily.promo_share, False), ("Selling price / list price (daily mean)", daily.price_ratio, False),
    ("Web: sessions", web_n.sessions, False), ("Web: page views", web_n.page_views, False),
    ("Web: bounce rate", web_n.bounce_rate, False), ("Web: session duration", web_n.avg_session_duration_sec, False),
    ("Web: main traffic source", web.traffic_source, False),
    ("Month", feat.month, True), ("Day of year (20 bins)", feat.doy, True), ("Days to month end", feat.days_to_month_end, True),
    ("Position around month boundary", feat.month_edge, True), ("Day of month", feat.day, True), ("Day of week", feat.dow, True),
    ("Month × odd/even year", feat.month * 2 + feat.odd_year, True), ("Number of active promos", feat.promo_n_active, True),
    ("Active discount level", feat.promo_discount_pct, True), ("Tet week", feat.tet_week, True), ("Fixed-date holiday", feat.is_holiday, True),
]
ct = pd.DataFrame([(n, eta2(x), k) for n, x, k in cands], columns=["var", "eta2", "known"]).sort_values("eta2")
fig = go.Figure()
for known, lab, col in [(True, "Known in advance (usable as model input)", B), (False, "Not known in advance (only for understanding demand)", O)]:
    d = ct[ct.known == known]
    fig.add_bar(y=d["var"], x=d.eta2 * 100, orientation="h", name=lab, marker_color=col,
                text=[f"{v:.0f}%" for v in d.eta2 * 100], textposition="outside", textfont=dict(color="#191919"),
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>")
layout(fig, "Share of daily revenue variation explained by each variable alone (annual level removed)", 640, "", "% of variance explained (η²)")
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
<p>How to read this: η² is the share of the variation in log(daily revenue ÷ annual mean) that a variable explains on its own (numeric variables are split into 20 bins,
so non-linear relationships are captured too).</p>
<ul>
<li><b>Order count</b> almost determines revenue, but it is effectively "the same thing" as the target and is not known in advance.</li>
<li><b>Web traffic</b> correlates moderately (log sessions with log revenue: {lagcorr[0]:.2f} on the same day), but the correlation at a 364-day lag is also
{lagcorr[364]:.2f}, and it flips to {lagcorr[HORIZON]:.2f} at a {HORIZON}-day lag (half a seasonal cycle out of phase). Traffic therefore only carries the shared seasonality that the calendar already provides
and has no predictive value of its own; bounce rate, session duration and traffic source are almost unrelated.</li>
<li>Among the variables known in advance, <b>time of year</b> (month / day of year) and <b>position in the month</b> are the two main sources of information. The combination
"month × even/odd year × position around the month boundary" alone explains {eta_combo:.0%} of the variation.</li>
<li>Day of week, Tet and public holidays contribute very little.</li>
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
    layout(fig, title, 340, "% of revenue")
    fig.update_layout(barmode="stack", bargap=0.25, margin=dict(b=70),
                      legend=dict(orientation="h", x=0, xanchor="left", y=-0.12, yanchor="top", traceorder="normal"))
    fig.update_xaxes(dtick=1)
    return fig_html(fig), sh


f_cat, sh_cat = share_fig("category", "Revenue mix by category")
f_reg, sh_reg = share_fig("region", "Revenue mix by region")
f_src, sh_src = share_fig("order_source", "Revenue mix by order source")
f_dev, sh_dev = share_fig("device_type", "Revenue mix by device")
catd = it.groupby(["order_date", "category"]).revenue.sum().unstack().fillna(0)
catn = catd / catd.groupby(catd.index.year).transform("mean")
catm = catn["2013":].groupby(catn["2013":].index.month).mean()
fig = go.Figure()
for i, c in enumerate(sh_cat.columns):
    fig.add_scatter(x=catm.index, y=catm[c], name=c, mode="lines", line=dict(color=PALETTE[i], width=2))
layout(fig, "Monthly seasonal profile by category (÷ category annual mean)", 340, "Seasonal index", "Month")
fig.update_xaxes(dtick=1)
f_catseason = fig_html(fig)
facts["category_share_2022"] = sh_cat.loc[2022].round(1).to_dict()
facts["region_share_2022"] = sh_reg.loc[2022].round(1).to_dict()
sec_break = f"""<div class="grid2">{f_cat}{f_reg}</div><div class="grid2">{f_src}{f_dev}</div>
<p>The mix by region, order source and device barely changes. The category mix <b>shifts slowly</b>: Streetwear rises from {sh_cat.loc[2013, 'Streetwear']:.0f}% to
{sh_cat.loc[2022, 'Streetwear']:.0f}%, while Outdoor falls from {sh_cat.loc[2013, 'Outdoor']:.0f}% to {sh_cat.loc[2022, 'Outdoor']:.0f}%. The 2019 break occurs in every category, region and channel;
no single segment explains it.</p>{f_catseason}
<p>Implication for the hierarchical strategy: splitting by category helps in that each category has its own seasonality and promotions (Urban Blowout only for Streetwear,
Rural Special only for Outdoor), but with one category making up 80% of revenue, the gain over forecasting the total directly will be limited.
Splitting down to product level ({products.product_id.nunique():,} products, averaging {len(items) / products.product_id.nunique() / len(rev):.2f} order lines/product/day) is too sparse for an 18-month horizon.</p>"""

# ------------------------------------------------------------------ 11. operations
ops = pd.DataFrame({
    "Orders": orders.groupby(orders.order_date.dt.year).size(),
    "Cancelled (%)": orders.groupby(orders.order_date.dt.year).order_status.apply(lambda s: (s == "cancelled").mean() * 100),
    "Returned (%)": orders.groupby(orders.order_date.dt.year).order_status.apply(lambda s: (s == "returned").mean() * 100),
    "Mean rating": reviews.groupby(reviews.review_date.dt.year).rating.mean(),
    "Mean fill rate": inv.groupby(inv.snapshot_date.dt.year).fill_rate.mean(),
    "Products with a stockout in the month (%)": inv.groupby(inv.snapshot_date.dt.year).stockout_flag.mean() * 100,
    "New signups": customers.groupby(customers.signup_date.dt.year).size(),
}).loc[2012:2022]
ops.index.name = "Year"
ship = shipments.merge(orders[["order_id", "order_date"]], on="order_id")
ops["Mean days to deliver"] = ship.assign(d=(ship.delivery_date - ship.order_date).dt.days).groupby(ship.order_date.dt.year).d.mean()
inv_m = inv.groupby("snapshot_date").agg(stockout=("stockout_flag", "mean"), fill=("fill_rate", "mean"))
mrev = rev.resample("ME").sum()
mrev_n = mrev / mrev.groupby(mrev.index.year).transform("mean")
c_stock = float(mrev_n.corr(inv_m.stockout.reindex(mrev.index)))
facts["monthly_corr_rev_stockout"] = c_stock
sec_ops = table_html(ops.reset_index(), {"Year": ".0f", "Orders": ",.0f", "Cancelled (%)": ".1f", "Returned (%)": ".1f", "Mean rating": ".2f",
                                           "Mean fill rate": ".3f", "Products with a stockout in the month (%)": ".1f",
                                           "New signups": ",.0f", "Mean days to deliver": ".1f"}) + f"""
<p>The operational metrics (cancellation rate, returns, ratings, delivery time, fill rate) barely change around 2019, so they do not explain
the level break. The monthly correlation between revenue (annual level removed) and the share of products out of stock is {c_stock:+.2f}.
These tables are left out of the model because they have no future values and do not affect how the target is calculated.</p>"""

# ------------------------------------------------------------------ 12. conclusions
sec_conc = f"""
<div class="tblwrap"><table><thead><tr><th>Finding</th><th>Modelling decision</th></tr></thead><tbody>
<tr><td>{HORIZON}-day horizon; every auxiliary table ends on 2022-12-31</td><td>Use only variables known in advance: calendar, position in month, Tet/holidays, extrapolated promo schedule. No short lags.</td></tr>
<tr><td>Base level breaks in 2019, then stays flat; seasonality is stable for all 10 years</td><td>Split the problem into <b>base level × seasonal shape</b>. Learn the shape from the full history (normalised by year); estimate the level from the most recent data.</td></tr>
<tr><td>Very strong, non-linear peaks at month end/start</td><td>"Days to month end" and "position around month boundary" features; favour tree models (gradient boosting).</td></tr>
<tr><td>August and the margin differ between even/odd years because of Urban Blowout and Rural Special</td><td>Even/odd-year feature and a flag per promotion (plus days since start / days remaining).</td></tr>
<tr><td>COGS/Revenue follows the promotions and is more stable than the revenue level</td><td>Compare two approaches: forecast COGS directly, or forecast the ratio × Revenue.</td></tr>
<tr><td>Streetwear makes up 80%+; the category mix shifts slowly</td><td>Try a hierarchy at category level (4 series) and sum up; do not go down to product level.</td></tr>
<tr><td>Right-skewed series whose variance scales with its level</td><td>Multiplicative models (log, or ratio to the annual level); evaluate mainly by RMSE, plus MAE, MAPE, WAPE.</td></tr>
<tr><td>Only 4 years of data since the break</td><td>Backtest with a {HORIZON}-day horizon from several origins; report the fold containing 2019 separately because no model could have predicted the break.</td></tr>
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
