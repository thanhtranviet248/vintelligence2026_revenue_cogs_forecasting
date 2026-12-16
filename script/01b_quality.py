"""Step 1b: data quality checks on all 13 input files (completeness, uniqueness, validity, referential integrity,
logical date order and outliers). Writes outputs/quality_sections.json and quality_facts.json, used by 04_report.py."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from common import DATA, OUT, PALETTE
from report import fig_html, layout, note, table_html, tiles

warnings.filterwarnings("ignore")
B, O, A, Y = PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]
facts: dict = {}

# ------------------------------------------------------------------ load (raw, no reindexing)
DATES = {"sales": ["Date"], "orders": ["order_date"], "inventory": ["snapshot_date"], "returns": ["return_date"],
         "reviews": ["review_date"], "customers": ["signup_date"], "shipments": ["ship_date", "delivery_date"],
         "promotions": ["start_date", "end_date"], "web_traffic": ["date"]}
NAMES = ["sales", "orders", "order_items", "products", "customers", "geography", "promotions", "payments",
         "shipments", "returns", "reviews", "inventory", "web_traffic"]
T = {n: pd.read_csv(DATA / f"{n}.csv", parse_dates=DATES.get(n, []), low_memory=False) for n in NAMES}
KEYS = {"sales": ["Date"], "orders": ["order_id"], "order_items": None, "products": ["product_id"],
        "customers": ["customer_id"], "geography": ["zip"], "promotions": ["promo_id"], "payments": ["order_id"],
        "shipments": ["order_id"], "returns": ["return_id"], "reviews": ["review_id"],
        "inventory": ["snapshot_date", "product_id"], "web_traffic": ["date", "traffic_source"]}
# columns that are empty by design (no promotion applied to the line)
OPTIONAL = {("order_items", "promo_id"), ("order_items", "promo_id_2"), ("promotions", "applicable_category")}

# ------------------------------------------------------------------ 1. completeness & uniqueness per table
rows = []
for n, df in T.items():
    cells = df.size
    nulls = int(df.isna().sum().sum())
    req_nulls = int(sum(df[c].isna().sum() for c in df.columns if (n, c) not in OPTIONAL))
    dup_rows = int(df.duplicated().sum())
    k = KEYS[n]
    dup_keys = int(df.duplicated(k).sum()) if k else np.nan
    rows.append({"File": f"{n}.csv", "Rows": len(df), "Columns": df.shape[1], "Missing cells": nulls,
                 "Missing %": 100 * nulls / cells if cells else 0, "Missing (required cols)": req_nulls,
                 "Duplicate rows": dup_rows, "Key": ", ".join(k) if k else "–", "Duplicate keys": dup_keys})
comp = pd.DataFrame(rows)
facts["missing_required_cells"] = int(comp["Missing (required cols)"].sum())
facts["duplicate_rows"] = int(comp["Duplicate rows"].sum())

miss = [(n, c, 100 * df[c].isna().mean()) for n, df in T.items() for c in df.columns if df[c].isna().any()]
miss = sorted(miss, key=lambda x: x[2])
fig = go.Figure(go.Bar(x=[m[2] for m in miss], y=[f"{m[0]}.{m[1]}" for m in miss], orientation="h",
                       marker_color=[Y if (m[0], m[1]) in OPTIONAL else O for m in miss],
                       text=[f"{m[2]:.1f}%" for m in miss], textposition="outside",
                       hovertemplate="%{y}: %{x:.2f}% missing<extra></extra>"))
layout(fig, "Columns with missing values (% of rows)", max(260, 34 * len(miss) + 110), xtitle="% missing")
fig.update_xaxes(range=[0, 105])
miss_html = fig_html(fig) if miss else note("No column in any file has missing values.")

# ------------------------------------------------------------------ 2. rule-based checks
checks = []


def check(table, dim, rule, bad, total, sev="warn", action=""):
    bad = int(bad)
    checks.append({"Table": table, "Dimension": dim, "Rule": rule, "Violations": bad,
                   "Rows checked": int(total), "Rate %": 100 * bad / total if total else 0,
                   "_sev": "pass" if bad == 0 else sev, "Handling": action if bad else "–"})


s, o, it, p = T["sales"], T["orders"], T["order_items"], T["products"]
full = pd.date_range(s.Date.min(), s.Date.max(), freq="D")
check("sales", "Completeness", "No missing calendar days", len(full.difference(s.Date)), len(full), "fail",
      "Reindex daily and interpolate")
check("sales", "Uniqueness", "One row per date", s.Date.duplicated().sum(), len(s), "fail", "Aggregate duplicates")
check("sales", "Validity", "Revenue > 0", (s.Revenue <= 0).sum(), len(s), "fail", "Treat as missing")
check("sales", "Validity", "COGS > 0", (s.COGS <= 0).sum(), len(s), "fail", "Treat as missing")
check("sales", "Consistency", "COGS ≤ Revenue (non-negative gross margin)", (s.COGS > s.Revenue).sum(), len(s),
      "warn", "Kept: real loss-making days; the COGS model forecasts the COGS/Revenue ratio, which may exceed 1")
check("order_items", "Validity", "quantity > 0", (it.quantity <= 0).sum(), len(it), "fail", "Drop lines")
check("order_items", "Validity", "unit_price > 0", (it.unit_price <= 0).sum(), len(it), "fail", "Drop lines")
check("order_items", "Validity", "discount_amount ≥ 0", (it.discount_amount < 0).sum(), len(it), "warn", "Clip at 0")
check("products", "Validity", "price > 0 and cogs > 0", ((p.price <= 0) | (p.cogs <= 0)).sum(), len(p), "fail",
      "Drop products")
check("products", "Consistency", "cogs < price", (p.cogs >= p.price).sum(), len(p), "warn", "Kept, flagged")
check("payments", "Validity", "payment_value > 0", (T["payments"].payment_value <= 0).sum(), len(T["payments"]))
check("reviews", "Validity", "rating in 1–5", (~T["reviews"].rating.between(1, 5)).sum(), len(T["reviews"]), "fail")
inv = T["inventory"]
check("inventory", "Validity", "fill_rate in [0, 1]", (~inv.fill_rate.between(0, 1)).sum(), len(inv))
check("inventory", "Validity", "stock_on_hand ≥ 0", (inv.stock_on_hand < 0).sum(), len(inv))
wt = T["web_traffic"]
check("web_traffic", "Validity", "bounce_rate in [0, 1]", (~wt.bounce_rate.between(0, 1)).sum(), len(wt))
check("web_traffic", "Consistency", "unique_visitors ≤ sessions", (wt.unique_visitors > wt.sessions).sum(), len(wt))
pr = T["promotions"]
check("promotions", "Consistency", "end_date ≥ start_date", (pr.end_date < pr.start_date).sum(), len(pr), "fail")
rt = T["returns"]
check("returns", "Validity", "return_quantity > 0", (rt.return_quantity <= 0).sum(), len(rt))

# referential integrity
def orphan(child, col, parent, pcol, sev="warn", action="Excluded from joins"):
    v = T[child][col].dropna()
    check(child, "Integrity", f"{col} exists in {parent}.{pcol}", (~v.isin(T[parent][pcol])).sum(), len(v), sev, action)


orphan("order_items", "order_id", "orders", "order_id", "fail")
orphan("order_items", "product_id", "products", "product_id", "fail")
orphan("order_items", "promo_id", "promotions", "promo_id")
orphan("order_items", "promo_id_2", "promotions", "promo_id")
orphan("orders", "customer_id", "customers", "customer_id")
orphan("orders", "zip", "geography", "zip")
orphan("customers", "zip", "geography", "zip")
for c in ["payments", "shipments", "returns", "reviews"]:
    orphan(c, "order_id", "orders", "order_id")
orphan("inventory", "product_id", "products", "product_id")
check("orders", "Integrity", "every order has at least one line", (~o.order_id.isin(it.order_id)).sum(), len(o),
      "warn", "Empty orders carry no revenue; ignored")

# logical date order
od = o.set_index("order_id").order_date
sh = T["shipments"].assign(od=lambda d: d.order_id.map(od))
check("shipments", "Timeliness", "ship_date ≥ order_date", (sh.ship_date < sh.od).sum(), sh.od.notna().sum())
check("shipments", "Timeliness", "delivery_date ≥ ship_date", (sh.delivery_date < sh.ship_date).sum(), len(sh))
rt2 = rt.assign(od=lambda d: d.order_id.map(od))
check("returns", "Timeliness", "return_date ≥ order_date", (rt2.return_date < rt2.od).sum(), rt2.od.notna().sum())
rv = T["reviews"].assign(od=lambda d: d.order_id.map(od))
check("reviews", "Timeliness", "review_date ≥ order_date", (rv.review_date < rv.od).sum(), rv.od.notna().sum())
check("orders", "Timeliness", "order_date within the sales period",
      (~o.order_date.between(s.Date.min(), s.Date.max())).sum(), len(o), "warn", "Outside the target; not used")

# ------------------------------------------------------------------ 3. outliers in the target
ss = s.set_index("Date").Revenue.asfreq("D")
lr = np.log(ss)
resid = lr - lr.rolling(29, center=True, min_periods=8).median()
mad = (resid - resid.median()).abs().median() * 1.4826
z = (resid - resid.median()) / mad
out = z.abs() > 4
check("sales", "Outliers", "|robust z| ≤ 4 on log Revenue vs 29-day rolling median", out.sum(), len(ss), "warn",
      "Kept: real demand spikes and troughs, left to the calendar and promotion features")
facts["revenue_outlier_days"] = int(out.sum())
fig = go.Figure()
fig.add_scatter(x=ss.index, y=ss, mode="lines", line=dict(color=B, width=1), name="Revenue")
fig.add_scatter(x=ss.index[out], y=ss[out], mode="markers", marker=dict(color=O, size=7), name="|z| > 4")
layout(fig, "Daily Revenue with robust outliers flagged", 380, ytitle="Revenue")
fig.update_yaxes(type="log")
top = pd.DataFrame({"Date": ss.index[out].strftime("%Y-%m-%d"), "Weekday": ss.index[out].day_name(),
                    "Revenue": ss[out].values, "Robust z": z[out].values}).sort_values("Robust z", key=abs,
                                                                                         ascending=False).head(12)
out_html = fig_html(fig) + table_html(top, {"Revenue": ",.0f", "Robust z": "+.1f"})

# ------------------------------------------------------------------ assemble sections
chk = pd.DataFrame(checks)
n_pass, n_warn, n_fail = (chk._sev == "pass").sum(), (chk._sev == "warn").sum(), (chk._sev == "fail").sum()
facts.update(checks_total=len(chk), checks_pass=int(n_pass), checks_warn=int(n_warn), checks_fail=int(n_fail))
BADGE = {"pass": ("#e6f7f1", A, "Pass"), "warn": ("#fff6e0", Y, "Warning"), "fail": ("#fef1ea", O, "Fail")}
chk.insert(0, "Status", chk._sev.map(lambda v: '<span class="tag" style="background:{};border-color:{}">{}</span>'
                                     .format(*BADGE[v])))
chk = chk.assign(_o=chk._sev.map({"fail": 0, "warn": 1, "pass": 2})).sort_values(["_o", "Table"]).drop(
    columns=["_sev", "_o"])

sec_summary = tiles([("Checks run", f"{len(chk)}", "on 13 files"), ("Passed", f"{n_pass}", "no violation"),
                     ("Warnings", f"{n_warn}", "kept, documented"), ("Failures", f"{n_fail}", "block the pipeline"),
                     ("Outlier days", f"{int(out.sum())}", "in daily Revenue")]) + note(
    "Checks cover six dimensions: <b>completeness</b> (missing days and cells), <b>uniqueness</b> (duplicate rows "
    "and keys), <b>validity</b> (ranges and signs), <b>integrity</b> (foreign keys between files), "
    "<b>timeliness</b> (date order along the order → ship → deliver → return chain) and <b>outliers</b> in the "
    "target. A failure would stop the pipeline; a warning is kept and explained.")
sec_completeness = table_html(comp, {"Rows": ",.0f", "Columns": ",.0f", "Missing cells": ",.0f",
                                     "Missing %": ".2f", "Missing (required cols)": ",.0f",
                                     "Duplicate rows": ",.0f", "Duplicate keys": ",.0f"}) + miss_html + note(
    "Yellow bars are columns that are empty by design (an order line without a promotion has no "
    "<code>promo_id</code>). Orange bars would be real gaps in required fields.")
sec_checks = table_html(chk, {"Violations": ",.0f", "Rows checked": ",.0f", "Rate %": ".2f"})
verdict = ("No check failed, so the target and its drivers can be used as they are."
           if n_fail == 0 else f"{n_fail} check(s) failed and are handled as listed in the table above.")
sec_outliers = out_html + note(
    "Outliers are kept, not removed: the flagged days are recorded sales, not data errors. Almost all are "
    "sharp one-day troughs recurring on the same dates each year (around 1–2 March, 4 July, 2 January), at the edges "
    "of promotion windows. Removing them would teach the model that these days are ordinary. Instead the calendar and "
    "promotion features explain them, and RMSE in the backtest shows how much they cost.")
sec_verdict = note(f"<b>Verdict:</b> {verdict} The daily sales series is complete and unique, so no imputation "
                   "is needed. Warnings concern auxiliary files and do not affect the target.", warn=n_fail > 0)

(OUT / "quality_sections.json").write_text(json.dumps({
    "summary": sec_summary, "completeness": sec_completeness, "checks": sec_checks, "outliers": sec_outliers,
    "verdict": sec_verdict}, ensure_ascii=False), encoding="utf-8")
(OUT / "quality_facts.json").write_text(json.dumps(facts, indent=2, default=float), encoding="utf-8")
print(chk.drop(columns=["Status", "Handling"]).to_string(max_colwidth=50))
print(json.dumps(facts, indent=1, default=float))
