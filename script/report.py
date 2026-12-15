"""Small HTML report builder: one self-contained, multi-page (client-side routed) Plotly report."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from common import AXIS, GRID, INK, INK2, PALETTE

CSS = """
:root{color-scheme:light;--bg:#f4f6f9;--card:#fff;--ink:#16202e;--ink2:#4a5565;--mute:#6b7686;--line:#e3e8ef;--blue:#257de0;--blue-d:#1757ac;--blue-l:#eaf3fd;--orange:#f47230;--side:#101b2d;--r:12px;--sh:0 1px 2px rgba(16,27,45,.05),0 4px 14px rgba(16,27,45,.05)}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.65 "Segoe UI",system-ui,-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
h1{font-size:32px;line-height:1.2;margin:10px 0 10px;letter-spacing:-.015em;font-weight:700}
h2{font-size:22px;line-height:1.3;margin:0 0 14px;padding-left:14px;border-left:4px solid var(--blue);letter-spacing:-.01em;font-weight:680;scroll-margin-top:76px}
h3{font-size:16.5px;margin:30px 0 8px;font-weight:650}
p{margin:10px 0;max-width:860px}
a{color:var(--blue-d)}
b,strong{font-weight:650}
.sub{color:var(--mute)}
.bar{position:fixed;top:0;left:280px;right:0;height:3px;background:transparent;z-index:1100}
.bar i{display:block;height:100%;width:0;background:var(--blue);transition:width .25s}
.side{position:fixed;inset:0 auto 0 0;width:280px;background:var(--side);color:#c5cfdd;padding:26px 14px 18px;overflow-y:auto;display:flex;flex-direction:column}
.side .brand{font-weight:700;font-size:17px;line-height:1.35;padding:0 10px;color:#fff}
.side .sub{font-size:12.5px;line-height:1.5;padding:6px 10px 18px;border-bottom:1px solid rgba(255,255,255,.1);margin-bottom:14px;color:#8fa0b6}
.side .cap{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:#7486a0;padding:0 10px 6px;font-weight:600}
.side a{display:flex;gap:12px;align-items:center;padding:9px 10px;margin:1px 0;border-radius:8px;color:#c5cfdd;text-decoration:none;font-size:13.8px;line-height:1.35;transition:background .12s,color .12s}
.side a:hover{background:rgba(255,255,255,.07);color:#fff}
.side a.on{background:var(--blue);color:#fff;font-weight:600}
.side .no{flex:none;width:24px;height:24px;border-radius:12px;border:1px solid rgba(255,255,255,.22);font-size:12px;display:flex;align-items:center;justify-content:center;font-weight:600;font-variant-numeric:tabular-nums}
.side a.on .no{background:#fff;border-color:#fff;color:var(--blue-d)}
.side .hint{color:#7486a0;font-size:12px;padding:16px 10px 0;margin-top:auto}
.side kbd{border:1px solid rgba(255,255,255,.25);border-radius:4px;padding:0 5px;font:inherit}
.main{margin-left:280px}
.wrap{max-width:1200px;margin:0 auto;padding:30px 36px 80px}
.page{display:none}.page.on{display:block;animation:fade .2s ease-out}
@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.hero{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:26px 30px 24px;box-shadow:var(--sh);position:relative;overflow:hidden}
.hero:before{content:"";position:absolute;inset:0 auto 0 0;width:5px;background:var(--blue)}
.crumb{display:inline-block;color:var(--blue-d);background:var(--blue-l);font-size:12px;font-weight:650;text-transform:uppercase;letter-spacing:.08em;padding:3px 10px;border-radius:999px}
.lead{color:var(--ink2);font-size:17px;line-height:1.6;max-width:900px;margin:0}
.subnav{position:sticky;top:0;z-index:1002;background:rgba(244,246,249,.92);backdrop-filter:blur(6px);padding:12px 0;margin-top:10px;display:flex;flex-wrap:wrap;gap:7px;border-bottom:1px solid var(--line)}
.subnav a{font-size:13px;padding:4px 12px;border:1px solid #cfd7e2;border-radius:999px;background:#fff;color:var(--ink2);text-decoration:none;white-space:nowrap;transition:all .12s}
.subnav a:hover{border-color:var(--blue);color:var(--blue-d)}
.subnav a.on{background:var(--blue);border-color:var(--blue);color:#fff}
.sec{margin-top:40px}
.pager{display:flex;justify-content:space-between;gap:14px;margin-top:56px}
.pager a{flex:1;max-width:48%;background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:14px 18px;text-decoration:none;color:var(--ink);font-weight:600;box-shadow:var(--sh);transition:border-color .12s,transform .12s}
.pager a:hover{border-color:var(--blue);transform:translateY(-1px)}
.pager small{display:block;color:var(--mute);font-size:12px;font-weight:500;text-transform:uppercase;letter-spacing:.06em;margin-bottom:2px}
.pager span{flex:1}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:14px;margin:16px 0}
.pcard{display:block;background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:16px 18px;text-decoration:none;color:var(--ink);box-shadow:var(--sh);transition:border-color .12s,transform .12s}
.pcard:hover{border-color:var(--blue);transform:translateY(-1px)}
.pcard b{display:block;margin-bottom:4px;font-size:15px}.pcard span{color:var(--mute);font-size:13.5px;line-height:1.5;display:block}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin:16px 0;counter-reset:st}
.step{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px 14px;font-size:14px;counter-increment:st;box-shadow:var(--sh)}
.step b{display:block;margin-bottom:3px}
.step b:before{content:counter(st);display:flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:13px;background:var(--blue);color:#fff;font-size:13px;margin-bottom:8px}
.step span{color:var(--mute);font-size:13px;display:block;line-height:1.5}
.formula{background:var(--blue-l);border:1px solid #cfe2f8;border-radius:var(--r);padding:18px 22px;margin:16px 0;font-size:18px;font-weight:600;text-align:center;max-width:900px}
.formula small{display:block;color:var(--ink2);font-size:13.5px;font-weight:400;margin-top:6px}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px 8px;margin:16px 0;box-shadow:var(--sh)}
.tiles{display:grid;grid-template-columns:repeat(var(--n,4),minmax(0,1fr));gap:14px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:16px 18px;box-shadow:var(--sh)}
.tile .k{color:var(--mute);font-size:12.5px;font-weight:600;text-transform:uppercase;letter-spacing:.05em}
.tile .v{font-size:27px;font-weight:700;line-height:1.25;margin:4px 0 2px;letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.tile .n{color:var(--mute);font-size:13px;line-height:1.45}
.note{background:var(--blue-l);border-left:4px solid var(--blue);border-radius:0 8px 8px 0;padding:12px 18px;margin:16px 0;max-width:900px}
.note.warn{background:#fef1ea;border-left-color:var(--orange)}
ul,ol{margin:8px 0;padding-left:22px;max-width:860px}li{margin:5px 0}
.tblwrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:var(--r);margin:16px 0;box-shadow:var(--sh)}
table{border-collapse:collapse;width:100%;font-size:13.8px}
th,td{padding:9px 14px;text-align:left;border-bottom:1px solid #edf0f4;vertical-align:top}
th{color:var(--ink2);font-weight:650;font-size:12.5px;background:#f6f8fb;white-space:nowrap;border-bottom:1px solid var(--line)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tbody tr:hover td{background:#f8fafc}
tr.hl td,tbody tr.hl:hover td{background:var(--blue-l);font-weight:650}
tr:last-child td{border-bottom:none}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid2>*{min-width:0}
code{background:#e9edf3;padding:1px 6px;border-radius:4px;font:13px/1.4 Consolas,"Cascadia Mono",monospace}
.tag{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;border:1px solid #cfd7e2;color:var(--ink);background:#fff}
@media(max-width:1100px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:1000px){.side{position:static;width:auto}.main{margin-left:0}.bar{left:0}.side .hint{display:none}.wrap{padding:20px 16px 60px}.grid2{grid-template-columns:1fr}h1{font-size:26px}}
@media print{.side,.pager,.subnav,.bar{display:none}.main{margin-left:0}.page{display:block}body{background:#fff}}
"""


def layout(fig: go.Figure, title: str = "", height: int = 380, ytitle: str = "", xtitle: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15.5, color=INK), x=0, xanchor="left", y=0.98, yanchor="top", pad=dict(l=4, t=6)),
        height=height, margin=dict(l=60, r=24, t=68 if title else 34, b=46),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=PALETTE,
        font=dict(family='"Segoe UI",system-ui,-apple-system,sans-serif', size=12.5, color=INK2),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1, font=dict(color=INK2)),
        hovermode="x unified", hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickcolor=AXIS, title_text=xtitle, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor="rgba(0,0,0,0)", title_text=ytitle, zeroline=False)
    return fig


def fig_html(fig: go.Figure) -> str:
    return '<div class="card">' + fig.to_html(full_html=False, include_plotlyjs=False,
                                              config={"displaylogo": False, "responsive": True}) + "</div>"


def table_html(df: pd.DataFrame, num_fmt: dict | None = None, highlight: int | None = None, index: bool = False) -> str:
    num_fmt = num_fmt or {}
    if index:
        df = df.reset_index()
    out = ['<div class="tblwrap"><table><thead><tr>']
    numeric = {c: pd.api.types.is_numeric_dtype(df[c]) for c in df.columns}
    for c in df.columns:
        out.append(f'<th class="{"num" if numeric[c] else ""}">{html.escape(str(c))}</th>')
    out.append("</tr></thead><tbody>")
    for i, (_, r) in enumerate(df.iterrows()):
        out.append(f'<tr class="{"hl" if highlight == i else ""}">')
        for c in df.columns:
            v = r[c]
            if numeric[c]:
                s = "–" if pd.isna(v) else format(v, num_fmt.get(c, ",.2f"))
                out.append(f'<td class="num">{s}</td>')
            else:
                out.append(f"<td>{v}</td>")  # cell text is authored by us; may carry markup
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def tiles(items) -> str:
    items = list(items)
    n = len(items)
    cols = n if n <= 4 else (3 if n % 3 == 0 else 4)
    return f'<div class="tiles" style="--n:{cols}">' + "".join(
        f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div></div>'
        for k, v, n in items) + "</div>"


def note(text: str, warn: bool = False) -> str:
    return f'<div class="note{" warn" if warn else ""}">{text}</div>'


JS = """
(function(){
var pages=[].slice.call(document.querySelectorAll('section.page'));
var ids=pages.map(function(p){return p.id.slice(2)});
var links=[].slice.call(document.querySelectorAll('.side a'));
var cur=null;
function route(){
  var h=decodeURIComponent(location.hash.slice(1)).split('/');
  var id=ids.indexOf(h[0])>=0?h[0]:ids[0];
  if(id!==cur){
    cur=id;
    pages.forEach(function(p){p.classList.toggle('on',p.id==='p-'+id)});
    links.forEach(function(a){a.classList.toggle('on',a.getAttribute('data-p')===id)});
    var pg=document.getElementById('p-'+id);
    if(window.Plotly){[].forEach.call(pg.querySelectorAll('.plotly-graph-div'),function(g){try{Plotly.Plots.resize(g)}catch(e){}})}
    document.title=pg.querySelector('h1').textContent+' · '+document.body.getAttribute('data-title');
    document.querySelector('.bar i').style.width=((ids.indexOf(id)+1)/ids.length*100)+'%';
    spy();
  }
  var el=h[1]?document.getElementById(id+'--'+h[1]):null;
  if(el){el.scrollIntoView()}else{window.scrollTo(0,0)}
}
function spy(){
  var pg=document.getElementById('p-'+cur);if(!pg)return;
  var hs=[].slice.call(pg.querySelectorAll('h2[id]')),on=hs[0];
  hs.forEach(function(h){if(h.getBoundingClientRect().top<140)on=h});
  [].forEach.call(pg.querySelectorAll('.subnav a'),function(a){
    a.classList.toggle('on',!!on&&a.getAttribute('href')==='#'+on.id.replace('--','/'))});
}
window.addEventListener('scroll',spy,{passive:true});
window.addEventListener('hashchange',route);
document.addEventListener('keydown',function(e){
  if(e.altKey||e.ctrlKey||e.metaKey||/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
  var i=ids.indexOf(cur);
  if(e.key==='ArrowRight'&&i<ids.length-1)location.hash=ids[i+1];
  if(e.key==='ArrowLeft'&&i>0)location.hash=ids[i-1];
});
route();
})();
"""


def paged(title: str, subtitle: str, pages: list[dict]) -> str:
    """pages: list of dict(id, nav, title, lead, sections=[(anchor, heading, html body)]).

    One page is visible at a time; `#page-id` or `#page-id/anchor` links (also usable inside body text) switch pages.
    """
    n = len(pages)
    side = "".join(f'<a href="#{p["id"]}" data-p="{p["id"]}"><span class="no">{i}</span><span>{p["nav"]}</span></a>'
                   for i, p in enumerate(pages, 1))
    out = []
    for i, p in enumerate(pages, 1):
        secs = p["sections"]
        sub = ""
        if len(secs) > 1:
            sub = '<div class="subnav">' + "".join(f'<a href="#{p["id"]}/{a}">{h}</a>' for a, h, _ in secs) + "</div>"
        body = "".join('<div class="sec">' + (f'<h2 id="{p["id"]}--{a}">{h}</h2>' if h else "") + b + "</div>" for a, h, b in secs)
        prev = (f'<a href="#{pages[i - 2]["id"]}"><small>← Trang {i - 1}</small>{pages[i - 2]["nav"]}</a>' if i > 1 else "<span></span>")
        nxt = (f'<a href="#{pages[i]["id"]}" style="text-align:right"><small>Trang {i + 1} →</small>{pages[i]["nav"]}</a>' if i < n else "<span></span>")
        out.append(f'<section class="page" id="p-{p["id"]}"><header class="hero"><div class="crumb">Trang {i} / {n}</div>'
                   f'<h1>{p["title"]}</h1><p class="lead">{p["lead"]}</p></header>'
                   f'{sub}{body}<div class="pager">{prev}{nxt}</div></section>')
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
            f'<style>{CSS}</style><script>{get_plotlyjs()}</script></head><body data-title="{html.escape(title)}">'
            f'<div class="bar"><i></i></div><aside class="side"><div class="brand">{title}</div><div class="sub">{subtitle}</div>'
            f'<div class="cap">Nội dung</div>{side}'
            f'<div class="hint">Phím <kbd>←</kbd> <kbd>→</kbd> để chuyển trang</div></aside>'
            f'<div class="main"><div class="wrap">{"".join(out)}</div></div><script>{JS}</script></body></html>')
