"""Step 5: the Vietnamese copy of the report.

Reads reports/pipeline_report.html (04_report.py) and the dictionary script/i18n/report_vi.json (English fragment -> Vietnamese),
and writes reports/pipeline_report_VN.html. The numbers and charts are the same; only the text is translated.

The page text is cut into units: the inner HTML of each element that holds text directly (a paragraph, a table cell,
a heading ...), inline tags included. Chart text (titles, axis titles, trace names, hover templates, annotations,
category labels) is translated string by string inside the Plotly JSON.

Run `python 05_report_vi.py --missing` to list the units that have no translation yet (written to
outputs/report_vi_missing.json, ready to be translated and merged into the dictionary). Units without a translation stay in English.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from common import OUT, REPORTS

SRC = REPORTS / "pipeline_report.html"
DST = REPORTS / "pipeline_report_VN.html"
DICT = Path(__file__).parent / "i18n" / "report_vi.json"

INLINE = {"a", "b", "strong", "i", "em", "code", "kbd", "sub", "sup", "br", "u", "small", "span"}
SKIP = {"script", "style"}
HAS_WORD = re.compile(r"[A-Za-z]{2,}")
DATE_LIKE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([T ][\d:.]+)?$")
# Plotly keys whose string values are never shown as text
NO_TEXT_KEYS = {"type", "mode", "fill", "hoverinfo", "hovermode", "xaxis", "yaxis", "xref", "yref", "anchor", "overlaying",
                "side", "orientation", "xanchor", "yanchor", "family", "color", "bgcolor", "bordercolor", "line", "dash",
                "shape", "symbol", "barmode", "textposition", "legendgroup", "uid", "fillcolor", "colorscale", "tickformat",
                "hoverformat", "ticksuffix", "tickprefix", "valueformat", "texttemplate_src", "layer", "matches", "scaleanchor",
                "insidetextanchor", "constraintext", "align", "valign", "autorange", "rangemode", "categoryorder", "ticks",
                "showlegend", "visible", "offsetgroup", "alignmentgroup", "pattern", "domain", "boxpoints", "jitter",
                "colorbar_x", "tickmode", "groupnorm", "stackgroup", "connectgaps", "histfunc", "histnorm", "sizemode", "ids"}


def has_text(s: str) -> bool:
    return bool(HAS_WORD.search(s)) and not DATE_LIKE.match(s.strip())


def html_units(root: Tag):
    """Yield the text-holding elements: those with a non-blank direct text node, or leaf-like inline-only elements."""
    for el in root.find_all(True):
        if el.name in SKIP or any(p.name in SKIP for p in el.parents):
            continue
        direct = any(isinstance(c, NavigableString) and c.strip() for c in el.children)
        if not direct:
            continue
        # the closest ancestor with direct text owns this element's text
        if any(any(isinstance(c, NavigableString) and c.strip() for c in p.children) for p in el.parents if isinstance(p, Tag) and p.name != "[document]"):
            continue
        yield el


def plot_calls(text: str):
    """Yield (start, end, [data, layout]) for each Plotly.newPlot call in a script."""
    dec = json.JSONDecoder()
    for m in re.finditer(r'Plotly\.newPlot\(\s*"[^"]+",\s*', text):
        i = m.end()
        data, j = dec.raw_decode(text, i)
        k = text.index("{", j)
        lay, e = dec.raw_decode(text, k)
        yield i, e, data, lay, j, k


def walk_strings(obj, fn, key=None):
    if isinstance(obj, dict):
        return {k: (v if k in NO_TEXT_KEYS else walk_strings(v, fn, k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [walk_strings(v, fn, key) for v in obj]
    if isinstance(obj, str) and has_text(obj) and not obj.startswith("#") and not obj.startswith("rgb"):
        return fn(obj)
    return obj


def main():
    missing_only = "--missing" in sys.argv
    tr = json.loads(DICT.read_text(encoding="utf-8")) if DICT.exists() else {}
    soup = BeautifulSoup(SRC.read_text(encoding="utf-8"), "html.parser")
    missing: dict[str, str] = {}
    used: set[str] = set()

    def t(s: str) -> str:
        if s in tr:
            used.add(s)
            return tr[s]
        missing[s] = ""
        return s

    # page text
    for el in list(html_units(soup)):
        src = el.decode_contents().strip()
        if not has_text(src):
            continue
        out = t(src)
        if out != src:
            el.clear()
            el.append(BeautifulSoup(out, "html.parser"))
    # attributes and the document title
    soup.html["lang"] = "vi"
    body = soup.body
    body["data-title"] = t(body["data-title"])  # <title> itself is a text unit, translated above
    # chart text
    for sc in soup.find_all("script"):
        s = sc.string
        if not s or "Plotly.newPlot" not in s:
            continue
        pieces, last = [], 0
        for i, e, data, lay, j, k in plot_calls(s):
            pieces += [s[last:i], json.dumps(walk_strings(data, t), ensure_ascii=False), s[j:k],
                       json.dumps(walk_strings(lay, t), ensure_ascii=False)]
            last = e
        pieces.append(s[last:])
        sc.string.replace_with("".join(pieces))

    if missing_only:
        (OUT / "report_vi_missing.json").write_text(json.dumps(missing, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(missing)} units without translation -> outputs/report_vi_missing.json; {len(used)} translated")
        return
    html = str(soup)
    # the page switcher sets the tab title from the <h1> and data-title; nothing else in the JS is shown
    DST.write_text(html, encoding="utf-8")
    print(f"wrote {DST} ({len(html) / 1e6:.1f} MB); {len(used)} units translated, {len(missing)} left in English")
    for s in list(missing)[:20]:
        print("  missing:", s[:110])


if __name__ == "__main__":
    main()
