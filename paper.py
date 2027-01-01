"""The paper look every page shares: title and abstract, numbered sections, ruled tables, numbered figures.

The typeface and colours are in .streamlit/config.toml. Start a page with ``start``; after that,
sections, tables and figures number themselves.
"""

from __future__ import annotations

import base64
from datetime import date
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from score_outcomes import percent

FONTS = Path(__file__).resolve().parent / "static"
PIECES = """
.paper-by { text-align: center; line-height: 1.35; margin: 0 0 1rem; }
.paper-by span { opacity: .7; font-size: .92rem; }
.paper-abstract { max-width: 44rem; margin: 0 auto .8rem; line-height: 1.45; }
.paper-abstract b { display: block; text-align: center; margin-bottom: .2rem; }
.paper-caption { font-size: .95rem; margin: .2rem 0 .45rem; line-height: 1.4; }
.paper-scroll { overflow-x: auto; }
.paper-scroll table {
  width: 100%; border-collapse: collapse; border-top: 1.6px solid currentColor; border-bottom: 1.6px solid currentColor;
  font-size: .97rem; line-height: 1.35;
}
.paper-scroll th { font-weight: 400; text-align: left; vertical-align: bottom; border-bottom: 1px solid currentColor; }
.paper-scroll th, .paper-scroll td { padding: .3rem .6rem; }
.paper-scroll td { vertical-align: baseline; }
.paper-scroll th:first-child, .paper-scroll td:first-child { padding-left: .1rem; }
.paper-scroll th:last-child, .paper-scroll td:last-child { padding-right: .1rem; }
.paper-scroll .lines { white-space: pre; }
.paper-scroll .number { text-align: right; font-variant-numeric: tabular-nums; }
.paper-scroll td.number { white-space: nowrap; }
"""
STYLE = f"""<style>
.stMainBlockContainer {{ max-width: 62rem; }}
.stMainBlockContainer h1 {{ text-align: center; padding-bottom: .3rem; }}
{PIECES}
@media print {{ header, .stToolbar, .stButton, .stForm {{ display: none !important; }} }}
</style>"""


class _Head:
    """The top of the page, filled in once the page knows what it's about."""

    def __init__(self):
        self._place = st.empty()

    def write(self, title: str, abstract: str | None = None, when: date | None = None) -> None:
        with self._place.container():
            st.title(title, anchor=False)
            when = when or date.today()
            st.html(f'<p class="paper-by">StockPig<br><span>{when:%B} {when.day}, {when.year}</span></p>')
            if abstract:
                st.html(f'<div class="paper-abstract"><b>Abstract</b>{escape(abstract)}</div>')


def start(title: str) -> _Head:
    """Call once at the top of every page. The title can be changed later with ``write``."""
    st.html(STYLE)
    st.session_state["_paper"] = {"Section": 0, "Table": 0, "Figure": 0}
    head = _Head()
    head.write(title)
    return head


def _next(kind: str) -> int:
    numbers = st.session_state["_paper"]
    numbers[kind] += 1
    return numbers[kind]


def section(title: str) -> None:
    st.header(f"{_next('Section')}\u2003{title}", anchor=False)


def subsection(title: str) -> None:
    st.subheader(title, anchor=False)


def _caption(kind: str, text: str) -> str:
    return f'<p class="paper-caption"><b>{kind} {_next(kind)}.</b> {escape(text)}</p>'


def table_html(data: pd.DataFrame, **formats: str) -> str:
    numeric = [
        pd.api.types.is_numeric_dtype(data[name]) or data[name].fillna("").astype(str).str.fullmatch(r".*\d%|[\d.]*").all()
        for name in data.columns
    ]

    def shown(name, value) -> str:
        if pd.isna(value):
            return ""
        return escape(format(value, formats[name]) if name in formats else str(value))

    def row(tag: str, cells) -> str:
        kinds = ["number" if right else "lines" if "\n" in cell else "" for cell, right in zip(cells, numeric)]
        return "<tr>" + "".join(f'<{tag} class="{kind}">{cell}</{tag}>' for kind, cell in zip(kinds, cells)) + "</tr>"

    body = "".join(row("td", [shown(n, v) for n, v in zip(data.columns, values)]) for values in data.itertuples(index=False))
    return (
        f'<div class="paper-scroll"><table><thead>{row("th", [escape(str(n)) for n in data.columns])}</thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def table(data: pd.DataFrame, caption: str, **formats: str) -> None:
    """A ruled table with every row visible. A cell keeps its own line breaks.

    ``formats`` are Python format codes by column, such as ``MAE=".2f"``.
    """
    st.html(_caption("Table", caption) + table_html(data, **formats))


def percents(data: pd.DataFrame) -> pd.DataFrame:
    """Turn "... %" columns of 0-100 numbers into text that never claims certainty."""
    return data.rename(columns={name: name[:-2] for name in data.columns if name.endswith(" %")}).assign(**{
        name[:-2]: [percent(value / 100, 1) for value in data[name]] for name in data.columns if name.endswith(" %")
    })


def figure(chart, caption: str) -> None:
    st.altair_chart(chart, width="stretch")
    st.html(_caption("Figure", caption))


def document(title: str, abstract: str, parts: list[str], when: date | None = None) -> str:
    """A page that stands alone, for printing: everything it needs is inside it."""
    when = when or date.today()
    faces = "".join(
        f"@font-face {{ font-family: Paper; font-weight: {weight}; src: url(data:font/woff2;base64,"
        f"{base64.b64encode((FONTS / name).read_bytes()).decode()}) format('woff2'); }}\n"
        for name, weight in (("KaTeX_Main-Regular.woff2", 400), ("KaTeX_Main-Bold.woff2", 700))
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{escape(title)}</title>
<style>
{faces}
body {{ margin: 0 auto; max-width: 56rem; padding: 2rem; color: #111; background: #fff;
  font: 1rem/1.4 Paper, "Latin Modern Roman", "Times New Roman", serif; }}
h1 {{ text-align: center; font-weight: 400; font-size: 1.8rem; margin: 0 0 .4rem; }}
h2 {{ font-size: 1.25rem; margin: 1.6rem 0 .4rem; }}
h2 span {{ margin-right: .8em; }}
figure {{ margin: 1rem 0; }}
svg {{ display: block; width: 100%; height: auto; }}
.new-page {{ break-before: page; }}
{PIECES}
@media print {{
  @page {{ margin: .6in; }}
  body {{ max-width: none; padding: 0; font-size: 10pt; }}
  .paper-scroll {{ overflow: visible; }}
  .paper-scroll table {{ font-size: 9pt; }}
  .paper-scroll th, .paper-scroll td {{ padding: .2rem .35rem; }}
  h2, .paper-caption {{ break-after: avoid; }}
  figure, tr {{ break-inside: avoid; }}
}}
</style>
</head>
<body>
<h1>{escape(title)}</h1>
<p class="paper-by">StockPig<br><span>{when:%B} {when.day}, {when.year}</span></p>
<div class="paper-abstract"><b>Abstract</b>{escape(abstract)}</div>
{"".join(parts)}
</body>
</html>
"""
