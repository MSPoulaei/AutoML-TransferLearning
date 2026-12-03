#!/usr/bin/env python3
"""Convert any Markdown file to PDF: CommonMark/GFM -> HTML -> headless Chrome.

Works for English and Persian (or mixed) documents:
* Direction is detected from the text (``--dir auto``): mostly Arabic-script letters -> RTL.
* Persian text uses B Nazanin; Latin text and digits use Times. The Persian font is limited to
  Arabic-script code points, so English words inside Persian text fall through to Times.
* GFM tables, strikethrough, task lists, footnotes and YAML front matter (stripped). Lists
  may be nested with 2 spaces and need no blank line before them (CommonMark).
* Fenced code blocks are syntax-highlighted (Pygments) and always left-to-right.
* Math with $...$ and $$...$$ is rendered by KaTeX (loaded from a CDN; if it can't load,
  the TeX source is shown instead).
* Images and links resolve relative to the Markdown file. Raw HTML is passed through.

    python scripts/md2pdf.py report.md                 # -> report.pdf next to it
    python scripts/md2pdf.py docs/*.md --dir ltr       # several files
    python scripts/md2pdf.py notes.md -o out/notes.pdf --paper Letter --font-size 11pt

Requirements: markdown-it-py, mdit-py-plugins, pygments, and Google Chrome or Chromium.
Persian fonts are looked up in $PERSIAN_FONT_DIR (default ~/Documents/refigh/fonts).
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from mdit_py_plugins.footnote import footnote_plugin
from mdit_py_plugins.front_matter import front_matter_plugin
from mdit_py_plugins.tasklists import tasklists_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound

FONT_DIR = Path(os.environ.get("PERSIAN_FONT_DIR", Path.home() / "Documents/refigh/fonts"))
ARABIC = "؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿"
ARABIC_RANGES = "U+0600-06FF, U+0750-077F, U+FB50-FDFF, U+FE70-FEFF, U+200C-200F, U+066B-066C"
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"

CSS = """
@font-face {{ font-family: 'FaText'; src: url('{fa_regular}'); unicode-range: {ranges}; font-weight: normal; }}
@font-face {{ font-family: 'FaText'; src: url('{fa_bold}'); unicode-range: {ranges}; font-weight: bold; }}
@page {{ size: {paper}; margin: {margin}; }}
html {{ direction: {dir}; }}
body {{
  font-family: 'FaText', 'Times New Roman', 'Liberation Serif', 'Vazirmatn', 'Noto Naskh Arabic', serif;
  font-size: {font_size}; line-height: {line_height}; color: #111; text-align: justify;
}}
h1 {{ font-size: 1.5em; text-align: center; margin: 0 0 4pt; }}
h2 {{ font-size: 1.17em; margin: 8pt 0 2pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; }}
h3 {{ font-size: 1.05em; margin: 8pt 0 2pt; }}
h4, h5, h6 {{ font-size: 1em; margin: 6pt 0 2pt; }}
h1, h2, h3, h4 {{ break-after: avoid; }}
p {{ margin: 3pt 0; }}
ul, ol {{ margin: 2pt 0; padding-inline-start: 18pt; }}
li {{ margin: 1pt 0; }}
li > p {{ margin: 0; }}
{rtl_lists}
table {{ border-collapse: collapse; margin: 4pt auto; font-size: 0.95em; break-inside: avoid; }}
th, td {{ border: 1px solid #999; padding: 1pt 8pt; text-align: center; }}
th {{ background: #eee; }}
p:has(+ table), p:has(+ p > img) {{ break-after: avoid; }}
img {{ display: block; margin: 4pt auto; max-width: 100%; }}
blockquote {{ margin: 4pt 0; padding: 2pt 10pt; border-inline-start: 3px solid #bbb; color: #444; }}
hr {{ border: 0; border-top: 1px solid #bbb; margin: 8pt 0; }}
a {{ color: #1a4f9c; text-decoration: none; }}
span[dir="ltr"] {{ white-space: nowrap; }}
code {{ direction: ltr; unicode-bidi: isolate; font-family: 'DejaVu Sans Mono', monospace; font-size: 0.82em;
        background: #f3f3f3; padding: 0 2pt; border-radius: 2pt; }}
pre {{ direction: ltr; text-align: left; background: #f6f6f6; border: 1px solid #e2e2e2; border-radius: 3pt;
       padding: 4pt 6pt; font-size: 0.8em; line-height: 1.35; white-space: pre-wrap; word-break: break-word;
       break-inside: avoid; }}
pre code {{ background: none; padding: 0; font-size: 1em; }}
.footnotes {{ font-size: 0.85em; border-top: 1px solid #bbb; margin-top: 8pt; }}
.task-list-item {{ list-style: none; }}
.math.block {{ direction: ltr; text-align: center; margin: 4pt 0; }}
.math.inline {{ direction: ltr; unicode-bidi: isolate; }}
/* classes used by the thesis reports */
.meta {{ text-align: center; font-size: 1em; color: #333; margin-bottom: 8pt; }}
.sign {{ text-align: {end}; font-weight: bold; margin: 2pt 0 0; }}
.refs {{ direction: ltr; text-align: left; font-size: 9pt; line-height: 1.25; margin-top: 2pt; border-top: 1px solid #bbb; }}
.refs p {{ margin: 2pt 0; }}
{pygments}
"""

MATH_JS = """
<link rel="stylesheet" href="{k}/katex.min.css">
<script src="{k}/katex.min.js"></script>
<script>
document.addEventListener("DOMContentLoaded", function () {{
  if (!window.katex) return;
  document.querySelectorAll(".math").forEach(function (el) {{
    try {{ katex.render(el.textContent, el, {{displayMode: el.classList.contains("block"), throwOnError: false}}); }}
    catch (e) {{}}
  }});
}});
</script>
"""


def _font(*names: str) -> str:
    for n in names:
        p = FONT_DIR / n
        if p.exists():
            return p.as_uri()
    return ""


def _highlight(code: str, lang: str, _attrs) -> str:
    try:
        lexer = get_lexer_by_name(lang) if lang else TextLexer()
    except ClassNotFound:
        lexer = TextLexer()
    return highlight(code, lexer, HtmlFormatter(nowrap=True))


def detect_direction(text: str) -> str:
    """'rtl' if Arabic-script letters make up at least 30% of the letters outside code."""
    prose = re.sub(r"```.*?```|`[^`]*`|<[^>]+>|\]\([^)]*\)", " ", text, flags=re.S)
    arabic = len(re.findall(f"[{ARABIC}]", prose))
    latin = len(re.findall(r"[A-Za-z]", prose))
    return "rtl" if arabic and arabic / (arabic + latin) >= 0.3 else "ltr"


def to_html(text: str, direction: str, args) -> str:
    md = (
        MarkdownIt("commonmark", {"html": True, "highlight": _highlight})
        .enable(["table", "strikethrough"])
        .use(front_matter_plugin)
        .use(footnote_plugin)
        .use(tasklists_plugin)
    )
    if not args.no_math:
        # allow_digits/allow_space off: "$10/day and $100/month" stays text, not math.
        md.use(dollarmath_plugin, double_inline=True, allow_digits=False, allow_space=False)
    body = md.render(text)
    math = 'class="math' in body  # load KaTeX only when there is math to render
    rtl = direction == "rtl"
    css = CSS.format(
        fa_regular=_font("B Nazanin.ttf"), fa_bold=_font("B Nazanin Bold.ttf", "B Nazanin.ttf"), ranges=ARABIC_RANGES,
        paper=args.paper, margin=args.margin, dir=direction, font_size=args.font_size, line_height=args.line_height,
        # RTL documents: Persian numerals in numbered lists. LTR documents: each paragraph takes its
        # direction from its own text, so an occasional Persian paragraph reads right-to-left.
        rtl_lists="ol { list-style-type: persian; }" if rtl
        else "p, li, h2, h3, h4, h5, h6, blockquote { unicode-bidi: plaintext; text-align: start; }"
             " h1, td, th { unicode-bidi: plaintext; }", end="left" if rtl else "right",
        pygments=HtmlFormatter().get_style_defs("pre"),
    )
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = html.escape(m.group(1).strip()) if m else "document"
    lang = "fa" if rtl else "en"
    return (
        f'<!DOCTYPE html><html lang="{lang}" dir="{direction}"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{css}</style>{MATH_JS.format(k=KATEX) if math else ''}</head><body>{body}</body></html>"
    )


def chrome() -> str:
    for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        if shutil.which(c):
            return shutil.which(c)
    sys.exit("md2pdf: Google Chrome or Chromium is required")


def convert(src: Path, out: Path | None, args) -> Path:
    text = src.read_text(encoding="utf-8")
    direction = detect_direction(text) if args.dir == "auto" else args.dir
    out = out or src.with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Written next to the source so relative image and link paths resolve.
    tmp = src.parent / f".md2pdf_{src.stem}.html"
    tmp.write_text(to_html(text, direction, args), encoding="utf-8")
    try:
        subprocess.run(
            [chrome(), "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
             "--allow-file-access-from-files", "--virtual-time-budget=10000",
             f"--print-to-pdf={out.resolve()}", tmp.resolve().as_uri()],
            check=True, capture_output=True,
        )
    finally:
        if args.keep_html:
            print(f"html: {tmp}")
        else:
            tmp.unlink(missing_ok=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert Markdown to PDF (English, Persian or mixed).")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="output PDF (only with a single input file)")
    ap.add_argument("--dir", choices=["auto", "rtl", "ltr"], default="auto", help="text direction (default: detect)")
    ap.add_argument("--paper", default="A4", help="A4, Letter, ... (CSS @page size)")
    ap.add_argument("--margin", default="1.3cm 1.7cm")
    ap.add_argument("--font-size", default="12pt")
    ap.add_argument("--line-height", default="1.5")
    ap.add_argument("--no-math", action="store_true", help="don't treat $...$ as math")
    ap.add_argument("--keep-html", action="store_true", help="keep the intermediate HTML for debugging")
    args = ap.parse_args(argv)
    if args.out and len(args.files) > 1:
        ap.error("--out works with one input file; outputs default to <name>.pdf next to each file")
    for f in args.files:
        print(convert(f, args.out, args))


if __name__ == "__main__":
    main()
