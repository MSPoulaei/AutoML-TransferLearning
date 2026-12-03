"""md2pdf: direction detection and Markdown -> HTML (no browser needed)."""

import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from md2pdf import detect_direction, to_html  # noqa: E402

ARGS = Namespace(paper="A4", margin="1cm", font_size="12pt", line_height="1.5", no_math=False)


def test_direction_detection_ignores_code_and_counts_letters():
    assert detect_direction("# گزارش\n\nاین یک متن فارسی با چند واژهٔ English است.") == "rtl"
    assert detect_direction("# Report\n\nPlain English text with one word فارسی.") == "ltr"
    assert detect_direction("سلام\n\n```python\n" + "x = 1\n" * 200 + "```") == "rtl"


def test_commonmark_lists_tables_code_and_front_matter():
    md = "---\ntitle: x\n---\n# T\nText\n- a\n  - b\n\n| h |\n|---|\n| 1 |\n\n```python\nprint(1)\n```\n"
    out = to_html(md, "ltr", ARGS)
    assert "title: x" not in out  # front matter stripped
    assert out.count("<ul>") == 2  # 2-space nesting, no blank line needed
    assert "<table>" in out and "<pre>" in out


def test_dollar_amounts_are_not_math_but_tex_is():
    out = to_html("The quota is $10/day and $100/month.", "ltr", ARGS)
    assert "katex" not in out and 'class="math' not in out
    out = to_html("Inline $\\alpha+\\beta$ here.", "ltr", ARGS)
    assert 'class="math inline"' in out and "katex.min.js" in out


def test_rtl_documents_get_persian_list_numbers_and_rtl_root():
    out = to_html("# گزارش\n\n1. یک\n2. دو\n", "rtl", ARGS)
    assert 'dir="rtl"' in out and "list-style-type: persian" in out
