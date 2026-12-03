"""Render a thesis report to PDF. Kept for existing commands; the general tool is md2pdf.py.

    .venv/bin/python scripts/render_report.py reports/01_1405-09-12.md
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from md2pdf import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:])
