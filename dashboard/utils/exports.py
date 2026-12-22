"""FlowCast dashboard - export helpers (Phase 13).

Downloadable artefacts for the dashboard:

* :func:`to_csv_bytes` / :func:`to_tsv_bytes` - in-memory CSV / TSV payloads for
  the "CSV export" module.
* :func:`figure_png_bytes` - optional Plotly chart image export; returns
  ``None`` when the optional ``kaleido`` dependency is not installed instead of
  failing the app.
* :func:`render_markdown` - assemble a Markdown report string.
* :func:`render_pdf` - assemble a multi-page PDF using matplotlib (already a
  project dependency), so PDF report generation needs no extra package.

Nothing here fabricates values: everything passed in is the real, persisted
metric/statistic/prediction data shown elsewhere in the dashboard.
"""

from __future__ import annotations

import io
import textwrap
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import pandas as pd

# ---------------------------------------------------------------------------
# Report model
# ---------------------------------------------------------------------------
@dataclass
class ReportSection:
    """One titled block of a generated report."""

    heading: str
    lines: List[str] = field(default_factory=list)
    table: Optional[pd.DataFrame] = None
    caption: str = ""


# ---------------------------------------------------------------------------
# Tabular exports
# ---------------------------------------------------------------------------
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a frame to UTF-8 CSV bytes (index omitted)."""
    return df.to_csv(index=False).encode("utf-8")


def to_tsv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a frame to UTF-8 TSV bytes (index omitted)."""
    return df.to_csv(index=False, sep="\t").encode("utf-8")


# ---------------------------------------------------------------------------
# Image export (optional dependency)
# ---------------------------------------------------------------------------
def has_png_export() -> bool:
    """Whether Plotly static image export is available (``kaleido`` installed)."""
    try:
        import kaleido  # noqa: F401
    except Exception:
        return False
    return True


def figure_png_bytes(fig, *, scale: float = 2.0) -> Optional[bytes]:
    """Export a Plotly figure to PNG bytes, or ``None`` if the engine is absent."""
    try:
        return fig.to_image(format="png", scale=scale)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def render_markdown(
    title: str,
    sections: Sequence[ReportSection],
    *,
    subtitle: str = "",
    meta: Optional[Dict[str, object]] = None,
) -> str:
    """Assemble a Markdown report string from a title and sections."""
    out: List[str] = [f"# {title}"]
    if subtitle:
        out += ["", f"_{subtitle}_"]
    if meta:
        out += ["", "| Field | Value |", "| --- | --- |"]
        out += [f"| {k} | {v} |" for k, v in meta.items()]
    for sec in sections:
        out += ["", f"## {sec.heading}"]
        if sec.caption:
            out += ["", sec.caption]
        if sec.lines:
            out += [""] + [f"- {line}" for line in sec.lines]
        if sec.table is not None and not sec.table.empty:
            out += ["", _df_to_markdown(sec.table)]
    return "\n".join(out) + "\n"


def _df_to_markdown(df: pd.DataFrame, *, max_rows: int = 60) -> str:
    """Render a frame as a GitHub-flavoured Markdown table."""
    data = df.head(max_rows)
    header = "| " + " | ".join(str(c) for c in data.columns) + " |"
    sep = "| " + " | ".join("---" for _ in data.columns) + " |"
    rows = [
        "| " + " | ".join(_fmt(v) for v in row) + " |"
        for row in data.itertuples(index=False)
    ]
    if len(df) > max_rows:
        rows.append(f"| _... {len(df) - max_rows} more rows ..._ |" + " |" * (len(data.columns) - 1))
    return "\n".join([header, sep, *rows])


def _fmt(value) -> str:
    """Format a cell value compactly for text reports."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


# ---------------------------------------------------------------------------
# PDF report (matplotlib PdfPages - no extra dependency)
# ---------------------------------------------------------------------------
# Page/text layout constants (US Letter, inches).
_PAGE_W, _PAGE_H = 8.5, 11.0
_LEFT, _RIGHT = 0.7 / _PAGE_W, 1 - 0.7 / _PAGE_W
_TOP, _BOTTOM = 0.93, 0.06
_WRAP = 108
_BODY_STEP = 0.0192

_STYLES = {
    "title": dict(size=17, weight="bold", color="#0b5f6b"),
    "subtitle": dict(size=10.5, color="#555555"),
    "meta": dict(size=8.5, color="#333333"),
    "heading": dict(size=12.5, weight="bold", color="#0b5f6b"),
    "body": dict(size=9.2, color="#111111"),
    "table": dict(size=8.0, color="#111111", family="monospace"),
    "caption": dict(size=8.4, color="#666666", style="italic"),
}


def has_pdf_export() -> bool:
    """PDF export uses matplotlib, which is always available."""
    return True


def render_pdf(
    title: str,
    sections: Sequence[ReportSection],
    *,
    subtitle: str = "",
    meta: Optional[Dict[str, object]] = None,
) -> bytes:
    """Render a multi-page PDF report and return its bytes.

    Uses :class:`matplotlib.backends.backend_pdf.PdfPages` so it works with the
    existing environment (no ``reportlab``/``kaleido`` required).
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    blocks: List[tuple] = [("title", title.upper())]
    if subtitle:
        blocks.append(("subtitle", subtitle))
    for k, v in (meta or {}).items():
        blocks.append(("meta", f"{k}: {v}"))
    blocks.append(("spacer", ""))

    for sec in sections:
        blocks.append(("heading", sec.heading))
        if sec.caption:
            blocks.append(("caption", sec.caption))
        for line in sec.lines:
            for wrapped in textwrap.wrap(str(line), _WRAP) or [""]:
                blocks.append(("body", wrapped))
        if sec.table is not None and not sec.table.empty:
            for row in _table_rows(sec.table):
                blocks.append(("table", row))
        blocks.append(("spacer", ""))

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, y = _new_page(plt)
        for kind, text in blocks:
            step = 0.011 if kind == "spacer" else _BODY_STEP
            if y - step < _BOTTOM:
                pdf.savefig(fig)
                plt.close(fig)
                fig, y = _new_page(plt)
            if kind != "spacer":
                style = _STYLES.get(kind, _STYLES["body"])
                fig.text(_LEFT, y, text, ha="left", va="top", **style)
            y -= step
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


def _new_page(plt):
    """Create a blank page and return it with the starting y coordinate."""
    fig = plt.figure(figsize=(_PAGE_W, _PAGE_H))
    fig.patch.set_facecolor("white")
    return fig, _TOP


def _table_rows(df: pd.DataFrame, *, max_rows: int = 45) -> List[str]:
    """Format a frame as fixed-width text rows (header + separator + body)."""
    data = df.head(max_rows)
    cols = [str(c) for c in data.columns]
    width = max(12, min(26, (105 // max(len(cols), 1))))
    header = "".join(c[:width].ljust(width) for c in cols)
    rows = [header, "-" * len(header)]
    for row in data.itertuples(index=False):
        rows.append("".join(_fmt(v)[:width].ljust(width) for v in row))
    if len(df) > max_rows:
        rows.append(f"... {len(df) - max_rows} more rows")
    return rows
