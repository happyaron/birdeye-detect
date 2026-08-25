"""HTML report renderer and thumbnail writer.

Self-contained: no external CDN, no jQuery. The output is a single HTML5
page that references ``thumbs/*.jpg`` via relative paths and ships a tiny
inline-vanilla-JS sorter so the user can click column headers to re-sort
without a network.

The sort handler keys on a ``data-sort`` attribute per cell so numeric
columns sort numerically (criterion 23: pre-sorted by ``focus_score``
ascending — worst first).
"""

from __future__ import annotations

import csv
import hashlib
import html
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..output.csv_writer import BATCH_COLUMNS, CsvSchemaMismatch

log = logging.getLogger(__name__)

THUMB_MAX_EDGE = 320
THUMB_QUALITY = 80


def _short_hash(path: Path) -> str:
    """8-hex prefix of MD5(abs path) — used to disambiguate thumbnail name collisions."""
    return hashlib.md5(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:8]


def thumbnail_name(raw_path: Path, used_names: set[str]) -> str:
    """Return a unique thumbnail filename ``<stem>.jpg`` for ``raw_path``.

    When two RAWs share a stem across subdirectories the second invocation
    receives ``<stem>__<8-hex>.jpg`` instead.
    """
    raw_path = Path(raw_path)
    stem = raw_path.stem
    candidate = f"{stem}.jpg"
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate
    disambiguated = f"{stem}__{_short_hash(raw_path)}.jpg"
    used_names.add(disambiguated)
    return disambiguated


def write_thumbnail(
    rgb: np.ndarray | None,
    preview_jpeg_bytes: bytes | None,
    dest: Path,
) -> bool:
    """Resize and write a JPEG thumbnail. Returns True on success.

    Source preference: the embedded JPEG preview (decoded lazily via PIL's
    JPEG draft mode — libjpeg DCT-domain downsample at 1/2, 1/4, or 1/8
    so a full-size 8192-pixel embedded preview only fully decodes ~1k
    pixels). Falls back to the full RGB ndarray if the RAW lacked a
    preview.
    """
    try:
        from PIL import Image
    except ImportError:
        log.warning("Pillow unavailable; skipping thumbnail write")
        return False

    from io import BytesIO

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if preview_jpeg_bytes is not None and len(preview_jpeg_bytes) > 0:
            img = Image.open(BytesIO(preview_jpeg_bytes))
            # draft() asks libjpeg to decode at 1/2/4/8 of full size.
            # Combined with the explicit thumbnail() call below, this gives
            # the smallest possible decode work for a downscaled output.
            try:
                img.draft("RGB", (THUMB_MAX_EDGE, THUMB_MAX_EDGE))
            except (AttributeError, OSError):
                pass
            img.thumbnail((THUMB_MAX_EDGE, THUMB_MAX_EDGE))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(dest, "JPEG", quality=THUMB_QUALITY)
            return True

        if rgb is None or rgb.size == 0:
            return False
        img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        img.thumbnail((THUMB_MAX_EDGE, THUMB_MAX_EDGE))
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(dest, "JPEG", quality=THUMB_QUALITY)
        return True
    except OSError as exc:
        log.warning("failed to write thumbnail %s: %s", dest, exc)
        return False


# ---------------------------------------------------------------------------
# Report rendering — reads the on-disk CSV so the HTML reflects every row,
# including ones written by prior resumed invocations.
# ---------------------------------------------------------------------------

_HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>birdeye report</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 16px; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 6px 10px; border-bottom: 1px solid #ddd; text-align: left; vertical-align: top; }
th { background: #f4f4f4; cursor: pointer; user-select: none; }
th:hover { background: #e8e8e8; }
img { max-height: 96px; }
tr.perfect { background: #e6ffe6; }
tr.good { background: #f0fff0; }
tr.soft { background: #fffbe6; }
tr.missed { background: #ffe6e6; }
tr.no_af_data, tr.no_detection { background: #f4f4f4; }
.suggestions { font-size: 0.9em; color: #444; }
.triage-badge {
  display: inline-block;
  padding: 1px 6px;
  margin-left: 6px;
  border-radius: 3px;
  background: #ddd;
  color: #333;
  font-size: 0.75em;
}
.preview-badge {
  display: inline-block;
  padding: 1px 6px;
  margin-left: 6px;
  border-radius: 3px;
  background: #d6e7ff;
  color: #1a4480;
  font-size: 0.75em;
}
</style>
</head>
<body>
<h1>birdeye report</h1>
<p>Sorted by focus_score ascending (worst first). Click a column header to re-sort.</p>
"""

_SORT_JS = """<script>
(function () {
  const table = document.querySelector("table.sortable");
  if (!table) return;
  const headers = table.querySelectorAll("th[data-sort]");
  const tbody = table.tBodies[0];
  let lastSorted = null;
  let asc = true;
  headers.forEach((th, idx) => {
    th.addEventListener("click", () => {
      asc = lastSorted === idx ? !asc : true;
      lastSorted = idx;
      const type = th.dataset.sort;
      const rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort((a, b) => {
        const av = a.cells[idx].dataset.value || a.cells[idx].textContent.trim();
        const bv = b.cells[idx].dataset.value || b.cells[idx].textContent.trim();
        let cmp;
        if (type === "num") {
          const na = parseFloat(av); const nb = parseFloat(bv);
          if (isNaN(na) && isNaN(nb)) cmp = 0;
          else if (isNaN(na)) cmp = 1;
          else if (isNaN(nb)) cmp = -1;
          else cmp = na - nb;
        } else {
          cmp = av.localeCompare(bv);
        }
        return asc ? cmp : -cmp;
      });
      rows.forEach(r => tbody.appendChild(r));
    });
  });
})();
</script>
"""


def _safe_float(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("inf")  # unknowns sort last


def _row_score(row: dict[str, str]) -> float:
    return _safe_float(row.get("focus_score", ""))


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        return []
    rows: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return []
        if tuple(header) != BATCH_COLUMNS:
            # Fail loud — silently returning an empty list would render an
            # empty report and hide upstream corruption. Caller decides
            # whether to skip the HTML step or abort the batch.
            raise CsvSchemaMismatch(
                f"HTML render: results.csv header mismatch in {csv_path}"
            )
        for raw in reader:
            if not raw:
                continue
            rows.append(dict(zip(header, raw, strict=False)))
    return rows


def _row_for_html(
    row: dict[str, str],
    thumb_lookup: dict[str, str],
    include_json_link: bool,
    out_dir: Path | None = None,
) -> str:
    file_path = row.get("file", "")
    verdict = row.get("verdict", "")
    focus_score = row.get("focus_score", "")
    confidence = row.get("confidence", "")
    camera = row.get("camera", "")
    lens = row.get("lens", "")
    iso = row.get("iso", "")
    suggestions_cell = row.get("suggestions", "")
    suggestion_items = [s for s in suggestions_cell.split(";") if s]
    triage_skipped = row.get("triage_skipped", "").strip().lower() == "true"
    score_substrate = row.get("score_substrate", "").strip().lower()
    verdict_html = html.escape(verdict)
    if triage_skipped:
        verdict_html += '<span class="triage-badge">triage-skipped</span>'
    if score_substrate == "preview":
        verdict_html += '<span class="preview-badge">preview</span>'

    thumb_name = thumb_lookup.get(file_path, "")
    if thumb_name:
        thumb_html = f'<img src="thumbs/{html.escape(thumb_name)}" alt="thumbnail">'
    else:
        thumb_html = ""

    file_name = Path(file_path).name
    sugg_html = (
        "<div class='suggestions'>"
        + "<br>".join(html.escape(s) for s in suggestion_items)
        + "</div>"
    ) if suggestion_items else ""

    json_link = ""
    if include_json_link:
        # Sidecar lives next to the RAW (not inside out_dir). Render the link
        # relative to out_dir so the report stays portable across machines;
        # fall back to absolute when the sidecar isn't reachable via a
        # relative path (different drive, parent of out_dir, etc.).
        sidecar_name = Path(file_path).name + ".birdeye.json"
        sidecar_abs = Path(file_path).parent / sidecar_name
        href: str
        if out_dir is not None:
            try:
                href = str(sidecar_abs.resolve().relative_to(out_dir.resolve()))
            except ValueError:
                try:
                    import os
                    href = os.path.relpath(sidecar_abs, out_dir)
                except ValueError:
                    href = str(sidecar_abs)
        else:
            href = str(sidecar_abs)
        json_link = f'<a href="{html.escape(href)}">json</a>'

    verdict_class = html.escape(verdict) if verdict else ""

    return (
        f'<tr class="{verdict_class}">'
        f'<td>{thumb_html}</td>'
        f'<td data-value="{html.escape(file_name)}">{html.escape(file_name)}</td>'
        f'<td data-value="{html.escape(verdict)}">{verdict_html}</td>'
        f'<td data-value="{html.escape(focus_score)}">{html.escape(focus_score)}</td>'
        f'<td data-value="{html.escape(confidence)}">{html.escape(confidence)}</td>'
        f'<td>{html.escape(camera)} / {html.escape(lens)}</td>'
        f'<td data-value="{html.escape(iso)}">{html.escape(iso)}</td>'
        f'<td>{sugg_html}</td>'
        f'<td>{json_link}</td>'
        "</tr>"
    )


def render_report(
    out_dir: Path,
    csv_path: Path,
    thumb_lookup: dict[str, str],
    include_json_link: bool = False,
) -> Path:
    """(Re)render ``out_dir/report.html`` from the CSV on disk.

    ``thumb_lookup`` maps absolute RAW path -> thumbnail filename inside
    ``out_dir/thumbs/``. Files without a thumbnail get an empty cell.
    """
    out_dir = Path(out_dir)
    rows = _read_csv_rows(Path(csv_path))
    # Phase-2 contract: pre-sorted by focus_score ascending (worst first).
    rows.sort(key=_row_score)

    head = _HTML_HEAD
    head += (
        '<table class="sortable">'
        "<thead><tr>"
        '<th>thumb</th>'
        '<th data-sort="str">filename</th>'
        '<th data-sort="str">verdict</th>'
        '<th data-sort="num">focus_score</th>'
        '<th data-sort="str">confidence</th>'
        "<th>camera/lens</th>"
        '<th data-sort="num">iso</th>'
        "<th>suggestions</th>"
        "<th>json</th>"
        "</tr></thead><tbody>"
    )

    body_rows = "".join(
        _row_for_html(r, thumb_lookup, include_json_link, out_dir=out_dir)
        for r in rows
    )

    tail = "</tbody></table>\n" + _SORT_JS + "</body></html>\n"

    report_path = out_dir / "report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(head + body_rows + tail, encoding="utf-8")
    return report_path


def empty_report(out_dir: Path) -> Path:
    """Render an empty report (used when the batch processed nothing new)."""
    out_dir = Path(out_dir)
    body = (
        _HTML_HEAD
        + '<table class="sortable"><thead><tr><th>thumb</th>'
        '<th data-sort="str">filename</th>'
        '<th data-sort="str">verdict</th>'
        '<th data-sort="num">focus_score</th>'
        '<th data-sort="str">confidence</th>'
        "<th>camera/lens</th>"
        '<th data-sort="num">iso</th>'
        "<th>suggestions</th>"
        "<th>json</th>"
        "</tr></thead><tbody></tbody></table>\n"
        + _SORT_JS
        + "</body></html>\n"
    )
    report_path = out_dir / "report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(body, encoding="utf-8")
    return report_path


def _serialize_cfg(cfg: Any) -> dict[str, Any]:
    """Best-effort cfg-to-dict for downstream JSON; tolerant of partials."""
    out: dict[str, Any] = {}
    for k in dir(cfg):
        if k.startswith("_"):
            continue
        try:
            v = getattr(cfg, k)
        except Exception:  # noqa: BLE001
            continue
        if callable(v):
            continue
        out[k] = v
    return out
