"""Render a paper's first page to an image — the cheap way to cite a source on X.

Why this exists: a post containing a URL costs $0.200 vs $0.015 without (charged per
request, so moving the link to a reply does not help). But an IMAGE is attached via
media_ids, not as a URL in the post text — so a screenshot of the paper's first page
shows the title, authors and abstract, lets people find it, and keeps the post at
~$0.020 instead of $0.200. Roughly a 10x saving, and it is what the specimen account
The owner pointed at actually does.

Local rendering only (PyMuPDF): no external service, no LLM, a few hundred milliseconds.
"""
from __future__ import annotations

import re
import urllib.request
from pathlib import Path

from agent.common import paths
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.paper_image", "agent.log")

CACHE_DIR = paths.STATE_DIR / "paper_images"
HTTP_TIMEOUT = 60
# X rejects images over 5 MB; 2x zoom on a page is ~1500x2000 and lands well under it.
RENDER_ZOOM = 2.0
MAX_IMAGE_BYTES = 4_500_000
UA = "Mozilla/5.0 (compatible; companion/1.0; +research)"

_ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


class PaperImageError(RuntimeError):
    """Could not produce a first-page image."""


def arxiv_id_from(text: str) -> str | None:
    """Pull an arXiv id out of a URL or bare id ('2608.27454', '.../abs/2608.27454v1')."""
    m = _ARXIV_RE.search(text or "")
    return m.group(1) if m else None


def _download(url: str, dest: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
            data = r.read()
    except Exception as e:  # noqa: BLE001 - network failure must be a clean domain error
        raise PaperImageError(f"could not download {url}: {type(e).__name__}") from e
    if not data.startswith(b"%PDF"):
        raise PaperImageError(f"{url} did not return a PDF")
    dest.write_bytes(data)
    return dest


def render_first_page(pdf_path: Path, out_path: Path, zoom: float = RENDER_ZOOM) -> Path:
    """Render page 1 of a PDF to PNG, shrinking if it exceeds X's upload limit."""
    import pymupdf

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:  # noqa: BLE001
        raise PaperImageError(f"unreadable PDF: {e}") from e
    try:
        if doc.page_count < 1:
            raise PaperImageError("PDF has no pages")
        page = doc.load_page(0)
        for attempt_zoom in (zoom, 1.5, 1.0):
            pix = page.get_pixmap(matrix=pymupdf.Matrix(attempt_zoom, attempt_zoom))
            pix.save(out_path)
            if out_path.stat().st_size <= MAX_IMAGE_BYTES:
                LOG.info("rendered %s page 1 -> %s (%dx%d, %d bytes)", pdf_path.name,
                         out_path.name, pix.width, pix.height, out_path.stat().st_size)
                return out_path
        raise PaperImageError("rendered image stays above the size limit")
    finally:
        doc.close()


def arxiv_first_page(arxiv_id_or_url: str) -> Path:
    """Get a PNG of an arXiv paper's first page (cached). Returns the image path."""
    arxiv_id = arxiv_id_from(arxiv_id_or_url)
    if not arxiv_id:
        raise PaperImageError(f"no arXiv id found in {arxiv_id_or_url!r}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    png = CACHE_DIR / f"arxiv_{arxiv_id}.png"
    if png.is_file() and png.stat().st_size > 0:
        return png
    pdf = CACHE_DIR / f"arxiv_{arxiv_id}.pdf"
    if not pdf.is_file():
        _download(f"https://arxiv.org/pdf/{arxiv_id}", pdf)
    try:
        return render_first_page(pdf, png)
    finally:
        pdf.unlink(missing_ok=True)  # keep only the image; the PDF was a means


def first_page_image(source: str) -> Path:
    """First-page PNG for a paper, from an arXiv id/URL or a local PDF path.

    One entry point so callers never have to guess which kind of source they hold.
    """
    src = (source or "").strip()
    if not src:
        raise PaperImageError("no paper source given")
    if src.lower().endswith(".pdf") and ("/" in src or "\\" in src) and "arxiv.org" not in src.lower():
        return local_pdf_first_page(src)
    if arxiv_id_from(src):
        return arxiv_first_page(src)
    raise PaperImageError(f"unrecognised paper source {src!r} — give an arXiv id/URL or a "
                          "local .pdf path")


def local_pdf_first_page(pdf_path: str) -> Path:
    """First page of a PDF already on disk (e.g. one of the owner's cached books)."""
    src = Path(pdf_path)
    # Reuse the PC jail so this cannot reach arbitrary files.
    from agent.core.pc_tools import _safe_path
    src = _safe_path(str(src))
    if src.suffix.lower() != ".pdf":
        raise PaperImageError(f"not a PDF: {src.name}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"local_{src.stem[:60]}.png"
    if out.is_file() and out.stat().st_size > 0:
        return out
    return render_first_page(src, out)
