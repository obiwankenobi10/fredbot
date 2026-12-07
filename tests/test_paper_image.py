"""Paper first-page rendering: id parsing, jail reuse, and cost accounting."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.actions import paper_image
from agent.actions.x_poster import MEDIA_COST, POST_COST, estimate_thread_cost


@pytest.mark.parametrize("src,expected", [
    ("2608.27454", "2608.27454"),
    ("https://arxiv.org/abs/2608.27454", "2608.27454"),
    ("https://arxiv.org/abs/2608.27454v2", "2608.27454"),
    ("arxiv.org/pdf/2510.10232", "2510.10232"),
    ("no id here", None),
])
def test_arxiv_id_parsing(src, expected):
    assert paper_image.arxiv_id_from(src) == expected


def test_unrecognised_source_refused():
    with pytest.raises(paper_image.PaperImageError):
        paper_image.first_page_image("just some words")
    with pytest.raises(paper_image.PaperImageError):
        paper_image.first_page_image("")


def test_local_pdf_reuses_the_pc_jail():
    """A local PDF path must not escape the allowed roots."""
    with pytest.raises(Exception):  # PcToolError or PaperImageError, both are refusals
        paper_image.first_page_image(r"C:\Windows\System32\somewhere\x.pdf")


# ------------------------------------------------------------------ cost accounting
def test_image_is_far_cheaper_than_a_link():
    """The whole point: an image cites the paper for ~1/10th the cost of a URL."""
    with_image, note = estimate_thread_cost("clean text", None, has_image=True)
    with_link, _ = estimate_thread_cost("text https://arxiv.org/abs/1234.5678", None)
    assert with_image == pytest.approx(POST_COST + MEDIA_COST)   # 0.020
    assert with_link == pytest.approx(0.200)
    assert with_image < with_link / 5
    assert "cheaper" in note


def test_link_in_reply_is_flagged_as_wasteful():
    _total, note = estimate_thread_cost("main", "https://arxiv.org/abs/1234.5678")
    assert "image of the first page" in note   # steers toward the cheap option


def test_plain_post_unchanged():
    total, note = estimate_thread_cost("no link no image", None)
    assert total == POST_COST and "single post" in note
