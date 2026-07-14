from html.parser import HTMLParser
from pathlib import Path
import re


PRESENTATION = (
    Path(__file__).resolve().parents[1]
    / "presentation"
    / "solarcast-ai-presentation 복사본.html"
)


class MotionDeckParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_slide = False
        self.slide_svg_counts = []

    def handle_starttag(self, tag, attrs):
        classes = set(dict(attrs).get("class", "").split())
        if tag == "section" and "slide" in classes:
            self.in_slide = True
            self.slide_svg_counts.append(0)
        elif self.in_slide and tag == "svg":
            self.slide_svg_counts[-1] += 1

    def handle_endtag(self, tag):
        if tag == "section" and self.in_slide:
            self.in_slide = False


def test_every_slide_has_svg_and_replayable_motion_hooks():
    html = PRESENTATION.read_text(encoding="utf-8")
    parser = MotionDeckParser()
    parser.feed(html)

    assert len(parser.slide_svg_counts) == 10
    assert all(count >= 1 for count in parser.slide_svg_counts)
    assert 'data-count-to="68"' in html
    assert 'data-count-to="2.66"' in html
    assert 'data-motion="trace"' in html
    assert 'data-motion="grow-x"' in html
    assert 'data-motion="grow-y"' in html
    assert 'data-motion="pop"' in html
    assert "function restartSlideMotion" in html
    assert "restartSlideMotion(slides[next])" in html


def test_copy_preserves_korean_pronunciation_cues_in_speaker_notes():
    html = PRESENTATION.read_text(encoding="utf-8")
    pronunciations = (
        "AI(에이아이)",
        "nMAE(엔엠에이이)",
        "MWh(메가와트시)",
        "R²(알 제곱)",
        "NumPy(넘파이)",
        "pandas(판다스)",
        "Streamlit(스트림릿)",
    )

    assert all(term in html for term in pronunciations)


def test_svg_charts_keep_geometry_and_avoid_overlapping_decoration():
    html = PRESENTATION.read_text(encoding="utf-8")
    svg_fragments = re.findall(r"<svg\b([^>]*)>(.*?)</svg>", html, re.S)

    stretched_circular_svgs = [
        attrs
        for attrs, body in svg_fragments
        if 'preserveAspectRatio="none"' in attrs and "<circle" in body
    ]

    assert stretched_circular_svgs == []
    assert 'class="reduction-viz"' not in html
    assert 'class="pipeline-links" viewBox="0 0 1150 230"' in html
    assert len(re.findall(r'<circle[^>]*data-motion="traveler"', html)) == 4


def test_copy_is_an_eight_minute_ten_slide_deck_with_real_technical_content():
    html = PRESENTATION.read_text(encoding="utf-8")

    assert len(re.findall(r'<section class="slide\b', html)) == 10
    assert html.count('<aside class="notes">') == 10
    assert html.count('data-total="10"') == 10
    assert 'data-slide="tech-deep-dive"' in html

    required_facts = (
        "5개 공공",
        "1,026,239",
        "845,235",
        "LightGBM(라이트지비엠)",
        "solar_elevation",
        "extraterrestrial_radiation",
        "69.6%",
        "61.21MWh(메가와트시)",
    )
    assert all(fact in html for fact in required_facts)

    notes = " ".join(re.findall(r'<aside class="notes">(.*?)</aside>', html, re.S))
    note_words = re.findall(r'[가-힣A-Za-z0-9²%.±]+', re.sub(r'<[^>]+>', ' ', notes))
    assert 650 <= len(note_words) <= 950
