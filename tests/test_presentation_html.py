from html.parser import HTMLParser
from pathlib import Path


PRESENTATION = (
    Path(__file__).resolve().parents[1]
    / "presentation"
    / "solarcast-ai-presentation.html"
)


class SlideParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.slide_classes = []

    def handle_starttag(self, tag, attrs):
        classes = set(dict(attrs).get("class", "").split())
        if tag == "section" and "slide" in classes:
            self.slide_classes.append(classes)


def test_every_slide_uses_the_shared_white_canvas():
    parser = SlideParser()
    parser.feed(PRESENTATION.read_text(encoding="utf-8"))

    assert len(parser.slide_classes) == 7
    assert all("surface-white" in classes for classes in parser.slide_classes)
    assert all("on-dark" not in classes for classes in parser.slide_classes)
