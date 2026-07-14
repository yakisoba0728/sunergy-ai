from html.parser import HTMLParser
from pathlib import Path
import base64
import hashlib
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
        self.slides = []
        self.current_slide = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = set(attributes.get("class", "").split())
        if tag == "section" and "slide" in classes:
            self.in_slide = True
            self.current_slide = {
                "title": attributes.get("data-title"),
                "data_slide": attributes.get("data-slide"),
                "notes": 0,
                "svgs": 0,
                "current": None,
                "total": None,
                "tech_stages": 0,
            }
            self.slides.append(self.current_slide)
        elif self.in_slide:
            if tag == "svg":
                self.current_slide["svgs"] += 1
            elif tag == "aside" and "notes" in classes:
                self.current_slide["notes"] += 1
            elif tag == "span" and "slide-number" in classes:
                self.current_slide["current"] = attributes.get("data-current")
                self.current_slide["total"] = attributes.get("data-total")
            elif tag == "article" and "tech-stage" in classes:
                self.current_slide["tech_stages"] += 1

    def handle_endtag(self, tag):
        if tag == "section" and self.in_slide:
            self.in_slide = False
            self.current_slide = None


def test_every_slide_has_svg_and_replayable_motion_hooks():
    html = PRESENTATION.read_text(encoding="utf-8")
    parser = MotionDeckParser()
    parser.feed(html)

    assert len(parser.slides) == 11
    assert all(slide["svgs"] >= 1 for slide in parser.slides)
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


def test_copy_is_an_eight_minute_eleven_slide_deck_with_real_technical_content():
    html = PRESENTATION.read_text(encoding="utf-8")

    assert len(re.findall(r'<section class="slide\b', html)) == 11
    assert html.count('<aside class="notes">') == 11
    assert html.count('data-total="11"') == 11
    assert 'data-slide="tech-deep-dive"' in html

    required_facts = (
        "5개 공공",
        "1,026,239",
        "845,235",
        "LightGBM(라이트지비엠)",
        "solar_elevation",
        "extraterrestrial_radiation",
        "R² 0.9518",
        "14.05MWh(메가와트시)",
    )
    assert all(fact in html for fact in required_facts)

    notes = " ".join(re.findall(r'<aside class="notes">(.*?)</aside>', html, re.S))
    note_words = re.findall(r'[가-힣A-Za-z0-9²%.±]+', re.sub(r'<[^>]+>', ' ', notes))
    assert 650 <= len(note_words) <= 1100


def test_copy_has_exact_per_slide_structure_and_technical_deep_dive():
    html = PRESENTATION.read_text(encoding="utf-8")
    parser = MotionDeckParser()
    parser.feed(html)

    assert [slide["title"] for slide in parser.slides] == [
        "소개",
        "주제 선정",
        "공공 데이터",
        "핵심 아이디어",
        "AI 원리",
        "입력 조건",
        "예측 결과",
        "기술 심화",
        "성능 비교",
        "확장 방향",
        "마무리",
    ]
    assert all(slide["notes"] == 1 for slide in parser.slides)
    assert all(slide["svgs"] >= 1 for slide in parser.slides)
    assert [slide["current"] for slide in parser.slides] == [str(i) for i in range(1, 12)]
    assert all(slide["total"] == "11" for slide in parser.slides)
    assert parser.slides[7]["data_slide"] == "tech-deep-dive"
    assert parser.slides[7]["tech_stages"] == 4
    assert 'data-chart="boosting-convergence"' in html
    assert all(term in html for term in ("결정나무", "오차를 보정", "LightGBM", "1,500개"))


def test_copy_describes_real_preprocessing_and_full_day_curve():
    html = PRESENTATION.read_text(encoding="utf-8")

    assert "단위를 정리" not in html
    assert "단위와 이름을 맞춘" not in html
    assert "사용자가 비워 둔 기상 입력" not in html
    assert "사용자가 일부 기상값을 비워 두면" not in html
    assert all(term in html for term in ("시간·지역·열 이름", "지역명을 정규화", "중복값을 집계"))

    assert 'data-chart="24-hour-forecast"' in html
    assert all(f'>{hour}</text>' in html for hour in ("00", "06", "12", "18", "24"))


def test_expansion_slide_is_positive_and_final_slide_reintroduces_the_team():
    html = PRESENTATION.read_text(encoding="utf-8")
    expansion = re.search(r'<section class="slide" data-title="확장 방향">(.*?)</section>', html, re.S)
    closing = re.search(r'<section class="slide" data-title="마무리">(.*?)</section>', html, re.S)

    assert expansion and closing
    assert all(term not in expansion.group(1) for term in ("LIMIT", "한계", "제한", "고정 보장"))
    assert all(term in expansion.group(1) for term in ("지역 데이터 확대", "실시간 기상 연결", "발전소 맞춤 예측"))
    assert closing.group(1).count('class="closing-member"') == 3
    assert all(name in closing.group(1) for name in ("장원준", "이주한", "김동혁"))
    assert all(source in closing.group(1) for source in ("portrait-jang", "portrait-lee", "portrait-kim"))


def test_cover_introduces_all_three_team_members_with_embedded_portraits():
    html = PRESENTATION.read_text(encoding="utf-8")
    slides = re.findall(r'<section class="slide\b[^>]*>(.*?)</section>', html, re.S)
    cover = slides[0]
    cards = re.findall(r'<article class="team-member"[^>]*>(.*?)</article>', cover, re.S)

    expected_members = (
        (
            "장원준 프로필 사진",
            "팀장",
            "장원준",
            "데이터 전처리, 발표자료 제작",
            "portrait-jang",
        ),
        (
            "이주한 프로필 사진",
            "팀원",
            "이주한",
            "데이터 수집, 대본 작성, 발표",
            "portrait-lee",
        ),
        (
            "김동혁 프로필 사진",
            "팀원",
            "김동혁",
            "데이터 전처리, 모델 학습, 발표자료 제작",
            "portrait-kim",
        ),
    )

    assert cover.count('class="team-roster"') == 1
    assert cover.count('class="team-member"') == 3
    assert cover.count('class="solar-visual') == 1
    assert sum(slide.count('class="team-roster"') for slide in slides[1:]) == 0
    assert sum(slide.count('class="team-member"') for slide in slides[1:]) == 0
    assert sum(slide.count('class="solar-visual') for slide in slides[1:]) == 0

    actual_members = []
    portrait_hashes = []
    for card in cards:
        image = re.search(r'<img class="([^"]+)" src="([^"]+)" alt="([^"]+)">', card)
        role = re.search(r'<span class="team-role">([^<]+)</span>', card)
        name = re.search(r'<strong class="team-name">([^<]+)</strong>', card)
        duty = re.search(r'<p class="team-duty">([^<]+)</p>', card)
        assert image and role and name and duty
        image_classes, src, alt = image.groups()
        portrait_class = next(
            class_name for class_name in image_classes.split() if class_name.startswith("portrait-")
        )
        assert "team-portrait" in image_classes.split()
        assert src.startswith("data:image/jpeg;base64,")
        portrait = base64.b64decode(src.removeprefix("data:image/jpeg;base64,"), validate=True)
        assert portrait.startswith(b"\xff\xd8\xff")
        assert portrait.endswith(b"\xff\xd9")
        assert 50 * 1024 < len(portrait) < 500 * 1024
        portrait_hashes.append(hashlib.sha256(portrait).hexdigest())
        actual_members.append((alt, role.group(1), name.group(1), duty.group(1), portrait_class))

    assert actual_members == list(expected_members)
    assert len(set(portrait_hashes)) == 3
    assert "assets/team/" not in cover

    portrait_css = re.search(r'\.team-portrait\s*\{(.*?)\}', html, re.S)
    assert portrait_css and "object-fit: cover" in portrait_css.group(1)
    assert ".portrait-jang { object-position: 50% 32%; }" in html
    assert ".portrait-lee { object-position: 50% 43%; }" in html
    assert ".portrait-kim { object-position: 50% 38%; }" in html
    assert ".cover-solar-decoration" in html

    assert "날짜와 날씨로 읽는" in cover
    assert "태양광 발전량" in cover
    assert "날짜·시간과 기상 데이터를 실제로 작동하는 발전량 예측 프로그램으로 연결했습니다." in cover
    assert "팀장 장원준" in cover
    assert "팀원 이주한과 김동혁" in cover
    assert "발표는 제가, 이주한이 맡았습니다" in cover
