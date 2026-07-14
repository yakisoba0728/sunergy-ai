# SolarCast AI 8분 발표 확장 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 기존 7장 단일 HTML 발표를 같은 디자인의 10장·약 8분 발표로 확장하고, 실제 데이터·모델·검증 기술을 보여주는 심화 페이지를 추가한다.

**Architecture:** 기존 `presenter-mode-reveal` 런타임, 다크 토큰, SVG 모션, `<aside class="notes">` 구조는 유지한다. 발표 HTML과 해당 구조 테스트만 함께 변경하며, 10장 흐름은 소개 → 선정 이유 → 데이터 → 이용률 아이디어 → 입력 → 결과 → 기술 심화 → 성능 → 한계/확장 → 마무리로 고정한다.

**Tech Stack:** 단일 HTML, CSS, SVG, vanilla JavaScript, pytest, Python `HTMLParser`

## Global Constraints

- 수정 대상 발표는 `presentation/solarcast-ai-presentation 복사본.html`이며 원본과 `복사본 2.html`은 수정하지 않는다.
- 슬라이드와 `<aside class="notes">`는 각각 정확히 10개다.
- 기존 다크 Tokyo Night 계열 색상, 카드 구조, SVG 모션, 키보드 이동, 해시 딥링크, 발표자 모드를 유지한다.
- 모든 슬라이드에 SVG가 1개 이상 있고 `preserveAspectRatio="none"`인 SVG 안에 원형 요소를 두지 않는다.
- 7장은 실제 데이터·피처·모델·검증/서비스를 보여주는 기술 심화 페이지다.
- 대본에는 `LightGBM(라이트지비엠)`, `nMAE(엔엠에이이)`, `MAE(엠에이이)`, `MWh(메가와트시)`, `R²(알 제곱)` 발음을 병기한다.
- 기술 수치는 5개 공공 원천, 감독학습 1,026,239행, 이용률 학습 845,235행, nMAE 2.66%, MAE 14.05MWh, R² 0.9518, 주간 정확률 69.6%, 직접 예측 MAE 61.21MWh를 사용한다.

---

### Task 1: 10장·8분 발표와 기술 심화 페이지 구현

**Files:**
- Modify: `tests/test_presentation_copy_motion.py`
- Modify: `presentation/solarcast-ai-presentation 복사본.html`

**Interfaces:**
- Consumes: 기존 `.slide`, `.slide-inner`, `.card`, `[data-motion]`, `restartSlideMotion()`, `<aside class="notes">`, 해시 내비게이션 구조
- Produces: 10개 `.slide`, 10개 발표자 대본, `data-slide="tech-deep-dive"` 기술 심화 페이지, 10장용 페이지 번호

- [ ] **Step 1: 10장 구조와 실제 기술 콘텐츠를 요구하는 실패 테스트 작성**

`tests/test_presentation_copy_motion.py`의 슬라이드 수 기대값을 7에서 10으로 바꾸고 아래 테스트를 추가한다.

```python
def test_copy_is_an_eight_minute_ten_slide_deck_with_real_technical_content():
    html = PRESENTATION.read_text(encoding="utf-8")

    assert len(re.findall(r'<section class="slide\\b', html)) == 10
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
```

- [ ] **Step 2: 테스트가 요구사항 누락 때문에 실패하는지 확인**

Run: `python3 -m pytest tests/test_presentation_copy_motion.py -q`

Expected: 슬라이드 수가 7이어서 10장 단언이 실패하고, `data-slide="tech-deep-dive"`와 새 기술 수치가 없어 실패한다.

- [ ] **Step 3: HTML을 10장 흐름으로 재구성**

`presentation/solarcast-ai-presentation 복사본.html`의 기존 시각 토큰과 런타임을 유지하면서 슬라이드 본문을 다음 순서로 재배치한다.

```text
1 소개 / 2 선정 이유 / 3 공공 데이터 / 4 이용률 핵심 아이디어 / 5 입력 조건
6 예측 결과 / 7 기술 심화 / 8 성능 비교 / 9 한계와 확장 / 10 마무리
```

3장에는 5개 공공 원천과 1,026,239행·845,235행을 데이터 카드와 SVG 데이터 스트림으로 보여준다. 4장은 `예상 발전량 = 예측 이용률 × 설비용량`을 중심으로 구성한다. 기존 사용 흐름 페이지는 5장 입력과 6장 결과로 분리한다. 9장은 학습 지역 제한, 일부 입력값 중앙값 대치, 추가 데이터로 전국 확장 가능성을 균형 있게 제시한다.

- [ ] **Step 4: 고급 기술 심화 페이지 구현**

7장 `<section>`에 `data-slide="tech-deep-dive"`를 지정하고 데이터 → 피처 → 모델 → 검증/서비스의 4단 파이프라인을 구현한다.

```text
DATA: pandas · NumPy / 5개 공공 원천 / 1,026,239행
FEATURES: weather · calendar · region · capacity / solar_elevation / extraterrestrial_radiation
MODEL: LightGBM / utilization target / scikit-learn Pipeline
VALIDATE & SERVE: chronological split / test 1회 / Streamlit / pytest
```

각 단계는 실제 용어와 쉬운 한국어 한 줄을 함께 표시하고, 연결선은 넓은 `viewBox` 좌표로 카드 사이에서만 움직이게 한다.

- [ ] **Step 5: 8분 분량의 구어체 발표자 대본 작성**

각 장에 3~5개 짧은 문단을 넣고 전체 토큰 수를 테스트 기준 650~950개로 맞춘다. 7장은 전문 용어를 말한 직후 쉬운 설명을 붙이고, 8장은 지표가 실제 환경의 고정 보장 수치가 아니라 테스트 결과임을 명시한다. 1장은 긴장을 자연스럽게 언급하고 10장은 짧고 가볍게 감사 인사로 끝낸다.

- [ ] **Step 6: 구조 테스트 통과 확인**

Run: `python3 -m pytest tests/test_presentation_copy_motion.py -q`

Expected: 모든 발표 복사본 구조·모션 테스트 통과.

- [ ] **Step 7: 전체 테스트와 정적 문법 확인**

Run: `python3 -m pytest tests`

Expected: 실패 0개.

Run: `git diff --check`

Expected: 출력 없음, 종료 코드 0.

인라인 JavaScript는 HTML의 `<script>` 본문을 Node `new Function()`으로 파싱해 구문 오류가 없는지 확인한다.

- [ ] **Step 8: 브라우저에서 10장 통합 검증**

로컬 서버의 수정본 URL을 열고 `#/1`부터 `#/10`까지 확인한다. 각 장의 16:9 화면에서 가로·세로 오버플로, 텍스트/SVG 겹침, 찌그러진 원형, 콘솔 오류가 없어야 한다. 마지막에는 `#/1`을 사용자에게 보이는 deliverable 탭으로 남긴다.

- [ ] **Step 9: 변경 파일만 커밋**

```bash
git add -- tests/test_presentation_copy_motion.py 'presentation/solarcast-ai-presentation 복사본.html'
git commit -m '솔라캐스트 발표 10장 8분 구성 확장'
```
