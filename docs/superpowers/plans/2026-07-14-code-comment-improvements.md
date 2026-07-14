# Code Comment Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** SolarCast AI의 실행 코드를 처음 읽는 개발자가 데이터 흐름과 중요한 설계 결정을 코드 안에서 바로 이해할 수 있도록 한국어 설명을 보강한다.

**Architecture:** 동작과 공개 인터페이스는 바꾸지 않고 모듈 설명, 함수 docstring, 복잡한 분기 앞의 이유 중심 주석만 추가한다. 함수명만 다시 말하는 주석은 피하고, 데이터 누수 방지·행 순서 복원·중복 집계·프레젠테이션 화면 동기화처럼 코드만으로 의도를 오해하기 쉬운 부분을 우선한다.

**Tech Stack:** Python 3.14, pandas, scikit-learn, Streamlit, JavaScript, pytest

## Global Constraints

- 기존 동작, 데이터 스키마, 화면 문구는 변경하지 않는다.
- 주석과 docstring은 한국어로 쓰되 코드 식별자와 단위는 원문을 유지한다.
- 테스트 함수명처럼 이미 의도가 명확한 코드는 불필요하게 주석으로 반복하지 않는다.
- 원래 작업 폴더의 미추적 프레젠테이션 HTML은 수정하거나 스테이징하지 않는다.
- 현재 프레젠테이션과 맞지 않던 미커밋 테스트 기대값은 원래 작업 폴더에서 58개 전체 통과를 확인한 뒤 동일하게 반영한다.

---

### Task 1: 예측 파이프라인 설명 보강

**Files:**
- Modify: `src/demo.py`
- Modify: `src/evaluate.py`
- Modify: `src/features.py`
- Modify: `src/load_data.py`
- Modify: `src/predict.py`
- Modify: `src/preprocess.py`
- Modify: `src/train.py`

**Interfaces:**
- Consumes: 기존 DataFrame 스키마와 모델 번들 `model`, `features`, `target`, `metadata` 키
- Produces: 동작 변화 없이 모듈/함수 설명과 설계 의도를 담은 주석

- [ ] **Step 1: 모듈과 공개 함수에 역할 중심 docstring 추가**

예시 형식:

```python
def build_model_frame(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """원천별 표준 프레임을 학습 가능한 단일 시간순 데이터로 합친다."""
```

- [ ] **Step 2: 코드만으로 이유를 알기 어려운 변환에 인라인 주석 추가**

대상은 고유 시각 단위 분할, 타깃 이력 피처 제외, 예측 전 임시 행 번호 복원, 이용률-발전량 환산, 중복키 평균 집계다.

- [ ] **Step 3: 문법과 핵심 단위 테스트 확인**

Run: `python3 -m compileall -q src && python3 -m pytest -q tests/test_demo.py tests/test_evaluate.py tests/test_features.py tests/test_load_data.py tests/test_predict.py tests/test_preprocess.py tests/test_train.py`

Expected: exit 0, 관련 테스트 모두 통과

### Task 2: 분석 스크립트와 Streamlit UI 설명 보강

**Files:**
- Modify: `scripts/analyze_solar_data.py`
- Modify: `app/streamlit_app.py`

**Interfaces:**
- Consumes: `data/raw`의 5개 CSV, `outputs`의 모델 평가 산출물
- Produces: 기존 분석 산출물과 UI를 그대로 유지하는 설명 주석

- [ ] **Step 1: 분석 단계별 목적과 데이터 단위를 docstring으로 기록**

`DatasetSpec`, 프로파일링, 결측/중복/기간 분석, 제주 월별 대조, 보고서 생성, 전체 orchestration의 입력과 산출 의도를 설명한다.

- [ ] **Step 2: Streamlit의 모델 선택, 캐시, 24시간 예측, 평가 탭 흐름 설명**

CSS 자체를 줄마다 해설하지 않고, 데이터 로딩과 렌더링 경계를 함수 docstring 및 섹션 주석으로 표시한다.

- [ ] **Step 3: 문법 확인**

Run: `python3 -m compileall -q app scripts`

Expected: exit 0

### Task 3: 프레젠테이션 런타임 설명 보강

**Files:**
- Modify: `presentation/solarcast-ai-presentation.html`
- Modify: `presentation/solarcast-ai-presentation 복사본.html`
- Modify: `tests/test_presentation_copy_motion.py`

**Interfaces:**
- Consumes: 키보드 입력, URL의 `preview`/`presenter`, `BroadcastChannel`, iframe 메시지
- Produces: 기존 슬라이드 이동·미리보기·발표자 화면 동작을 유지하는 JavaScript 섹션 주석

- [ ] **Step 1: 실행 모드와 상태 동기화 경계 설명**

일반 덱, overview iframe 미리보기, 발표자 창의 세 모드와 `BroadcastChannel` 역할을 주석으로 남긴다.

- [ ] **Step 2: 애니메이션 재시작과 키보드 제어 설명**

강제 reflow가 필요한 이유와 접근성의 reduced-motion 처리를 설명한다.

- [ ] **Step 3: 현재 프레젠테이션 문구에 맞춘 테스트 기대값 반영**

전처리 설명은 현재 슬라이드의 지역 정규화·중복 집계 문구를 검사하고, 확장 방향과 마무리 팀 소개가 유지되는지도 함께 검증한다.

- [ ] **Step 4: 프레젠테이션 구조 테스트 확인**

Run: `python3 -m pytest -q tests/test_presentation_html.py tests/test_presentation_copy_motion.py`

Expected: exit 0, 프레젠테이션 테스트 모두 통과

### Task 4: 전체 검증과 게시

**Files:**
- Verify: 위에서 수정한 파일과 이 계획 문서

**Interfaces:**
- Consumes: 전체 변경 diff와 pytest 결과
- Produces: 주석 전용 커밋, 원격 브랜치, 초안 PR

- [ ] **Step 1: 변경 범위와 공백 오류 확인**

Run: `git diff --check && git diff --stat && git status --short`

Expected: 공백 오류 없음, 계획된 파일만 변경

- [ ] **Step 2: 전체 테스트 실행**

Run: `python3 -m pytest -q`

Expected: exit 0, 전체 테스트 통과

- [ ] **Step 3: 계획된 파일만 스테이징하고 커밋**

```bash
git add src app/streamlit_app.py scripts/analyze_solar_data.py \
  presentation/solarcast-ai-presentation.html \
  'presentation/solarcast-ai-presentation 복사본.html' \
  tests/test_presentation_copy_motion.py \
  docs/superpowers/plans/2026-07-14-code-comment-improvements.md
git commit -m "코드 흐름 설명 주석 보강"
```

- [ ] **Step 4: 원격 브랜치 푸시 및 초안 PR 생성**

Run: `git push -u origin codex/improve-code-comments`

Expected: 원격 추적 브랜치 생성 성공

## Self-Review

- 모든 실행 코드 영역이 Task 1~3에 포함된다.
- 테스트는 동작 변경이 없으므로 수정하지 않는다.
- 구현을 뒤로 미루는 자리표시자 표현이 없다.
- 코드 식별자와 파일 경로가 현재 저장소와 일치한다.
