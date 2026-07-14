# SolarCast AI Presentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan as one bundled implementation task. Repository instructions override the skill's default per-task dispatch: use one implementation agent, then one independent reviewer after implementation.

**Goal:** Build a seven-slide, approximately five-minute SolarCast AI presentation as one self-contained HTML file with an embedded presenter view and revised Korean speaker notes.

**Architecture:** Adapt the installed `html-ppt` `presenter-mode-reveal` full-deck template, but inline the necessary layout CSS, `tokyo-night` design tokens, and runtime JavaScript so the result has no local asset dependencies. The single document owns audience slides, hidden `<aside class="notes">` scripts, keyboard navigation, overview and notes overlays, and a separate synchronized presenter window.

**Tech Stack:** Semantic HTML5, embedded CSS, embedded vanilla JavaScript, CSS/SVG charts, Python standard-library HTTP server for local verification, Codex in-app browser for visual and interaction checks.

## Global Constraints

- Create exactly one presentation artifact: `presentation/solarcast-ai-presentation.html`.
- Do not modify the model, Streamlit application, datasets, training pipeline, or existing outputs.
- Start from the installed `presenter-mode-reveal` template at `/Users/yakisoba/.codex/skills/html-ppt`, using `git show HEAD:templates/full-decks/presenter-mode-reveal/index.html`, its `style.css`, shared `assets/base.css`, `assets/themes/tokyo-night.css`, `assets/animations/animations.css`, and `assets/runtime.js` as the source material.
- The output must work without local CSS, JavaScript, font, image, or data files. Use a system font stack and inline CSS/SVG only.
- Use seven 16:9 slides and target approximately five minutes at normal Korean speaking speed.
- Keep the tone friendly, light, and understandable to non-AI high-school training participants while remaining credible to judges.
- Include speaker-only text only inside `<aside class="notes">` elements.
- Use current repository metrics: nMAE `2.66%`, R² `0.9518`, utilization-route MAE `14.05 MWh`, and direct-route MAE `61.21 MWh`.
- Describe nMAE as a test-data metric normalized by facility capacity; do not claim guaranteed real-world error.
- Do not imply that real-time weather APIs are connected.
- Preserve unrelated user changes and do not edit files outside the presentation artifact during implementation.

---

### Task 1: Build and verify the complete single-file presentation

**Files:**

- Reference: `docs/superpowers/specs/2026-07-14-solarcast-presentation-design.md`
- Reference: `README.md`
- Reference: `outputs/metrics.json`
- Reference: `app/streamlit_app.py`
- Create: `presentation/solarcast-ai-presentation.html`

**Interfaces:**

- Consumes: current SolarCast AI metrics and UI behavior from the repository, plus the installed `presenter-mode-reveal` template source.
- Produces: a self-contained browser document with seven `.slide` sections, seven `.notes` sections, hash-based navigation, `F` fullscreen, `O` overview, `N` quick notes, and `S` synchronized presenter mode.

- [ ] **Step 1: Record a failing structural check before the file exists**

Run:

```bash
python3 - <<'PY'
from pathlib import Path

path = Path("presentation/solarcast-ai-presentation.html")
assert path.exists(), f"missing: {path}"
PY
```

Expected: failure containing `missing: presentation/solarcast-ai-presentation.html`.

- [ ] **Step 2: Read the approved specification and template sources completely**

Run:

```bash
sed -n '1,260p' docs/superpowers/specs/2026-07-14-solarcast-presentation-design.md
git -C /Users/yakisoba/.codex/skills/html-ppt show HEAD:templates/full-decks/presenter-mode-reveal/index.html
git -C /Users/yakisoba/.codex/skills/html-ppt show HEAD:templates/full-decks/presenter-mode-reveal/style.css
git -C /Users/yakisoba/.codex/skills/html-ppt show HEAD:assets/base.css
git -C /Users/yakisoba/.codex/skills/html-ppt show HEAD:assets/themes/tokyo-night.css
git -C /Users/yakisoba/.codex/skills/html-ppt show HEAD:assets/animations/animations.css
git -C /Users/yakisoba/.codex/skills/html-ppt show HEAD:assets/runtime.js
```

Expected: the complete approved design and all template ingredients needed for the single-file adaptation.

- [ ] **Step 3: Create the seven-slide semantic content structure**

Create `presentation/solarcast-ai-presentation.html` with this exact slide order and audience-facing content contract:

```html
<main class="deck" aria-label="SolarCast AI 발표">
  <section class="slide is-active" data-title="소개">...</section>
  <section class="slide" data-title="주제 선정">...</section>
  <section class="slide" data-title="사용 흐름">...</section>
  <section class="slide" data-title="핵심 아이디어">...</section>
  <section class="slide" data-title="모델 결과">...</section>
  <section class="slide" data-title="배운 점과 확장">...</section>
  <section class="slide" data-title="마무리">...</section>
</main>
```

Use the following content mapping:

| Slide | Audience message | Required visual |
|---|---|---|
| 1 | `날씨로 미리 보는 태양광 발전량` / `SolarCast AI` / `장원준 팀 · 이주한` | Sun and energy motif, project identity |
| 2 | `왜 태양광 발전량이었을까?` / trustworthy weather data + useful differentiated topic | Two large reason cards joined by an arrow |
| 3 | `조건을 고르면, 하루 발전 흐름이 보입니다` | `입력 → 예측 → 결과` flow and a small 24-hour curve |
| 4 | `발전량보다 먼저, 이용률을 예측했습니다` | Utilization gauge and `예상 이용률 × 설비 용량 = 예상 발전량` |
| 5 | `테스트 데이터 기준 평균 오차 2.66%` | Large 2.66% figure, comparison bars for MAE 14.05 vs 61.21, small R² 0.9518 |
| 6 | `배운 기술을 하나의 작동하는 프로그램으로` | Data processing → ML → Streamlit, plus a short current/next panel |
| 7 | `날씨 데이터를 실제 예측 프로그램으로 연결했습니다` | Calm conclusion and `감사합니다` |

- [ ] **Step 4: Rewrite and embed the Korean speaker notes**

Add one `<aside class="notes">` to every slide. Each note must use conversational Korean, short paragraphs, `<strong>` for cue words, and a closing transition. Preserve the presenter's honest opening while shortening the apology. Use this timing budget:

```text
Slide 1: 35–40 seconds — greeting, one-line nervousness, start
Slide 2: 40–45 seconds — why weather data, why solar prediction
Slide 3: 40–45 seconds — input and output demonstration flow
Slide 4: 45–50 seconds — utilization idea in simple language
Slide 5: 45–50 seconds — nMAE meaning and honest performance claim
Slide 6: 40–45 seconds — learned technologies, current limitation, expansion
Slide 7: 20–30 seconds — one-sentence summary and thanks
```

The combined script should be approximately 400–520 Korean spacing-separated tokens and should not include stiff transitions such as `따라서`, `그러나`, or `이상으로 설명드린 바와 같이`.

- [ ] **Step 5: Inline the visual system and responsive slide layout**

Embed a single `<style>` block containing template-derived tokens and components. The design must expose these reusable variables and preserve the visual intent without external theme files:

```css
:root {
  --bg: #1a1b26;
  --surface: #24283b;
  --surface-2: #292e42;
  --text: #c0caf5;
  --muted: #9aa5ce;
  --sun: #ff9e64;
  --energy: #73daca;
  --accent: #7aa2f7;
  --violet: #bb9af7;
  --danger: #f7768e;
}
```

Required layout behavior:

```css
.slide {
  width: min(100vw, calc(100vh * 16 / 9));
  aspect-ratio: 16 / 9;
  overflow: hidden;
}
.notes { display: none; }
```

Use CSS cards, inline SVG, and CSS-drawn charts only. Avoid dense tables, code blocks, decorative particle effects, and small audience-facing copy.

- [ ] **Step 6: Inline the keyboard and presenter runtime**

Embed one `<script>` block adapted from the template runtime. It must implement these stable behaviors:

```text
ArrowLeft / PageUp: previous slide
ArrowRight / PageDown / Space: next slide
Home / End: first / last slide
F: fullscreen
O: overview overlay
N: quick notes overlay
S: open presenter window
R: reset presenter timer
Escape: close overlays
URL #/N: deep-link to slide N
?preview=N: show slide N only, without audience chrome
```

The presenter popup must show `현재 화면`, `다음 화면`, `발표 대본`, and `타이머`, and synchronize navigation with the audience window using `BroadcastChannel` with a `postMessage` fallback for previews. The popup must load the same single HTML URL with `?preview=N` for pixel-matched previews.

- [ ] **Step 7: Run static structural and content checks**

Run:

```bash
python3 - <<'PY'
from html.parser import HTMLParser
from pathlib import Path

path = Path("presentation/solarcast-ai-presentation.html")
text = path.read_text(encoding="utf-8")

class DeckParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.slides = 0
        self.notes = 0
        self.external_local_assets = []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "section" and "slide" in classes:
            self.slides += 1
        if tag == "aside" and "notes" in classes:
            self.notes += 1
        if tag in {"link", "script", "img"}:
            ref = attrs.get("href") or attrs.get("src")
            if ref and not ref.startswith(("data:", "#")):
                self.external_local_assets.append(ref)

parser = DeckParser()
parser.feed(text)
assert parser.slides == 7, parser.slides
assert parser.notes == 7, parser.notes
assert not parser.external_local_assets, parser.external_local_assets
for required in ["2.66%", "0.9518", "14.05", "61.21", "BroadcastChannel", "presenter"]:
    assert required in text, required
for marker in ("TO" + "DO", "T" + "BD", "PLACE" + "HOLDER"):
    assert marker.lower() not in text.lower(), marker
print("PASS: 7 slides, 7 notes, self-contained assets, metrics and presenter runtime present")
PY
```

Expected: `PASS: 7 slides, 7 notes, self-contained assets, metrics and presenter runtime present`.

- [ ] **Step 8: Serve and verify the deck interactively**

Run:

```bash
python3 -m http.server 8766 --bind 127.0.0.1
```

Open `http://127.0.0.1:8766/presentation/solarcast-ai-presentation.html` in the in-app browser and verify:

1. Slide 1 renders without clipping at the normal in-app viewport.
2. Right Arrow advances to `#/2`; Left Arrow returns to `#/1`.
3. `O` opens a seven-slide overview and selecting a thumbnail navigates correctly.
4. `N` shows only the current slide's speaker notes.
5. `S` opens the presenter window with current, next, script, and timer panels.
6. Navigation in either window stays synchronized.
7. `F` requests fullscreen without a JavaScript error.
8. Console logs contain no errors that block presentation behavior.

Capture representative screenshots of slides 1, 3, 5, and the presenter view. Check that no slide overflows vertically or renders text below the viewport.

- [ ] **Step 9: Measure the script and correct pacing or copy**

Run:

```bash
python3 - <<'PY'
from html.parser import HTMLParser
from pathlib import Path

class NotesParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_notes = False
        self.notes = []
        self.current = []
    def handle_starttag(self, tag, attrs):
        if tag == "aside" and "notes" in dict(attrs).get("class", "").split():
            self.in_notes = True
            self.current = []
    def handle_endtag(self, tag):
        if tag == "aside" and self.in_notes:
            self.notes.append(" ".join(self.current))
            self.in_notes = False
    def handle_data(self, data):
        if self.in_notes and data.strip():
            self.current.append(data.strip())

parser = NotesParser()
parser.feed(Path("presentation/solarcast-ai-presentation.html").read_text(encoding="utf-8"))
counts = [len(note.split()) for note in parser.notes]
total = sum(counts)
print("per-slide:", counts)
print("total:", total)
assert len(counts) == 7
assert 400 <= total <= 520, total
PY
```

Expected: seven per-slide counts and a total between `400` and `520`. If normal spoken rehearsal exceeds five minutes, shorten examples before deleting any required transition or metric explanation.

- [ ] **Step 10: Run repository regression checks and commit**

Run:

```bash
python3 -m pytest tests
git diff --check
git status --short
```

Expected: the existing test suite passes, `git diff --check` prints nothing, and only `presentation/solarcast-ai-presentation.html` is modified or untracked during this implementation task.

Commit:

```bash
git add presentation/solarcast-ai-presentation.html
git commit -m "솔라캐스트 5분 발표 자료 추가"
```

### Independent final review gate

After the implementation agent finishes, dispatch exactly one separate review agent. It must inspect the complete diff and the running presentation in one pass, checking specification coverage, metric accuracy, five-minute pacing, nontechnical clarity, single-file integrity, responsive layout, keyboard controls, presenter-mode synchronization, and console errors. If it reports issues, send the consolidated fixes back to the original implementation agent, re-run the relevant checks, and ask the same reviewer for one final confirmation.
