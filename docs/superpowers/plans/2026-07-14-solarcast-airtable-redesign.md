# SolarCast AI Airtable Editorial Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. The user explicitly chose inline execution without subagents. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign the existing seven-slide SolarCast AI presentation into an Airtable-inspired editorial deck with restrained content-driven animations and Korean pronunciation cues in speaker notes.

**Architecture:** Keep the single-file HTML and current navigation/presenter runtime contract, but replace the audience CSS and slide markup with a White → Coral → White → Cream → Forest → White → Ink surface rhythm. Add reusable reveal classes and a small runtime hook that restarts per-slide animations, draws the demo graph and utilization gauge, and counts the performance number from 0.00 to 2.66.

**Tech Stack:** Semantic HTML5, embedded CSS, inline SVG, embedded vanilla JavaScript, Python standard-library checks and server, Codex in-app browser.

## Global Constraints

- Modify only `presentation/solarcast-ai-presentation.html` for the product change.
- Preserve exactly seven `.slide` sections and seven `<aside class="notes">` sections.
- Preserve `?preview=N`, `?presenter=N`, hash navigation, fullscreen, overview, quick notes, and synchronized presenter mode.
- Add no external CSS, JavaScript, image, font, or animation dependency.
- Use the palette and typography principles in `docs/superpowers/specs/2026-07-14-solarcast-airtable-redesign-design.md`.
- Audience surfaces must follow White → Coral → White → Cream → Forest → White → Ink.
- Remove grid backdrops, aurora/radial background washes, glowing sun/orbit art, glow shadows, and 700–900 display weights.
- Use display font weights from 400 through 500; use 600 only for tiny system labels when unavoidable, never for display headlines or metrics.
- Add content-driven motion for slide entry, slide 2 connector, slide 3 form and chart, slide 4 formula and gauge, slide 5 counter and bars, slide 6 mosaic, and slide 7 closing copy.
- Respect `prefers-reduced-motion` by revealing all content immediately.
- Add `AI(에이아이)`, `nMAE(엔엠에이이)`, `MWh(메가와트시)`, `R²(알 제곱)`, `NumPy(넘파이)`, `pandas(판다스)`, and `Streamlit(스트림릿)` to speaker notes at the first relevant reading point.
- Keep current metric values: 2.66%, 14.05 MWh, 61.21 MWh, R² 0.9518, and about 77% lower MAE.
- Preserve the user's conversational five-minute script and do not add new technical sections.

---

### Task 1: Redesign, animate, and verify the complete single-file deck

**Files:**

- Reference: `/Users/yakisoba/Downloads/DESIGN-airtable.md`
- Reference: `docs/superpowers/specs/2026-07-14-solarcast-airtable-redesign-design.md`
- Modify: `presentation/solarcast-ai-presentation.html`

**Interfaces:**

- Consumes: the approved surface rhythm, token palette, current slide content, notes, and existing browser runtime.
- Produces: the same presentation URL and presenter URL with a new editorial design and restartable animations.

- [ ] **Step 1: Run the redesign acceptance check and confirm it fails on the old deck**

Run:

```bash
python3 - <<'PY'
from pathlib import Path

text = Path('presentation/solarcast-ai-presentation.html').read_text(encoding='utf-8')
required = [
    '--signature-coral', '--signature-forest', '--signature-cream',
    'surface-white', 'surface-coral', 'surface-cream', 'surface-forest', 'surface-ink',
    'data-motion="draw-chart"', 'data-motion="count-metric"',
    'nMAE(엔엠에이이)', 'MWh(메가와트시)', 'R²(알 제곱)',
    'NumPy(넘파이)', 'pandas(판다스)', 'Streamlit(스트림릿)',
]
missing = [item for item in required if item not in text]
assert not missing, f'missing redesign requirements: {missing}'
PY
```

Expected: failure listing the Airtable surface classes, motion hooks, and pronunciation cues that are absent from the old deck.

- [ ] **Step 2: Replace the audience design tokens and base presentation chrome**

Use the following embedded CSS token contract:

```css
:root {
  --ink: #181d26;
  --body: #333840;
  --muted: #41454d;
  --hairline: #dddddd;
  --canvas: #ffffff;
  --surface-soft: #f8fafc;
  --signature-coral: #aa2d00;
  --signature-forest: #0a2e0e;
  --signature-cream: #f5e9d4;
  --signature-peach: #fcab79;
  --signature-mint: #a8d8c4;
  --signature-yellow: #f4d35e;
  --signature-mustard: #d9a441;
}
```

Implement exact surface classes:

```css
.surface-white { background: var(--canvas); color: var(--ink); }
.surface-coral { background: var(--signature-coral); color: white; }
.surface-cream { background: var(--signature-cream); color: var(--ink); }
.surface-forest { background: var(--signature-forest); color: white; }
.surface-ink { background: var(--ink); color: white; }
```

Use solid-color progress and system chrome. Remove background grid layers, radial atmosphere, glow shadows, and decorative gradients from the audience deck. Keep the slide at a responsive 16:9 ratio and preserve `.notes { display:none !important; }`.

- [ ] **Step 3: Replace all seven audience slide layouts**

Keep the existing order and `data-title` values while applying these exact classes and structures:

```html
<section class="slide surface-white ..." data-title="소개">...</section>
<section class="slide surface-coral ..." data-title="주제 선정">...</section>
<section class="slide surface-white ..." data-title="사용 흐름">...</section>
<section class="slide surface-cream ..." data-title="핵심 아이디어">...</section>
<section class="slide surface-forest ..." data-title="모델 결과">...</section>
<section class="slide surface-white ..." data-title="배운 점과 확장">...</section>
<section class="slide surface-ink ..." data-title="마무리">...</section>
```

Required compositions:

| Slide | Composition |
|---|---|
| 1 | Large regular-weight editorial headline at left, presenter meta below, flat coral sunrise geometry at right |
| 2 | No card shells; two typographic reason columns separated by a connector line and small `그래서` label |
| 3 | One product-window frame containing a left form rail and right result pane with 24-hour SVG graph |
| 4 | Left explanation and flat gauge; right oversized three-part formula and one hairline annotation |
| 5 | Large `2.66%` metric at left; two thin MAE comparison bars and R² context at right |
| 6 | Uneven peach, mint, yellow, cream mosaic for NumPy, machine learning, Streamlit, current state, and next step |
| 7 | Left-aligned conclusion on ink surface; small flat coral circle and crossing hairlines at lower right |

Do not use the same card size in consecutive mosaic items. Do not reintroduce a glowing circle, orbit rings, uniform three-card grid, or dark glass cards.

- [ ] **Step 4: Add reusable motion CSS and markup hooks**

Add these motion hooks to content elements:

```html
data-reveal="up"
data-reveal="fade"
data-reveal="line"
data-motion="draw-chart"
data-motion="fill-gauge"
data-motion="count-metric"
data-motion="grow-bar"
```

Use CSS variables for controlled staggering:

```css
[data-reveal] { --delay: 0ms; }
.slide.is-active [data-reveal="up"] { animation: reveal-up 420ms cubic-bezier(.2,.7,.2,1) both; animation-delay: var(--delay); }
.slide.is-active [data-reveal="fade"] { animation: reveal-fade 360ms ease both; animation-delay: var(--delay); }
.slide.is-active [data-reveal="line"] { animation: reveal-line 560ms ease both; animation-delay: var(--delay); transform-origin: left; }
.slide.is-active [data-motion="draw-chart"] { animation: draw-chart 900ms ease both; animation-delay: var(--delay); }
.slide.is-active [data-motion="fill-gauge"] { animation: fill-gauge 760ms ease both; animation-delay: var(--delay); }
.slide.is-active [data-motion="grow-bar"] { animation: grow-bar 720ms ease both; animation-delay: var(--delay); transform-origin: left; }
```

Set each element's `--delay` inline in 70–100ms increments. Under `prefers-reduced-motion: reduce`, force opacity 1, transform none, stroke dash offsets 0, and animation duration `.01ms`.

- [ ] **Step 5: Add runtime animation restart and metric count-up**

Add a `restartMotion(slide)` function and call it from `go()` after the active class changes:

```javascript
function restartMotion(slide) {
  slide.querySelectorAll('[data-reveal],[data-motion]').forEach(function (node) {
    node.style.animation = 'none';
    void node.offsetWidth;
    node.style.animation = '';
  });
  var metric = slide.querySelector('[data-motion="count-metric"]');
  if (!metric || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    if (metric) metric.textContent = '2.66%';
    return;
  }
  var start = performance.now();
  function tick(now) {
    var progress = Math.min(1, (now - start) / 850);
    metric.textContent = (2.66 * (1 - Math.pow(1 - progress, 3))).toFixed(2) + '%';
    if (progress < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
```

Keep all current navigation and presenter synchronization paths unchanged.

- [ ] **Step 6: Add Korean pronunciation cues to speaker notes**

Use these exact phrases in the first relevant note sentences:

```text
AI(에이아이)
nMAE(엔엠에이이) 2.66%
14.05MWh(메가와트시)
61.21MWh(메가와트시)
R²(알 제곱) 0.9518
NumPy(넘파이)
pandas(판다스)
Streamlit(스트림릿)
```

Do not add the pronunciation strings to audience-facing text. Keep total speaker-note length between 400 and 540 spacing-separated Korean tokens.

- [ ] **Step 7: Restyle presenter mode without changing its behavior**

Update the embedded presenter document to use an Ink page, white/cream panels, 10–12px radii, hairline borders, coral and mint status dots, and no radial background or glow shadows. Current and next previews remain iframe-based and use the audience slides unchanged. Preserve Korean labels, timer, buttons, keyboard controls, and `BroadcastChannel` synchronization.

- [ ] **Step 8: Run static acceptance checks**

Run:

```bash
python3 - <<'PY'
from html.parser import HTMLParser
from pathlib import Path

text = Path('presentation/solarcast-ai-presentation.html').read_text(encoding='utf-8')

class Parser(HTMLParser):
    def __init__(self):
        super().__init__(); self.slides=[]; self.notes=[]; self.in_note=False; self.note=[]; self.refs=[]
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs); classes = attrs.get('class', '').split()
        if tag == 'section' and 'slide' in classes: self.slides.append(classes)
        if tag == 'aside' and 'notes' in classes: self.in_note=True; self.note=[]
        ref = attrs.get('href') or attrs.get('src')
        if tag in {'link','script','img'} and ref and not ref.startswith(('data:','#')): self.refs.append(ref)
    def handle_endtag(self, tag):
        if tag == 'aside' and self.in_note: self.notes.append(' '.join(self.note)); self.in_note=False
    def handle_data(self, data):
        if self.in_note and data.strip(): self.note.append(data.strip())

p = Parser(); p.feed(text)
expected = ['surface-white','surface-coral','surface-white','surface-cream','surface-forest','surface-white','surface-ink']
assert len(p.slides) == len(p.notes) == 7
assert [next(name for name in expected if name in classes) for classes, name in zip(p.slides, expected)] == expected
assert not p.refs, p.refs
for phrase in ['AI(에이아이)','nMAE(엔엠에이이)','MWh(메가와트시)','R²(알 제곱)','NumPy(넘파이)','pandas(판다스)','Streamlit(스트림릿)']:
    assert phrase in ' '.join(p.notes), phrase
for hook in ['data-motion="draw-chart"','data-motion="fill-gauge"','data-motion="count-metric"','data-motion="grow-bar"','restartMotion']:
    assert hook in text, hook
total = sum(len(note.split()) for note in p.notes)
assert 400 <= total <= 540, total
print(f'PASS: surfaces={expected}, slides=7, notes=7, words={total}, assets=0')
PY

git diff --check
```

Expected: one `PASS` line with all seven surfaces, seven slides, seven notes, a 400–540 word count, and zero external assets; `git diff --check` prints nothing.

- [ ] **Step 9: Verify all presentation behaviors in a browser**

Serve the repository and open the presentation:

```bash
python3 -m http.server 8766 --bind 127.0.0.1
```

Verify:

1. Slides 1–7 follow the approved surface order and have no horizontal or vertical overflow.
2. Slide 2 connector draws after both reasons appear.
3. Slide 3 inputs stagger and the graph line draws.
4. Slide 4 formula staggers and the gauge fills.
5. Slide 5 counts from 0.00 to 2.66 and both comparison bars grow.
6. Slide 6 uneven mosaic rises in sequence.
7. Slide 7 conclusion reveals without decorative glow.
8. `O`, `N`, `S`, arrows, `Home`, `End`, and `F` retain their behavior.
9. `?presenter=5` shows current slide 5, next slide 6, Korean notes, and timer.
10. Presenter navigation moves the audience window through `BroadcastChannel`.
11. Fresh audience and presenter tabs have no application console errors.

- [ ] **Step 10: Run regression tests and commit**

Run:

```bash
python3 -m pytest tests
git diff --check
git status --short
```

Expected: all repository tests pass, the diff check is silent, and the presentation HTML is the only product file changed after the committed design and plan documents.

Commit:

```bash
git add presentation/solarcast-ai-presentation.html docs/superpowers/plans/2026-07-14-solarcast-airtable-redesign.md
git commit -m "솔라캐스트 발표 디자인 전면 개편"
```
