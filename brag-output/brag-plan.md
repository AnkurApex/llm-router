# Brag Plan: LLM Router

## What is this app?
A trained cost-aware LLM router (`all-MiniLM-L6-v2` + Ridge regression) on RouterBench that routes queries between GPT-4 (`gpt-4-1106-preview`) and Mixtral (`mistralai/mixtral-8x7b-chat`) in milliseconds, served via FastAPI and replayed in a Streamlit dashboard.

## The angle
Prompting an LLM to route to another LLM takes 634 ms. A frozen 384-dim MiniLM embedding + two Ridge models decides in 25.4 ms (7.8 ms on short prompts) and keeps 95.7% of GPT-4's quality at 41% of the cost—with honest, bootstrap-verified benchmarks.

## Hook (first 2-3 seconds)
"Why pay GPT-4 prices for every prompt?" — followed by a fast slam to `25.4 ms` routing vs `634 ms` LLM routing.

## Key moments (the middle)
- Simulated Streamlit dashboard replay (`dashboard/app.py`): cursor clicks "Reset counters and replay", progress bar fills, 4 KPI cards count up (`73%` to GPT-4, `41%` cost, `95.7%` quality, `$1.01` saved per 500 queries).
- Real task-routing split (`hellaswag` → `100%` GPT-4, `grade-school-math` → `0%` GPT-4) + the frozen cost-vs-quality curve (`94.3%` at `35%` cost vs `78.4%` for RouteLLM `bert`).
- Live `/route` demo: `"What is 17 * 23?"` → `Mixtral` in `11.0 ms` server-side.

## Outro / punchline
"LLM Router. 95.7% of GPT-4 quality. 41% of the cost. 25× faster than asking an LLM."

## User flow worth showing
1. Click "Reset counters and replay" in `dashboard/app.py` (or send `"What is 17 * 23?"` to `/route`).
2. Router embeds the prompt (left-truncated MiniLM) and computes `gap / extra_cost` in milliseconds, sending `hellaswag` to GPT-4 and `grade-school-math` to Mixtral.
3. Live replay counters settle at `95.7%` quality and `41%` cost.

## Tone
- Preset: `polished`
- Creative direction: crisp, honest ML engineering launch film — clean dark slate UI, confident numbers, zero SaaS fluff.
- Interpretation: snappy 0.3–0.4s entrances with generous 1.2s+ holds so every metric and chart label is effortlessly readable.

## Format: landscape — 1920x1080 (30fps)
## Duration: 25s

## Visual identity (from the project)
- Background: `#0B0F17` (deep slate) and `#111827` (card surface)
- Accent: `#3B82F6` (router blue), `#F97316` (price/Mixtral orange), `#10B981` (oracle/savings green)
- Text: `#F8FAFC` (primary), `#94A3B8` (muted)
- Display font: `Inter, system-ui, sans-serif`
- Body font: `JetBrains Mono, Consolas, monospace` (for metrics/endpoints)
- Strongest visual element: `dashboard/app.py` 4-metric replay strip + `results/final_curve.png` cost-vs-quality curve.

## Share copy (draft)
Built a trained LLM router (MiniLM + Ridge) on RouterBench: 95.7% of GPT-4 quality at 41% of the cost, routed in 25 ms with a FastAPI + Streamlit replay dashboard.

## Audio direction
- Role: clean rhythmic bed + subtle UI/reveal accents
- Music: `happy-beats-business-moves-vol-1-by-ende-dot-app.mp3` (120.19 BPM)
- Music treatment: start at 0s at 0.22 volume, 0.4s fade-in, fade out over final 1.2s
- Music cue guidance: bundled preset `.agents/skills/brag/assets/music/cues/happy-beats-business-moves-vol-1-by-ende-dot-app.music-cues.md` (120.19 BPM; strong cues at 16.02s, 17.02s, 18.02s; beat grid every ~0.50s from 3.02s).
- Audio-reactive treatment: none (clean, restrained engineering presentation).
- SFX posture: sparse, low-HF-risk (`click_003.ogg`, `impactSoft_medium_001.ogg`, `impactBell_heavy_000.ogg`).
- Audio-coupled moments:
  - Scene 2 button click → `interface/click_003.ogg`
  - Scene 3 KPI cards / curve reveal → `impact/impactSoft_medium_001.ogg`
  - Scene 5 outro title → `impact/impactBell_heavy_000.ogg`
- Restraint rule: no loud/harsh glitches, no waveform bars.

## Storyboard

### Scene 1 — Hook — 3.0s (0.0s–3.0s)
Dark slate canvas. Headline slams in fast and holds: `"Stop paying GPT-4 prices for every prompt."` Sub-badge: `"RouterBench · 5,474 test prompts"`.
Sequential/interaction: none
Audio intent: clean opening pulse
Audio-coupled idea: soft reveal hit on headline settle
Transition mood: clean → Scene 2

### Scene 2 — Live Replay Flow (Dashboard) — 5.5s (3.0s–8.5s)
Recreated `dashboard/app.py` Replay tab: cursor clicks `"Reset counters and replay"`, progress bar fills smoothly, 4 KPI cards appear sequentially: `Sent to GPT-4: 73%`, `Cost vs GPT-4-only: 41%`, `Quality vs GPT-4-only: 95.7%`, `Dollars saved: $1.01 (500q)`. Below, two task rows appear: `hellaswag → 100% GPT-4` and `grade-school-math → 0% GPT-4`.
Sequential/interaction: yes — cursor click + progress fill + 4 KPI cards arriving one by one, then held
Audio intent: crisp UI feedback
Audio-coupled idea: `click_003.ogg` on button click
Transition mood: slide → Scene 3

### Scene 3 — Cost vs Quality Curve — 4.5s (8.5s–13.0s)
Displays the real `results/final_curve.png` chart (framed cleanly on dark card) alongside the headline comparison at `35%` cost: `Ours (Ridge gap/$): 94.3%` vs `Price only: 92.7%` vs `RouteLLM bert: 78.4%`.
Sequential/interaction: yes — 3 comparison pills slide in sequentially and hold
Audio intent: confident proof
Audio-coupled idea: `impactSoft_medium_001.ogg` on curve reveal
Transition mood: clean → Scene 4

### Scene 4 — Speed & Live `/route` Demo — 4.0s (13.0s–17.0s)
Side-by-side latency bars + `/route` terminal card: `"What is 17 * 23?"` → `Mixtral` in `11.0 ms` server-side (`25.4 ms` median on RouterBench prompts vs `177.9 ms` RouteLLM `bert` and `634 ms` Gemini prompt router).
Sequential/interaction: yes — `"What is 17 * 23?"` badge + `25× faster` callout
Audio intent: crisp contrast
Audio-coupled idea: `click_003.ogg` on `/route` response
Transition mood: crossfade → Scene 5

### Scene 5 — Outro — 3.0s (17.0s–20.0s)
Clean centered lockup: `"LLM Router"` + `"95.7% of GPT-4 quality · 41% of the cost · 25.4 ms"` + `"FastAPI + Streamlit · RouterBench"`.
Sequential/interaction: none
Audio intent: resonant finish
Audio-coupled idea: `impactBell_heavy_000.ogg` at 17.02s strong beat, music fades out
Transition mood: fade out

**Music mood for this video:** upbeat
**Audio summary:** Clean 120 BPM upbeat bed with sparse UI clicks and soft impact accents, fading out cleanly under the final lockup.

