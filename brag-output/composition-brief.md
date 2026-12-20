# Hyperframes Composition Brief: LLM Router

## Objective
Create a short, polished 20-second launch-style brag video for `LLM Router` (`gpt-4-1106-preview` vs `mistralai/mixtral-8x7b-chat`).

## Output
- Composition directory: `brag-output/composition/`
- Rendered video: `brag-output/brag.mp4`
- Format: `landscape` — `1920x1080` at 30fps
- Duration: `25s`

## Source Material
- Project root: `d:\project 2`
- Primary files read: `README.md`, `dashboard/app.py`, `src/api.py`, `results/final_curve.png`, `results/final_table.csv`
- Product name: `LLM Router`
- Tagline / strongest claim: `95.7% of GPT-4 quality at 41% of the cost, decided in 25.4 ms.`
- Key UI or visual moment to recreate: `dashboard/app.py` Replay tab (`Reset counters and replay`, 4 KPI cards, task routing rows) + `results/final_curve.png`
- Copy that must appear verbatim:
  - `95.7%`
  - `41%`
  - `25.4 ms`
  - `gpt-4-1106-preview` / `mistralai/mixtral-8x7b-chat`

## Creative Direction
- Tone preset: `polished`
- Creative direction: crisp, honest ML engineering launch film — clean dark slate UI, confident numbers, zero SaaS fluff.
- Interpretation: snappy 0.3–0.4s entrances with generous holds (1.2s+ settled) so every metric is legible.
- Angle: Prompting an LLM to route takes 634 ms; a frozen MiniLM embedding + two Ridge models decides in 25.4 ms (7.8 ms on short prompts) and keeps 95.7% of GPT-4 quality at 41% cost.
- Hook: `Stop paying GPT-4 prices for every prompt.`
- Outro / punchline: `LLM Router — 95.7% of GPT-4 quality · 41% of the cost · 25.4 ms`
- Avoid: Generic SaaS language, abstract filler visuals, strobing, waveform bars.

## Visual Identity
- Background: `#0B0F17` (canvas), `#111827` (cards), `#1E293B` (borders)
- Text: `#F8FAFC` (primary), `#CBD5E1` (secondary) — high WCAG contrast on `#0B0F17` and `#111827`
- Accent: `#3B82F6` (blue), `#10B981` (green), `#F97316` (orange)
- Display font: `system-ui, -apple-system, Segoe UI, sans-serif`
- Body/mono font: `Consolas, ui-monospace, monospace`
- Visual references from the project: `results/final_curve.png` (copied to `assets/final_curve.png`), `dashboard/app.py` 4-metric strip.

## Storyboard
1. **Hook** — `3.0s` (0–3s) — `Stop paying GPT-4 prices for every prompt.` + `RouterBench · 5,474 test prompts`
2. **Live Replay Flow** — `5.5s` (3–8.5s) — Streamlit replay UI: click button, progress bar, 4 KPIs (`73%`, `41%`, `95.7%`, `$1.01`), task rows (`hellaswag 100% GPT-4`, `grade-school-math 0% GPT-4`)
3. **Cost vs Quality Curve** — `4.5s` (8.5–13s) — `results/final_curve.png` + `35% cost` comparison (`94.3%` Ours vs `92.7%` Price only vs `78.4%` RouteLLM `bert`)
4. **Speed & Live `/route`** — `4.0s` (13–17s) — `"What is 17 * 23?"` → `Mixtral` (`11.0 ms` server) + latency bars (`25.4 ms` Ours vs `177.9 ms` RouteLLM `bert` vs `634 ms` Gemini)
5. **Outro** — `3.0s` (17–20s) — `LLM Router` + `95.7% of GPT-4 quality · 41% of the cost · 25.4 ms`

## Audio
- Audio role: clean rhythmic bed + sparse UI/reveal accents
- Music: `assets/music/happy-beats-business-moves-vol-1-by-ende-dot-app.mp3`
- Music treatment: start at `0s`, volume `0.20`, fade out over final `1.2s`
- SFX:
  - `assets/sfx/interface/click_003.ogg` at `3.4s` and `13.6s`
  - `assets/sfx/impact/impactSoft_medium_001.ogg` at `8.6s`
  - `assets/sfx/impact/impactBell_heavy_000.ogg` at `17.0s`

