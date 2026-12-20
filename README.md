# LLM router: GPT-4 or Mixtral, decided in milliseconds

https://github.com/user-attachments/assets/6aefe8d2-7ef1-4bf3-b503-8bf0c90dbf7f

GPT-4 answers better than Mixtral, but on RouterBench it costs roughly 24 times more per question. A router looks at each question and decides which model should answer it. Think of a help desk that sends easy tickets to a junior engineer and hard ones to a senior.

I trained a small router on [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) (`routerbench_0shot.pkl`, 36,497 prompts across 86 tasks) and tested it against several baselines, including RouteLLM. It is served with FastAPI and shown in a Streamlit dashboard that replays test questions.

**Short version:** on 5,474 held-out test prompts, the router keeps **95.7%** of GPT-4's quality at **41%** of GPT-4's cost. Most of that saving comes from one price quirk in the data, though. The router adds a smaller gain on top, and the sections below show where.

**Model pair.** GPT-4 (`gpt-4-1106-preview`) is the strong model and Mixtral-8x7B (`mistralai/mixtral-8x7b-chat` in RouterBench) is the weak one. RouteLLM's pretrained routers were trained for this pair too, though its Mixtral version is `mixtral-8x7b-instruct-v0.1` (same model family). I used RouteLLM's router as it comes, without retraining it. I installed it without the `[serve,eval]` extras because they failed to build on Windows, and I set a dummy `OPENAI_API_KEY` because the library asks for one when it is imported.

## How the router works

- Each prompt becomes a 384-number embedding with `all-MiniLM-L6-v2`. Long prompts are cut from the left so the question at the end is kept (more on this below).
- Two ridge regression models read the embedding. One predicts how much better GPT-4 will score than Mixtral (the *gap*). The other predicts how much more GPT-4 will cost (the *extra cost*).
- The router's score is `gap / extra_cost`. Prompts scoring above a threshold go to GPT-4, and the rest go to Mixtral. I picked the threshold (`38.86`) on the validation set, so that quality reaches 95% of GPT-4-only.
- Train, validation and test sets are split by unique prompt, so the same question never appears in two sets.
- Quality is the RouterBench score (`0` to `1`). Cost is the recorded cost per question in RouterBench, not a real API bill.

## Results

![RouterBench test set cost vs quality curve](results/final_curve.png)

### Quality at the same cost

Quality is shown as a percentage of GPT-4-only quality (`0.7839`), measured on the 5,474 test prompts. Intervals are 95% bootstrap confidence intervals from [results/final_compare.txt](results/final_compare.txt). Point estimates come from [results/final_table.csv](results/final_table.csv).

| Cost (% of GPT-4-only) | Random | RouteLLM `bert` (pretrained) | Price only | Ours: ridge `gap / $` | Ours minus price only |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **35%** | 79.8% | 78.4% | 92.7% `[91.8%, 93.7%]` | **94.3%** `[93.6%, 95.1%]` | **+1.7%** `[+0.8%, +2.4%]` |
| **45%** | 82.9% | 79.4% | **96.4%** `[96.0%, 96.9%]` | 96.3% `[95.8%, 96.8%]` | -0.1% `[-0.4%, +0.1%]` |
| **55%** | 86.0% | 80.3% | 97.0% `[96.6%, 97.4%]` | **97.1%** `[96.6%, 97.5%]` | +0.1% `[-0.2%, +0.5%]` |
| **65%** | 89.1% | 83.4% | **97.7%** `[97.3%, 98.0%]` | **97.7%** `[97.3%, 98.0%]` | +0.0% `[-0.3%, +0.4%]` |

"Price only" ignores the question's difficulty and just sends the cheapest-to-upgrade prompts to GPT-4 first. Ours beats it at 35% cost and ties it at 45% to 65%.

- **Headline result:** with the threshold chosen on validation and applied once to test, the router sends **73%** of questions to GPT-4 and reaches **95.7%** of GPT-4-only quality at **41%** of its cost.
- **A one-line rule does almost as well.** Sending GSM8K to Mixtral and everything else to GPT-4 gives **96.6%** quality at **50%** cost. At that cost the router ties the rule (`+0.1% [-0.2%, +0.3%]`).
- **Oracle for this pair:** a perfect router would reach **105.1%** of GPT-4-only quality (`0.8242`) at **41.8%** of the cost (`$0.001344` vs `$0.003219` per query). It beats GPT-4 alone because Mixtral sometimes answers better.
- **Live replay:** 500 random test questions through the FastAPI service (`random.seed(42)`) gave **71.8%** GPT-4 calls, **96.4%** quality and **40.4%** cost, with **$1.01** saved. These savings use RouterBench's recorded costs, not real API bills.

### Dashboard

![Dashboard replay of 500 random test questions](results/dashboard_replay.png)

This is one random replay of 500 test questions. The numbers move a little each time. The full-test-set figures are the ones above: 73% GPT-4 calls, 41% cost and 95.7% quality.

### Routing speed

The trained-router numbers use left-truncated `all-MiniLM-L6-v2` plus the two ridge models, on 200 random test prompts (`src/bench_latency.py`, idle machine).

| Router | Median | p95 | Compared with ours | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Ours, short prompt (`n=50`) | `7.8 ms` (`+0.4 ms` ridge) | n/a | n/a | `"What is 17 * 23?"` |
| Ours, `/route` API, short prompt (`n=200`) | `11.0 ms` server, `15.1 ms` client | `40.6 ms` server, `46.2 ms` client | n/a | After 20 warm-up calls on `127.0.0.1:8000` |
| Ours, RouterBench prompts (`n=200`) | **`25.4 ms`** | **`40.6 ms`** | `1.0x` | `25.0 ms` embedding + `0.399 ms` for two ridge models. Right truncation: `25.0 ms` median, `43.7 ms` p95 |
| RouteLLM `bert` | `177.9 ms` | `351.8 ms` | `7.0x` slower (`8.7x` at p95) | Local CPU, `score_routellm.py` |
| Gemini prompt router (300 prompts) | `634 ms` | `2,914 ms` | `25.0x` slower (`71.8x` at p95) | API call |
| Gemini cascade judge (300 prompts) | `631 ms` | `2,702 ms` | `24.8x` slower | API call, plus Mixtral's own generation time before any escalation |

The Gemini rows include network time, so they compare an API call with local CPU inference. All rows were measured in separate runs, so treat the ratios as approximate. A `/route` measurement I took earlier under load gave `70.4 ms` (`n=30`), which is why I re-measured on an idle machine.

### Routing accuracy and results by task type

Everything here is at the headline threshold (`results/routing_breakdown.txt`).

Confusion matrices, counting each test question by whether GPT-4 was better and where the router sent it:

**All rows (`n=5,474`)**

| | Sent to GPT-4 | Sent to Mixtral |
| :--- | :---: | :---: |
| **GPT-4 better** | 1,257 | 533 |
| **Mixtral enough** | 2,760 | 924 |

**Without GSM8K (`n=4,421`)**

| | Sent to GPT-4 | Sent to Mixtral |
| :--- | :---: | :---: |
| **GPT-4 better** | 1,257 | 65 |
| **Mixtral enough** | 2,759 | 340 |

Of the 533 GPT-4-better questions sent to Mixtral, 468 are GSM8K. That is deliberate, because GSM8K answers are so expensive.

Plain accuracy is a weak measure for this router. It is **39.8%** (**36.1%** without GSM8K), below the **67.3%** (**70.1%**) you would get by always picking Mixtral. The reason is that "Mixtral enough" includes ties (`61.3%` of all test rows, `65.7%` without GSM8K), and the router cannot tell a tie from a real GPT-4 win, so it sends most ties to GPT-4. Outside GSM8K it catches **95%** of the questions where GPT-4 is better (`1,257` of `1,322`). It also sends **89%** of the questions where Mixtral is at least as good to GPT-4 (`2,759` of `3,099`). Those wasted calls are cheap on average: about `$0.002` per GPT-4 answer outside GSM8K, against `$0.0086` for GSM8K.

| Task group | Questions | Sent to GPT-4 | Quality vs GPT-4-only | Cost vs GPT-4-only | Mixtral-only quality |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **General** | 4,231 | 91% | 99.2% `[98.7%, 99.6%]` | 85% `[83%, 87%]` | 69.2% |
| **Math** | 1,190 | 11% | 81.1% `[79.2%, 83.0%]` | 6% `[5%, 7%]` | 74.4% |
| **Code (`mbpp`)** | 53 | 21% | *too small to conclude* | *too small to conclude* | n/a |

The 95.7% overall quality is an average, and it hides a split. On general questions the router keeps 99.2% of GPT-4's quality. On math, mostly GSM8K, it keeps only 81.1%, because a GPT-4 answer to a GSM8K prompt costs about `$0.0086` and the cost-aware score sends those prompts to Mixtral. If math quality matters for your application, this threshold is not safe. You would need a quality floor per task, which I have not built.

The groups are: `math` (`chinese-remainder-theorem`, `grade-school-math`, `mmlu-college-mathematics`, `mmlu-elementary-mathematics`, `mmlu-high-school-mathematics`, `mtbench-math`), `code` (`mbpp`), and `general` (everything else).

## What the results say

1. **Most of the 41% cost comes from a price quirk in GSM8K, not from learned difficulty.** GSM8K is 19.2% of the test set (`1,053` of `5,474` prompts). Each prompt starts with a long few-shot example, so one GPT-4 answer costs `$0.008634`, about 2.7 times the overall GPT-4 average of `$0.003219`. Keeping GSM8K on Mixtral already gets 96.6% quality at 50% cost. On the full test set, at 45% to 65% cost, the router ties the price-only baseline.

2. **Outside GSM8K, the embeddings help.** With GSM8K removed, ours beats price only at the same cost:

| Cost (% of GPT-4-only) | Ours minus price only |
| :---: | :---: |
| **55%** | **+2.8%** `[+2.0%, +3.8%]` |
| **65%** | **+2.5%** `[+1.7%, +3.3%]` |
| **75%** | **+1.0%** `[+0.4%, +1.7%]` |

Inside Hellaswag (`1,553` test questions), the plain ridge gap router (not gap per dollar) beats random by `+0.0374` quality points `[+0.0235, +0.0520]` at 50% GPT-4 calls. These gains were measured at lower-cost settings than the headline threshold. At the headline threshold, the router sends only 9% of the non-GSM8K questions to Mixtral (`405` of `4,421`), so the saving there comes almost entirely from GSM8K.

3. **RouteLLM's pretrained `bert` does not transfer to this data.** It is `bert_gpt4_augmented`, trained on preference data (Chatbot Arena plus GPT-4-judged battles), not on RouterBench's quality gaps. Its row-level Spearman correlation with the true GPT-4-minus-Mixtral score is `0.002`, close to random. Its task-level correlation is `0.557` across 31 tasks, so the scores point the right way on average, but they say nothing about individual questions. This does not make RouteLLM a bad router. It was trained for a different label.

Dividing `bert`'s score by the predicted extra cost changes the picture. That hybrid reaches 95% of GPT-4-only quality at 37.8% of the cost, against 37.1% for ours (difference `-0.8` points `[-2.7, +1.0]`, a tie). So the cost division, not the classifier, produces most of the saving. Ours still leads by `1.6` quality points at `$0.001` per query `[+1.1, +2.2]`.

4. **LLM-based routing was slower and, for the prompt router, worse.** I tested both on a 300-prompt sample with Gemini.
   - **Prompt router** (Gemini rates "how likely is the small model to get this right" from 0 to 10): ours is ahead by 6.6% to 16.1% at 35% to 65% cost with the LLM call price excluded (7.2% to 16.9% with it included). Every interval excludes 0. Its scores are coarse: 74% of valid ratings are 8, 9 or 10, and 9 of 300 calls failed and were counted as GPT-4. That probably limits it, but I did not test it.
   - **Cascade** (Gemini judges Mixtral's stored answer, and a low rating escalates to GPT-4): statistically tied with ours at 35% to 65% cost (`+4.1% [-2.4%, +12.7%]` at 35%, `-0.4% [-4.5%, +5.9%]` at 45%). The cost is time and money: Mixtral's generation, then a median `631 ms` judge call, plus an extra paid model call on every query.

5. **A bug I found: long prompts were being cut in the wrong place.** `all-MiniLM-L6-v2` reads only the first 256 tokens, and 42.2% of RouterBench prompts are longer. GSM8K prompts begin with the same few-shot block, and the real question sits at the end. With the default right-side cut, all 7,450 GSM8K prompts turned into one identical embedding. Cutting from the left (`tokenizer.truncation_side = "left"`, see [src/embed_tail.py](src/embed_tail.py)) gave 7,450 distinct embeddings. On validation, the router scored the same before and after the fix, so the tie with task-level routing was not caused by the bug. I kept the fixed version because it is the correct input.

## Limitations

- **Test set reuse.** I designed the cost-aware score and the left-truncated embeddings after looking at test results. Model settings and thresholds were chosen on validation, so the bias should be small, but the test set is not fully untouched.
- **Not done.** Live tests on my own 40 to 100 questions (these need paid GPT-4 and Mixtral access), and a retrained RouteLLM router. RouteLLM is only evaluated in its pretrained form.
- **Costs are recorded, not billed.** The `"$1.01 saved"` figure comes from RouterBench's stored per-question costs.
- **RouterBench-style prompts only.** The cost model learned from RouterBench prompts, including the long few-shot GSM8K prefixes. Calling `/route` with a bare question is a demo, because the same question can be priced differently outside RouterBench. The test-set numbers apply to RouterBench-style prompts.
- **Small code sample.** The `code` group (`mbpp`) has 53 test rows, too few to conclude anything.
- **Mixed Gemini sample.** Prompts `0` to `250` were scored by `gemini-3.1-flash-lite` before it hit its 500-requests-per-day free limit, and prompts `251` to `299` by `gemini-3.5-flash-lite`. I applied the paid-tier price (`$0.25` per 1M input tokens, `$1.50` per 1M output tokens, approximate) to both models for the "price included" estimate.

## Project structure

```text
├── dashboard/app.py              # Streamlit replay and live routing page
├── data/                         # Local data, embeddings, router_bundle.joblib (gitignored)
├── results/
│   ├── final_curve.png           # Cost vs quality figure
│   ├── final_table.csv           # Matched-cost table
│   ├── final_compare.txt         # Bootstrap intervals (all rows, without GSM8K, within-task)
│   ├── routing_breakdown.txt     # Confusion matrices and task-group breakdown
│   └── dashboard_replay.png      # Screenshot of a 500-question replay
└── src/
    ├── explore.py                # Download routerbench_0shot.pkl, save as parquet
    ├── inspect_data.py           # Check scores, nulls, costs, tasks, oracle column
    ├── build_dataset.py          # Labels and train/val/test split by prompt
    ├── baselines.py              # Strong-only, weak-only, oracle, random
    ├── embed.py                  # First MiniLM embeddings (right-truncated)
    ├── check_truncation.py       # Diagnose the GSM8K embedding collapse
    ├── embed_tail.py             # Left-truncated embeddings (emb_minilm_tail.npy)
    ├── train_router.py           # First logistic regression router
    ├── train_v2.py               # Ridge, kNN, gradient boosting, task prior
    ├── analyze.py                # Bootstrap intervals, within-task Spearman, groups
    ├── analyze_cost.py           # Cost-aware vs task prior
    ├── score_routellm.py         # Score val/test with RouteLLM bert (.venv-routellm)
    ├── eval_baselines.py         # Ridge vs RouteLLM bert
    ├── check_cost_only.py        # Cost-only baselines, GSM8K ablation
    ├── final_compare.py          # Matched-cost intervals, within-task gains
    ├── final_figure.py           # Writes final_curve.png and final_table.csv
    ├── llm_baselines.py          # Gemini prompt router and judge on 300 prompts
    ├── eval_llm_baselines.py     # Matched-cost comparison on those 300 prompts
    ├── freeze_router.py          # Save ridge models and threshold to a bundle
    ├── bench_latency.py          # Latency: right vs left truncation, short prompts
    ├── routing_breakdown.py      # Confusion matrices, math/code/general table
    └── api.py                    # FastAPI: /route, /replay/{i}, /stats, /reset
```

## Setup and run

The `data/` folder is not in the repository, so run the scripts in this order to rebuild it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the data, build the splits and embeddings, and freeze the router:

```powershell
python src/explore.py
python src/build_dataset.py
python src/embed.py
python src/embed_tail.py
python src/freeze_router.py
```

Start the API and the dashboard in two terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --port 8000
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Rebuild the result files:

```powershell
python src/final_figure.py
python src/final_compare.py
python src/routing_breakdown.py
```

To reproduce the RouteLLM numbers, create a second environment (`python -m venv .venv-routellm`), install `routellm`, `pandas` and `pyarrow` in it, then run `src/score_routellm.py`. For the Gemini baselines, set `GEMINI_API_KEY` and run `src/llm_baselines.py` and `src/eval_llm_baselines.py`.

## References

- **RouterBench:** [arXiv 2403.12031](https://arxiv.org/abs/2403.12031), data at [Hugging Face](https://huggingface.co/datasets/withmartian/routerbench), code at [github.com/withmartian/routerbench](https://github.com/withmartian/routerbench)
- **RouteLLM:** [arXiv 2406.18665](https://arxiv.org/abs/2406.18665), code at [github.com/lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM)
- **LLMRouterBench:** [arXiv 2601.07206](https://arxiv.org/abs/2601.07206). Its finding that many routers do not beat simple baselines is why this project reports price-only, rule-based and oracle comparisons.
