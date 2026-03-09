# ⚡ LLM Eval Framework

> Benchmark LLM outputs across **latency**, **quality**, and **cost** — side by side, in minutes, for free.

![Results Dashboard](docs/dashboard.png)

---

## The Problem

Every team building with LLMs hits the same wall:

*"We're using Model A, but should we be using Model B? Is it actually better for our use case, or just more expensive?"*

Most eval tools are either too heavy (LangSmith, Weights & Biases) or too simple (a one-off script that dies in a notebook). **LLM Eval Framework sits in the middle** — lightweight enough to fully understand, powerful enough to drive real model decisions.

---

## Real Results, Straight From the Dashboard

Benchmarked **Groq (Llama 3.3 70B)** vs **Mistral Small** across 10 prompts in 5 categories:

| | Groq (Llama 3.3 70B) | Mistral Small |
|---|---|---|
| **Avg Latency** | 806 ms | 1902 ms |
| **Composite Score** | 0.854 | 0.838 |
| **Instruction Follow** | 1.000 | 0.950 |
| **Total Cost** | $0.00 | $0.00 |
| **Avg Tokens / Response** | 227 | 293 |

**Key finding:** Groq is **2.4× faster** with a marginally higher quality score. Mistral uses 29% more tokens per response and failed a JSON-only instruction by wrapping output in markdown code fences — a real pipeline-breaking difference when your downstream code expects raw JSON.

![Model Comparison & Token Usage](docs/metrics.png)

---

## Features

- **Parallel model execution** — fires all prompts at all models simultaneously using `ThreadPoolExecutor`
- **4-dimensional scoring** — word overlap, instruction following, JSON validity, response length quality
- **Real cost tracking** — per-request USD cost calculated from live API pricing
- **3-tab Streamlit dashboard** — run evals, explore results, inspect individual prompt outputs side-by-side
- **CLI runner** — headless eval for CI pipelines and scripting
- **JSON + CSV export** — every run saved locally, loadable at any time
- **Category filtering** — benchmark reasoning, coding, summarization, and instruction-following independently
- **Plug-in model architecture** — add any new model in ~30 lines

---

## Quick Start

```bash
git clone https://github.com/yourusername/llm-eval-framework
cd llm-eval-framework
pip install -r requirements.txt
cp .env.example .env
```

Add your API keys to `.env` (both are **100% free**):
```
GROQ_API_KEY=...       # console.groq.com — free, instant
MISTRAL_API_KEY=...    # console.mistral.ai — free, instant
```

**Launch the dashboard:**
```bash
streamlit run app.py
```

**Or run headlessly from CLI:**
```bash
python run_eval.py
python run_eval.py --groq llama-3.1-8b-instant --mistral open-mistral-nemo --categories reasoning coding
```

---

## How It Works

```
┌─────────────────────────────────────────────────────┐
│  prompt dataset (.json)                              │
│  10 prompts × 5 categories × reference answers      │
└──────────────────┬──────────────────────────────────┘
                   │
         ┌─────────▼──────────┐
         │   Evaluator Engine  │  ← parallel ThreadPoolExecutor
         │  evaluator.py       │
         └────┬──────────┬─────┘
              │          │
    ┌─────────▼──┐   ┌───▼──────────┐
    │  GroqModel  │   │ MistralModel │   ← swap in any model
    └─────────────┘   └─────────────┘
              │          │
         ┌────▼──────────▼────┐
         │   metrics.py        │  ← scoring pipeline
         │  • word_overlap      │
         │  • length_score      │
         │  • instruction_follow│
         │  • json_valid        │
         │  • composite         │
         └────────┬────────────┘
                  │
     ┌────────────▼──────────────┐
     │  results/eval_YYYYMMDD.json│  ← every run saved
     │  results/eval_YYYYMMDD.csv │
     └────────────┬──────────────┘
                  │
     ┌────────────▼──────────────┐
     │     Streamlit Dashboard    │
     │  Run │ Results │ Inspector │
     └───────────────────────────┘
```

---

## Scoring System

Every response is scored across four dimensions, each returning `0.0–1.0`:

| Metric | What It Measures |
|--------|-----------------|
| `word_overlap` | Token-level overlap with reference answer. Null for open-ended prompts. |
| `length_score` | Penalizes trivially short (<5 words) and excessively verbose (>300 words) responses. |
| `instruction_follow` | Checks numbered lists, exact item counts, word limits, and JSON-only format compliance. |
| `json_valid` | For JSON-requesting prompts: `1.0` = clean JSON, `0.8` = valid but markdown-wrapped, `0.0` = unparseable. |
| `composite` | Mean of all applicable metrics for that prompt type. |

`null` scores mean the metric is not applicable for that prompt — they're excluded from composite averaging.

---

## Project Structure

```
llm-eval-framework/
├── app.py                    # Streamlit dashboard — Run / Results / Inspector tabs
├── evaluator.py              # Core engine — parallel execution, result persistence
├── metrics.py                # Scoring pipeline — 4 metrics + composite
├── run_eval.py               # CLI runner with progress bar
├── models/
│   ├── groq_model.py         # Groq API wrapper (Llama 3.3 70B, Mixtral, Gemma)
│   └── mistral_model.py      # Mistral AI wrapper (Small, Nemo, Codestral)
├── data/
│   └── sample_prompts.json   # 10 prompts, 5 categories, reference answers included
├── docs/
│   ├── dashboard.png         # Results dashboard screenshot
│   └── metrics.png           # Model comparison & token usage screenshot
└── results/                  # Auto-generated per-run JSON + CSV (gitignored)
```

---

## Supported Models

| Provider | Models | Cost |
|----------|--------|------|
| **Groq** | `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `mixtral-8x7b-32768`, `gemma2-9b-it` | Free |
| **Mistral** | `mistral-small-latest`, `open-mistral-nemo`, `mistral-medium-latest`, `open-codestral-mamba` | Free tier |

**Adding a new model** — implement a class with a single `.run(prompt, max_tokens) -> dict` method that returns this schema:

```python
{
    "model": "Display Name",
    "model_id": "model-id-string",
    "output": "response text",
    "input_tokens": 42,
    "output_tokens": 128,
    "total_tokens": 170,
    "latency_ms": 843,
    "cost_usd": 0.0,
    "error": None,
}
```

That's it. Drop the file in `/models`, import it in `app.py` and `run_eval.py`.

---

## Adding Your Own Prompts

```json
[
  {
    "id": "my_prompt_001",
    "category": "my_category",
    "prompt": "Your prompt here",
    "reference": "Expected answer — leave null for open-ended prompts"
  }
]
```

Upload via the dashboard or pass `--prompts path/to/file.json` to the CLI.

---

## Example CLI Output

```
Running eval: 10 prompts × 2 models = 20 API calls
  Groq   : llama-3.3-70b-versatile
  Mistral: mistral-small-latest

  [████████████████████████████████████████] 20/20

── Results ──────────────────────────────────────────────────────────

Groq (Llama 3.3 70B)
  Avg latency   : 806 ms
  Avg composite : 0.854
  Total cost    : $0.00000

Mistral (Mistral Small)
  Avg latency   : 1902 ms
  Avg composite : 0.838
  Total cost    : $0.00000

── Saved ────────────────────────────────────────────────────────────
  JSON : results/eval_20260309_194436.json
  CSV  : results/eval_20260309_194436.csv
```

---

## Roadmap

- [ ] LLM-as-judge scoring — use a model to rate outputs semantically, not just heuristically
- [ ] OpenRouter support — benchmark 10+ models through a single API key
- [ ] Prompt versioning — track quality score changes across prompt iterations
- [ ] Regression alerts — flag when composite score drops across consecutive runs
- [ ] GitHub Actions integration — run eval suite automatically on prompt changes in CI

---

## Contributing

PRs welcome. If you add a model wrapper, make sure it returns the standard result schema above and add it to the supported models table.

---

## License

MIT
