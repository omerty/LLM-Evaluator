#!/usr/bin/env python3
"""
CLI runner — evaluate models without the Streamlit dashboard.

Usage:
    python run_eval.py
    python run_eval.py --prompts data/sample_prompts.json --output results/
    python run_eval.py --claude claude-3-haiku-20240307 --openai gpt-4o-mini
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="LLM Eval Framework CLI")
    parser.add_argument("--prompts", default="data/sample_prompts.json", help="Path to prompt JSON file")
    parser.add_argument("--output", default="results/", help="Output directory")
    parser.add_argument("--groq", default="llama-3.3-70b-versatile", help="Groq model ID")
    parser.add_argument("--mistral", default="mistral-small-latest", help="Mistral model ID")
    parser.add_argument("--no-parallel", action="store_true", help="Run sequentially")
    parser.add_argument("--categories", nargs="+", help="Filter by categories")
    args = parser.parse_args()

    # Check keys
    missing = []
    if not os.getenv("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    if not os.getenv("MISTRAL_API_KEY"):
        missing.append("MISTRAL_API_KEY")
    if missing:
        print(f"[error] Missing env vars: {', '.join(missing)}")
        print("Set them in .env or export them before running.")
        sys.exit(1)

    # Load prompts
    with open(args.prompts) as f:
        prompts = json.load(f)

    if args.categories:
        prompts = [p for p in prompts if p.get("category") in args.categories]
        print(f"Filtered to {len(prompts)} prompts in categories: {args.categories}")

    print(f"\nRunning eval: {len(prompts)} prompts × 2 models = {len(prompts) * 2} API calls")
    print(f"  Groq   : {args.groq}")
    print(f"  Mistral: {args.mistral}\n")

    from models.groq_model import GroqModel
    from models.mistral_model import MistralModel
    models = [GroqModel(args.groq), MistralModel(args.mistral)]
    evaluator = Evaluator(models, results_dir=args.output)

    def progress(done, total):
        pct = int(done / total * 40)
        bar = "█" * pct + "░" * (40 - pct)
        print(f"\r  [{bar}] {done}/{total}", end="", flush=True)

    results = evaluator.run_eval(prompts, parallel=not args.no_parallel, progress_callback=progress)
    print()

    json_path, csv_path = evaluator.save_results(results)

    # Summary
    from collections import defaultdict
    model_stats = defaultdict(lambda: {"latency": [], "cost": [], "composite": [], "errors": 0})

    for r in results:
        m = r.get("model", "unknown")
        if r.get("error"):
            model_stats[m]["errors"] += 1
        else:
            model_stats[m]["latency"].append(r.get("latency_ms", 0))
            model_stats[m]["cost"].append(r.get("cost_usd", 0))
            model_stats[m]["composite"].append(r.get("score_composite", 0))

    print("\n── Results ──────────────────────────────────────────────────────────")
    for model_name, stats in model_stats.items():
        n = len(stats["latency"])
        if n == 0:
            print(f"\n{model_name}: all {stats['errors']} requests failed")
            continue
        avg_lat = sum(stats["latency"]) / n
        avg_score = sum(stats["composite"]) / n
        total_cost = sum(stats["cost"])
        print(f"\n{model_name}")
        print(f"  Avg latency   : {avg_lat:.0f} ms")
        print(f"  Avg composite : {avg_score:.3f}")
        print(f"  Total cost    : ${total_cost:.5f}")
        if stats["errors"]:
            print(f"  Errors        : {stats['errors']}")

    print(f"\n── Saved ────────────────────────────────────────────────────────────")
    print(f"  JSON : {json_path}")
    print(f"  CSV  : {csv_path}")
    print()


if __name__ == "__main__":
    main()
