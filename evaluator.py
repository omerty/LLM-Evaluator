import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

from metrics import score_output


class Evaluator:
    """
    Runs a prompt dataset against multiple LLM models and scores outputs.
    Results are saved to /results as JSON and CSV.
    """

    def __init__(self, models: list, results_dir: str = "results"):
        self.models = models
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)

    def load_prompts(self, path: str) -> list:
        with open(path, "r") as f:
            return json.load(f)

    def run_single(self, model, prompt_obj: dict) -> dict:
        """Run one prompt on one model and return a result row."""
        result = model.run(prompt_obj["prompt"])
        scores = score_output(
            output=result["output"],
            reference=prompt_obj.get("reference"),
            prompt=prompt_obj["prompt"],
        )
        return {
            "run_id": f"{prompt_obj['id']}::{result['model_id']}",
            "prompt_id": prompt_obj["id"],
            "category": prompt_obj.get("category", "general"),
            "prompt": prompt_obj["prompt"],
            "reference": prompt_obj.get("reference"),
            **result,
            **{f"score_{k}": v for k, v in scores.items()},
            "timestamp": datetime.utcnow().isoformat(),
        }

    def run_eval(
        self,
        prompts: list,
        parallel: bool = True,
        progress_callback=None,
    ) -> list:
        """
        Run all prompts across all models.
        Returns list of result dicts.
        """
        tasks = [(model, p) for p in prompts for model in self.models]
        results = []
        total = len(tasks)

        if parallel:
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {
                    executor.submit(self.run_single, model, p): (model, p)
                    for model, p in tasks
                }
                for i, future in enumerate(as_completed(futures)):
                    try:
                        results.append(future.result())
                    except Exception as e:
                        model, p = futures[future]
                        results.append({
                            "run_id": f"{p['id']}::{model.model}",
                            "prompt_id": p["id"],
                            "error": str(e),
                        })
                    if progress_callback:
                        progress_callback(i + 1, total)
        else:
            for i, (model, p) in enumerate(tasks):
                results.append(self.run_single(model, p))
                if progress_callback:
                    progress_callback(i + 1, total)

        return results

    def save_results(self, results: list, label: str = "") -> tuple[str, str]:
        """Save results as JSON and CSV. Returns (json_path, csv_path)."""
        import csv

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{label}" if label else ""
        base = self.results_dir / f"eval{suffix}_{ts}"

        # JSON
        json_path = f"{base}.json"
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

        # CSV
        csv_path = f"{base}.csv"
        if results:
            keys = list(results[0].keys())
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(results)

        return json_path, csv_path

    def load_results(self, path: str) -> list:
        with open(path, "r") as f:
            return json.load(f)

    def get_saved_runs(self) -> list:
        """Return sorted list of saved JSON result files."""
        return sorted(self.results_dir.glob("eval*.json"), reverse=True)
