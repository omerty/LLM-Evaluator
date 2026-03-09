import re
from typing import Optional


def score_output(output: Optional[str], reference: Optional[str], prompt: str) -> dict:
    """
    Score a model output across multiple dimensions.
    Returns scores 0.0–1.0 per metric.
    """
    if output is None:
        return {
            "word_overlap": 0.0,
            "length_score": 0.0,
            "instruction_follow": 0.0,
            "json_valid": 0.0,
            "composite": 0.0,
        }

    scores = {}

    # 1. Word overlap with reference (if available)
    if reference:
        ref_words = set(reference.lower().split())
        out_words = set(output.lower().split())
        overlap = len(ref_words & out_words) / max(len(ref_words), 1)
        scores["word_overlap"] = round(min(overlap, 1.0), 3)
    else:
        scores["word_overlap"] = None  # N/A for open-ended

    # 2. Length score — penalize very short or extremely long responses
    word_count = len(output.split())
    if word_count < 5:
        scores["length_score"] = 0.2
    elif word_count < 20:
        scores["length_score"] = 0.6
    elif word_count <= 300:
        scores["length_score"] = 1.0
    else:
        scores["length_score"] = max(0.5, 1.0 - (word_count - 300) / 1000)
    scores["length_score"] = round(scores["length_score"], 3)

    # 3. Instruction following — check for numbered lists, bullet points, JSON, word limits
    instruction_signals = _check_instruction_following(prompt, output)
    scores["instruction_follow"] = instruction_signals

    # 4. JSON validity — for prompts requesting JSON output
    if "json" in prompt.lower():
        scores["json_valid"] = _check_json_validity(output)
    else:
        scores["json_valid"] = None  # N/A

    # 5. Composite score
    numeric_scores = [
        v for v in [
            scores["word_overlap"],
            scores["length_score"],
            scores["instruction_follow"],
            scores["json_valid"],
        ]
        if v is not None
    ]
    scores["composite"] = round(sum(numeric_scores) / len(numeric_scores), 3) if numeric_scores else 0.0

    return scores


def _check_instruction_following(prompt: str, output: str) -> float:
    """Heuristic checks for common instruction patterns."""
    score = 1.0
    prompt_lower = prompt.lower()

    # Check numbered list requested
    if "numbered" in prompt_lower or "number each" in prompt_lower:
        has_numbers = bool(re.search(r"^\d+[\.\)]", output, re.MULTILINE))
        if not has_numbers:
            score -= 0.4

    # Check for exact count instructions (e.g., "list exactly 5")
    count_match = re.search(r"(?:list|give|provide|write)\s+exactly\s+(\d+)", prompt_lower)
    if count_match:
        requested = int(count_match.group(1))
        found = len(re.findall(r"^\d+[\.\)]", output, re.MULTILINE))
        if found != requested:
            score -= 0.3

    # Check word limit instructions per item
    if "under 10 words" in prompt_lower or "less than 10 words" in prompt_lower:
        lines = [l for l in output.split("\n") if l.strip()]
        violations = sum(1 for l in lines if len(l.split()) > 12)
        if violations > 0:
            score -= 0.2

    # Check JSON-only instruction
    if "respond only with" in prompt_lower and "json" in prompt_lower:
        # Should start with { or [
        stripped = output.strip()
        if not (stripped.startswith("{") or stripped.startswith("[")):
            score -= 0.5

    return round(max(0.0, score), 3)


def _check_json_validity(output: str) -> float:
    """Try to parse JSON from model output."""
    import json

    # Try raw output first
    try:
        json.loads(output.strip())
        return 1.0
    except json.JSONDecodeError:
        pass

    # Try extracting JSON block from markdown
    json_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", output, re.DOTALL)
    if json_match:
        try:
            json.loads(json_match.group(1))
            return 0.8  # Valid but wrapped in markdown (not ideal)
        except json.JSONDecodeError:
            pass

    return 0.0


def format_cost(cost_usd: float) -> str:
    """Format cost for display."""
    if cost_usd < 0.001:
        return f"${cost_usd * 1000:.4f}m"
    return f"${cost_usd:.5f}"


def winner_badge(val_a: float, val_b: float, lower_is_better: bool = False) -> tuple:
    """Return (winner_a, winner_b) booleans."""
    if lower_is_better:
        return val_a < val_b, val_b < val_a
    return val_a > val_b, val_b > val_a
