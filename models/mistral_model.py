import os
import time


class MistralModel:
    """Wrapper for Mistral AI API."""

    MODELS = {
        "mistral-small-latest": "Mistral Small",
        "mistral-medium-latest": "Mistral Medium",
        "open-mistral-nemo": "Mistral Nemo (free)",
        "open-codestral-mamba": "Codestral Mamba (free)",
    }

    def __init__(self, model: str = "mistral-small-latest"):
        try:
            from mistralai import Mistral
            self.client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))
        except ImportError:
            raise ImportError("Run: pip install mistralai")

        self.model = model
        self.name = f"Mistral ({self.MODELS.get(model, model)})"

    def run(self, prompt: str, max_tokens: int = 512) -> dict:
        start = time.time()
        try:
            response = self.client.chat.complete(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            latency = round((time.time() - start) * 1000)

            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens

            return {
                "model": self.name,
                "model_id": self.model,
                "output": response.choices[0].message.content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "latency_ms": latency,
                "cost_usd": 0.0,  # Free tier
                "error": None,
            }

        except Exception as e:
            return {
                "model": self.name,
                "model_id": self.model,
                "output": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_ms": round((time.time() - start) * 1000),
                "cost_usd": 0.0,
                "error": str(e),
            }
