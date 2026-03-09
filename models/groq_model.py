import os
import time


class GroqModel:
    """Wrapper for Groq API (OpenAI-compatible SDK)."""

    MODELS = {
        "llama-3.3-70b-versatile": "Llama 3.3 70B",
        "llama-3.1-8b-instant": "Llama 3.1 8B",
        "mixtral-8x7b-32768": "Mixtral 8x7B",
        "gemma2-9b-it": "Gemma 2 9B",
    }

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        try:
            from groq import Groq
            self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        except ImportError:
            raise ImportError("Run: pip install groq")

        self.model = model
        self.name = f"Groq ({self.MODELS.get(model, model)})"

    def run(self, prompt: str, max_tokens: int = 512) -> dict:
        start = time.time()
        try:
            response = self.client.chat.completions.create(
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
