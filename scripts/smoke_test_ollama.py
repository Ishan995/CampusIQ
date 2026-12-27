"""Standalone smoke test for the local Ollama client and qwen2.5:1.5b model."""

import argparse
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly via `python scripts\smoke_test_ollama.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.ollama_client import OllamaClient, OllamaClientError

DEFAULT_PROMPT = "In one short sentence, what is the purpose of a university syllabus?"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Send a test question to the local Ollama model and print the response."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Question to send to the local model.",
    )
    args = parser.parse_args()

    client = OllamaClient()
    print(f"Checking Ollama at {client.base_url} for model '{settings.ollama_model}'...")
    health = client.check_health(required_model=settings.ollama_model)

    if not health.reachable:
        print(f"[ERROR] Ollama unavailable: {health.error}")
        return 1

    if not health.model_installed:
        print(f"[ERROR] Model missing: {health.error}")
        print(f"Installed models: {health.installed_models}")
        return 1

    print("Ollama is reachable and the required model is installed.")
    print(f"Prompt: {args.prompt}")

    try:
        result = client.generate(prompt=args.prompt)
    except OllamaClientError as exc:
        print(f"[ERROR] Generation failed: {exc}")
        return 1

    print(f"Model: {result.model}")
    print(f"Elapsed time: {result.elapsed_seconds:.2f}s")
    print(f"Response:\n{result.response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
