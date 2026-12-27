"""Reusable HTTP client for communicating with a local Ollama server."""

from dataclasses import dataclass
import time
from typing import Any

import httpx

from app.config import settings


class OllamaClientError(Exception):
    """Base exception for Ollama client failures."""


class OllamaConnectionError(OllamaClientError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama request exceeds the configured timeout."""


class OllamaResponseError(OllamaClientError):
    """Raised when Ollama returns an HTTP error or unexpected payload."""


@dataclass(frozen=True)
class OllamaHealthStatus:
    """Health check result for the local Ollama service and required model."""

    reachable: bool
    model_installed: bool
    installed_models: list[str]
    error: str | None = None


@dataclass(frozen=True)
class OllamaGenerateResult:
    """Result from a non-streaming Ollama text generation request."""

    response: str
    model: str
    elapsed_seconds: float


class OllamaClient:
    """Lightweight synchronous client for the local Ollama REST API."""

    def __init__(
        self,
        base_url: str = settings.ollama_base_url,
        default_model: str = settings.ollama_model,
        health_timeout: float = settings.ollama_health_timeout,
        generate_timeout: float = settings.ollama_generate_timeout,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.health_timeout = health_timeout
        self.generate_timeout = generate_timeout

    def _request(
        self,
        method: str,
        path: str,
        timeout: float,
        json_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send an HTTP request to Ollama and return the parsed JSON object."""
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.request(method, url, json=json_payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama request to {url} timed out after {timeout:.1f}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running locally."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip() or exc.response.reason_phrase
            raise OllamaResponseError(
                f"Ollama returned HTTP {exc.response.status_code} for {path}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"HTTP error communicating with Ollama: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                f"Ollama returned invalid JSON from {path}."
            ) from exc

        if not isinstance(data, dict):
            raise OllamaResponseError(
                f"Expected a JSON object from {path}, got {type(data).__name__}."
            )
        return data

    def list_models(self) -> list[str]:
        """Return the names of models currently installed in Ollama."""
        data = self._request("GET", "/api/tags", timeout=self.health_timeout)
        raw_models = data.get("models", [])
        if not isinstance(raw_models, list):
            raise OllamaResponseError("Unexpected 'models' format in Ollama /api/tags.")

        model_names: list[str] = []
        for item in raw_models:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                model_names.append(item["name"])
        return model_names

    @staticmethod
    def is_model_installed(model_name: str, installed_models: list[str]) -> bool:
        """Check whether the requested model name is present in installed models."""
        if model_name in installed_models:
            return True
        if ":" not in model_name and f"{model_name}:latest" in installed_models:
            return True
        return False

    def check_health(self, required_model: str | None = None) -> OllamaHealthStatus:
        """Check if Ollama is reachable and whether the required model is installed."""
        target_model = required_model or self.default_model
        try:
            installed_models = self.list_models()
        except OllamaClientError as exc:
            return OllamaHealthStatus(
                reachable=False,
                model_installed=False,
                installed_models=[],
                error=str(exc),
            )

        model_installed = self.is_model_installed(target_model, installed_models)
        error = None
        if not model_installed:
            error = (
                f"Required model '{target_model}' is not installed in Ollama. "
                f"Run: ollama pull {target_model}"
            )

        return OllamaHealthStatus(
            reachable=True,
            model_installed=model_installed,
            installed_models=installed_models,
            error=error,
        )

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        system: str | None = None,
        timeout: float | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        response_format: str | None = None,
    ) -> OllamaGenerateResult:
        """Send a prompt to Ollama and return the generated text with elapsed time."""
        target_model = model or self.default_model
        request_timeout = timeout if timeout is not None else self.generate_timeout
        options: dict[str, Any] = {
            "temperature": settings.ollama_temperature if temperature is None else temperature,
            "num_predict": settings.ollama_num_predict if num_predict is None else num_predict,
        }
        payload: dict[str, Any] = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if system:
            payload["system"] = system
        if response_format:
            payload["format"] = response_format

        start_time = time.perf_counter()
        data = self._request(
            "POST",
            "/api/generate",
            timeout=request_timeout,
            json_payload=payload,
        )
        elapsed_seconds = time.perf_counter() - start_time

        response_text = data.get("response")
        if not isinstance(response_text, str):
            raise OllamaResponseError(
                "Ollama /api/generate response did not contain a text 'response' field."
            )

        return OllamaGenerateResult(
            response=response_text.strip(),
            model=str(data.get("model", target_model)),
            elapsed_seconds=elapsed_seconds,
        )

    def embed(
        self,
        texts: str | list[str],
        model: str | None = None,
        timeout: float | None = None,
        keep_alive: int | str | None = None,
    ) -> list[list[float]]:
        """Generate embedding vector(s) using local Ollama /api/embed."""
        target_model = model or settings.embedding_model
        request_timeout = timeout if timeout is not None else settings.ollama_embed_timeout
        payload: dict[str, Any] = {
            "model": target_model,
            "input": texts,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive

        data = self._request(
            "POST",
            "/api/embed",
            timeout=request_timeout,
            json_payload=payload,
        )

        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list) or not raw_embeddings:
            raise OllamaResponseError(
                "Ollama /api/embed response did not contain a non-empty 'embeddings' list."
            )

        vectors: list[list[float]] = []
        for idx, vec in enumerate(raw_embeddings):
            if not isinstance(vec, list) or not vec:
                raise OllamaResponseError(
                    f"Ollama /api/embed returned an invalid vector at index {idx}."
                )
            vectors.append([float(v) for v in vec])
        return vectors
