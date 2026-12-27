"""Application configuration for CampusIQ."""

from dataclasses import dataclass
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Central configuration loaded from environment variables with local defaults."""

    app_name: str = os.getenv("CAMPUSIQ_APP_NAME", "CampusIQ")
    app_version: str = os.getenv("CAMPUSIQ_APP_VERSION", "0.1.0")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    ollama_health_timeout: float = float(os.getenv("OLLAMA_HEALTH_TIMEOUT", "5.0"))
    ollama_generate_timeout: float = float(os.getenv("OLLAMA_GENERATE_TIMEOUT", "90.0"))
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.0"))
    ollama_num_predict: int = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))

    embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
    ollama_embed_timeout: float = float(os.getenv("OLLAMA_EMBED_TIMEOUT", "30.0"))
    embed_batch_size: int = int(os.getenv("CAMPUSIQ_EMBED_BATCH_SIZE", "32"))
    embed_keep_alive: int = int(os.getenv("CAMPUSIQ_EMBED_KEEP_ALIVE", "0"))

    pdf_path: Path = Path(os.getenv("CAMPUSIQ_PDF_PATH", str(BASE_DIR / "data" / "curriculum.pdf")))
    chunks_path: Path = Path(
        os.getenv("CAMPUSIQ_CHUNKS_PATH", str(BASE_DIR / "data" / "chunks.json"))
    )
    embeddings_path: Path = Path(
        os.getenv("CAMPUSIQ_EMBEDDINGS_PATH", str(BASE_DIR / "data" / "embeddings.npz"))
    )
    min_pdf_pages: int = int(os.getenv("CAMPUSIQ_MIN_PDF_PAGES", "40"))
    chunk_size_words: int = int(os.getenv("CAMPUSIQ_CHUNK_SIZE_WORDS", "180"))
    chunk_overlap_words: int = int(os.getenv("CAMPUSIQ_CHUNK_OVERLAP_WORDS", "30"))
    default_top_k: int = int(os.getenv("CAMPUSIQ_DEFAULT_TOP_K", "5"))
    max_top_k: int = int(os.getenv("CAMPUSIQ_MAX_TOP_K", "20"))
    hybrid_candidate_k: int = int(os.getenv("CAMPUSIQ_HYBRID_CANDIDATE_K", "10"))
    rrf_k: int = int(os.getenv("CAMPUSIQ_RRF_K", "60"))


settings = Settings()
