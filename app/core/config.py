# app/core/config.py
"""
إعدادات التطبيق — تُقرأ من ملف .env
استخدام pydantic-settings يضمن التحقق من النوع تلقائياً
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):

    # ── معلومات التطبيق ─────────────────────────────────────
    APP_NAME: str = "AraContract Analyzer"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── Qdrant ───────────────────────────────────────────────
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333

    # ── نماذج الـ AI ─────────────────────────────────────────
    EMBED_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    EMBED_DIM: int = 384
    RERANK_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    LLM_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"

    # ── حدود الملفات ─────────────────────────────────────────
    MAX_FILE_SIZE_MB: int = 20
    ALLOWED_EXTENSIONS: list[str] = ["pdf"]

    # ── RAG ──────────────────────────────────────────────────
    CHUNK_SIZE: int = 300
    CHUNK_OVERLAP: int = 50
    HYBRID_TOP_K: int = 10
    RERANK_TOP_N: int = 3
    DENSE_WEIGHT: float = 0.6
    SPARSE_WEIGHT: float = 0.4

    # ── Session ──────────────────────────────────────────────
    SESSION_TTL_SECONDS: int = 3600    # ساعة واحدة

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """
    lru_cache تضمن إنشاء Settings مرة واحدة فقط طوال عمر التطبيق
    """
    return Settings()
