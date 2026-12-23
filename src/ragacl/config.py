from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_DIM = 1024  # совпадает с типом колонки chunks.embedding


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # У каждого процесса свой доступ к БД. API не должен знать чужие строки
    # подключения, поэтому все они необязательны и проверяются при использовании.
    database_url: str | None = None
    ingest_database_url: str | None = None
    migration_database_url: str | None = None

    jwt_secret: SecretStr | None = None

    # "hash" не понимает смысл слов. Он нужен для тестов и запуска без моделей.
    embedding_provider: Literal["openai", "hash"] = "openai"
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_api_key: SecretStr = SecretStr("none")
    embedding_model: str = "bge-m3"

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("none")
    llm_model: str = "qwen3.5:4b"
    # "none" отключает рассуждения перед ответом: здесь они только добавляют время.
    # Пустая строка не отправляет параметр, если сервер моделей его не знает.
    llm_reasoning_effort: str = "none"
    llm_timeout_seconds: float = 180

    search_candidates: int = 40
    rrf_k: int = 10
    lexical_weight: float = 0.3
    # До этого числа доступных фрагментов поиск точный, выше — через HNSW.
    exact_search_limit: int = 5000
    hnsw_ef_search: int = 100
    answer_fragments: int = 6

    # Для клиентов API: страницы для показа (ragacl.demo) и MCP-сервера.
    api_url: str = "http://localhost:8000"
    # От чьего имени работает MCP-сервер.
    ragacl_token: SecretStr | None = None

    def require(self, name: str) -> str:
        value = getattr(self, name)
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if not value:
            raise RuntimeError(f"Не задана переменная окружения {name.upper()}")
        return str(value)
