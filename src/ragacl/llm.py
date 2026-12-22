from typing import Any, Protocol

import httpx

from ragacl.config import Settings


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    async def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str: ...


class OpenAICompatibleLLM:
    def __init__(self, client: httpx.AsyncClient, model: str, reasoning_effort: str = "") -> None:
        self._client = client
        self._model = model
        self._extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}

    async def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        try:
            response = await self._client.post(
                "chat/completions",
                json={
                    "model": self._model,
                    "temperature": 0,
                    **self._extra,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "answer", "strict": True, "schema": schema},
                    },
                },
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMError(f"Языковая модель недоступна: {error!r}") from error
        if not isinstance(content, str):
            raise LLMError("Языковая модель вернула пустой ответ")
        return content


def llm_client(settings: Settings) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=settings.llm_base_url.rstrip("/") + "/",
        headers={"Authorization": f"Bearer {settings.llm_api_key.get_secret_value()}"},
        timeout=settings.llm_timeout_seconds,
    )
