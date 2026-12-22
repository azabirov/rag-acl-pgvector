import json

import httpx
import pytest

from ragacl.config import EMBEDDING_DIM
from ragacl.embeddings import EmbeddingError, HashEmbedder, OpenAICompatibleEmbedder
from ragacl.llm import LLMError, OpenAICompatibleLLM


def client(handler: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=handler, base_url="http://models/v1/")


async def test_embedder_batches_and_restores_order() -> None:
    sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        batch = json.loads(request.content)["input"]
        sizes.append(len(batch))
        data = [{"index": i, "embedding": [float(t)] * EMBEDDING_DIM} for i, t in enumerate(batch)]
        return httpx.Response(200, json={"data": data[::-1]})

    async with client(httpx.MockTransport(handler)) as http:
        vectors = await OpenAICompatibleEmbedder(http, "m", batch_size=2).embed(
            ["0", "1", "2", "3", "4"]
        )
    assert sizes == [2, 2, 1]
    assert [v[0] for v in vectors] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(200, text="не json"),
        httpx.Response(200, json={"data": []}),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}),
    ],
)
async def test_embedder_reports_bad_responses(response: httpx.Response) -> None:
    async with client(httpx.MockTransport(lambda _: response)) as http:
        with pytest.raises(EmbeddingError):
            await OpenAICompatibleEmbedder(http, "m").embed(["текст"])


async def test_llm_sends_schema_and_returns_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    async with client(httpx.MockTransport(handler)) as http:
        assert await OpenAICompatibleLLM(http, "m").complete_json("s", "u", {"type": "object"})


@pytest.mark.parametrize(("effort", "sent"), [("none", True), ("", False)])
async def test_reasoning_effort_is_sent_only_when_set(effort: str, sent: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert ("reasoning_effort" in json.loads(request.content)) is sent
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    async with client(httpx.MockTransport(handler)) as http:
        assert await OpenAICompatibleLLM(http, "m", effort).complete_json("s", "u", {})


async def test_llm_reports_failure() -> None:
    async with client(httpx.MockTransport(lambda _: httpx.Response(404))) as http:
        with pytest.raises(LLMError):
            await OpenAICompatibleLLM(http, "m").complete_json("s", "u", {})


async def test_hash_embedder_is_deterministic_and_normalized() -> None:
    first, second, empty = await HashEmbedder().embed(["Отпуск", "отпуск", "???"])
    assert first == second
    assert sum(x * x for x in first) == pytest.approx(1)
    assert sum(x * x for x in empty) == pytest.approx(1)
