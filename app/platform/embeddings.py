import hashlib
import math
import re
from collections import Counter

from app.config import get_settings

_DIMENSIONS = 4096


def _local_embedding(text: str) -> list[float]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    features = list(tokens)
    features.extend(f"{left} {right}" for left, right in zip(tokens, tokens[1:]))
    counts = Counter(features)
    vector = [0.0] * _DIMENSIONS
    for feature, count in counts.items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % _DIMENSIONS
        sign = 1.0 if value & (1 << 63) else -1.0
        vector[index] += sign * (1.0 + math.log(count))
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude:
        vector = [value / magnitude for value in vector]
    return vector


async def embed_text(text: str) -> list[float]:
    settings = get_settings()
    if settings.embedding_provider == "local":
        return _local_embedding(text)
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI embeddings")
        from openai import AsyncOpenAI

        async with AsyncOpenAI(api_key=settings.openai_api_key) as client:
            result = await client.embeddings.create(
                model=settings.embedding_model,
                input=text,
            )
        return result.data[0].embedding
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini embeddings")
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)
        model = (
            settings.embedding_model
            if settings.embedding_model.startswith("gemini-")
            else "gemini-embedding-001"
        )
        try:
            result = await client.aio.models.embed_content(model=model, contents=text)
        finally:
            await client.aio.aclose()
        if not result.embeddings or not result.embeddings[0].values:
            raise RuntimeError("Embedding provider returned an empty vector")
        return [float(value) for value in result.embeddings[0].values]
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)
