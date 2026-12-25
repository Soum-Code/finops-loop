"""Offline fixtures. Set FINOPS_TEST_REDIS_URL to run the same tests on a real, disposable Redis."""

import os
import zlib
from collections.abc import AsyncIterator, Callable

import fakeredis
import numpy as np
import pytest
from redis.asyncio import Redis

from finops_loop.detector import Vector
from finops_loop.governor import Governor
from finops_loop.models import Policy


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class WordEmbedder:
    """Bag of words: texts sharing words are similar. Counts how many texts it was given."""

    def __init__(self) -> None:
        self.embedded = 0

    async def embed(self, texts: list[str]) -> list[Vector]:
        self.embedded += len(texts)
        out: list[Vector] = []
        for text in texts:
            vec = np.zeros(512, dtype=np.float32)
            for word in text.lower().split():
                vec[zlib.crc32(word.encode()) % 512] += 1
            out.append(vec / np.linalg.norm(vec))
        return out


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    url = os.environ.get("FINOPS_TEST_REDIS_URL")
    client: Redis = Redis.from_url(url) if url else fakeredis.FakeAsyncRedis()
    await client.flushdb()
    yield client
    await client.aclose()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def embedder() -> WordEmbedder:
    return WordEmbedder()


@pytest.fixture
def make_governor(redis: Redis, clock: Clock, embedder: WordEmbedder) -> Callable[..., Governor]:
    return lambda **policy: Governor(redis, embedder, Policy(**policy), clock)
