import asyncio
import json
from typing import Any

from redis.asyncio import Redis

TRACE_STREAM_SUFFIX = "traces"
EVAL_STREAM_SUFFIX = "evals"
DEAD_LETTER_STREAM_SUFFIX = "dead-letter"


def create_redis_client(redis_url: str, *, socket_timeout: float = 2) -> Redis:
    return Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=socket_timeout,
    )


class RedisStreamQueue:
    def __init__(self, redis: Redis, prefix: str = "tomato") -> None:
        self.redis = redis
        self.trace_stream = f"{prefix}:{TRACE_STREAM_SUFFIX}"
        self.eval_stream = f"{prefix}:{EVAL_STREAM_SUFFIX}"
        self.dead_letter_stream = f"{prefix}:{DEAD_LETTER_STREAM_SUFFIX}"

    async def ping(self) -> None:
        await self.redis.ping()

    async def enqueue_trace(self, trace: dict[str, Any]) -> None:
        await self.redis.xadd(
            self.trace_stream,
            {"payload": json.dumps(trace, ensure_ascii=False, separators=(",", ":"))},
        )

    async def enqueue_eval(self, job: dict[str, Any]) -> None:
        await self.redis.xadd(
            self.eval_stream,
            {"payload": json.dumps(job, ensure_ascii=False, separators=(",", ":"))},
        )

    async def close(self) -> None:
        await self.redis.aclose()
