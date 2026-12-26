import asyncio
import json
from typing import Any

from app.platform.store import PlatformStore
from app.platform.tracing import RedisStreamQueue
from app.worker import (
    _STREAM_READ_BLOCK_MS,
    _create_worker_redis_client,
    StreamWorker,
)


class MemoryRedis:
    def __init__(self) -> None:
        self.entries: list[tuple[str, dict[str, str]]] = []
        self.acknowledged: list[tuple[str, str, str]] = []

    async def xadd(self, stream: str, fields: dict[str, str]) -> str:
        self.entries.append((stream, fields))
        return str(len(self.entries))

    async def xack(self, stream: str, group: str, message_id: str) -> int:
        self.acknowledged.append((stream, group, message_id))
        return 1


def test_worker_redis_timeout_exceeds_stream_block_duration() -> None:
    redis = _create_worker_redis_client("redis://localhost:6379/0")
    try:
        socket_timeout = redis.connection_pool.connection_kwargs["socket_timeout"]
        assert socket_timeout * 1000 > _STREAM_READ_BLOCK_MS
    finally:
        asyncio.run(redis.aclose())


def test_stream_queue_publishes_json_jobs() -> None:
    redis = MemoryRedis()
    queue = RedisStreamQueue(redis)  # type: ignore[arg-type]

    async def publish() -> None:
        await queue.enqueue_trace({"trace_id": "trace-1"})
        await queue.enqueue_eval({"team_id": "team-1"})

    asyncio.run(publish())

    assert [stream for stream, _ in redis.entries] == [
        "tomato:traces",
        "tomato:evals",
    ]
    assert json.loads(redis.entries[0][1]["payload"]) == {"trace_id": "trace-1"}
    assert json.loads(redis.entries[1][1]["payload"]) == {"team_id": "team-1"}


def test_worker_persists_trace_once_and_dead_letters_invalid_payload(postgres_url) -> None:
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team()
    redis = MemoryRedis()
    queue = RedisStreamQueue(redis)  # type: ignore[arg-type]
    worker = StreamWorker(
        queue,
        store,
        gateway_base_url="http://gateway",
        worker_token="worker-token",
    )
    payload: dict[str, Any] = {
        "trace_id": "trace-1",
        "team_id": team.id,
        "request_id": "request-1",
        "route": "/v1/chat/completions",
        "latency_ms": 12,
        "status_code": 200,
    }
    fields = {"payload": json.dumps(payload)}

    async def process() -> None:
        await worker.process_message(queue.trace_stream, "1-0", fields)
        await worker.process_message(queue.trace_stream, "2-0", fields)
        await worker.process_message(queue.trace_stream, "3-0", {"payload": "invalid"})

    asyncio.run(process())

    assert len(store.list_traces(team_id=team.id)) == 1
    assert len(redis.acknowledged) == 3
    assert len(redis.entries) == 1
    assert redis.entries[0][0] == queue.dead_letter_stream
    assert redis.entries[0][1]["source_id"] == "3-0"
