import asyncio
import json
import logging
import socket
import uuid
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from app.config import get_settings
from app.platform.evals import run_eval
from app.platform.store import PlatformStore
from app.platform.tracing import RedisStreamQueue, create_redis_client

logger = logging.getLogger("ai_gateway.worker")
_CONSUMER_GROUP = "tomato-workers"
_BATCH_SIZE = 10
_RECLAIM_IDLE_MS = 30_000
_STREAM_READ_BLOCK_MS = 5_000
_WORKER_REDIS_SOCKET_TIMEOUT_SECONDS = 10


def _create_worker_redis_client(redis_url: str) -> Redis:
    return create_redis_client(
        redis_url,
        socket_timeout=_WORKER_REDIS_SOCKET_TIMEOUT_SECONDS,
    )


class StreamWorker:
    def __init__(
        self,
        queue: RedisStreamQueue,
        store: PlatformStore,
        *,
        gateway_base_url: str,
        worker_token: str | None,
    ) -> None:
        self.queue = queue
        self.redis: Redis = queue.redis
        self.store = store
        self.gateway_base_url = gateway_base_url
        self.worker_token = worker_token
        self.consumer = f"{socket.gethostname()}-{uuid.uuid4()}"
        self._claim_cursors = {
            queue.trace_stream: "0-0",
            queue.eval_stream: "0-0",
        }

    async def run(self) -> None:
        for stream in self._claim_cursors:
            try:
                await self.redis.xgroup_create(
                    stream, _CONSUMER_GROUP, id="0-0", mkstream=True
                )
            except ResponseError as exc:
                if "BUSYGROUP" not in str(exc):
                    raise

        streams = {
            self.queue.trace_stream: ">",
            self.queue.eval_stream: ">",
        }
        while True:
            for stream in streams:
                await self._reclaim_pending(stream)
            entries = await self.redis.xreadgroup(
                _CONSUMER_GROUP,
                self.consumer,
                streams,
                count=_BATCH_SIZE,
                block=_STREAM_READ_BLOCK_MS,
            )
            for stream, messages in entries:
                for message_id, fields in messages:
                    await self.process_message(stream, message_id, fields)

    async def _reclaim_pending(self, stream: str) -> None:
        result = await self.redis.xautoclaim(
            stream,
            _CONSUMER_GROUP,
            self.consumer,
            min_idle_time=_RECLAIM_IDLE_MS,
            start_id=self._claim_cursors[stream],
            count=_BATCH_SIZE,
        )
        next_id, messages = result[:2]
        self._claim_cursors[stream] = next_id
        for message_id, fields in messages:
            await self.process_message(stream, message_id, fields)

    async def process_message(
        self, stream: str, message_id: str, fields: dict[str, str]
    ) -> None:
        try:
            payload = json.loads(fields["payload"])
            if not isinstance(payload, dict):
                raise ValueError("Job payload must be a JSON object")
            if stream == self.queue.trace_stream:
                await asyncio.to_thread(self.store.save_trace, payload)
            elif stream == self.queue.eval_stream:
                await self._run_eval(payload)
            else:
                raise ValueError("Unknown job stream")
        except (KeyError, TypeError, ValueError) as exc:
            logger.exception(
                "invalid_background_job stream=%s message_id=%s",
                stream,
                message_id,
            )
            await self.redis.xadd(
                self.queue.dead_letter_stream,
                {
                    "source_stream": stream,
                    "source_id": message_id,
                    "payload": fields.get("payload", ""),
                    "error": str(exc),
                },
            )
            await self.redis.xack(stream, _CONSUMER_GROUP, message_id)
            return
        except Exception:
            logger.exception(
                "background_job_failed stream=%s message_id=%s",
                stream,
                message_id,
            )
            return
        await self.redis.xack(stream, _CONSUMER_GROUP, message_id)

    async def _run_eval(self, job: dict[str, Any]) -> None:
        team_id = job["team_id"]
        run_id = job["run_id"]
        run = self.store.get_eval_run(team_id, run_id)
        if run is None:
            raise ValueError("Evaluation run no longer exists")
        if run["status"] in {"completed", "failed"}:
            return
        if not self.worker_token:
            self.store.update_eval_run(
                run_id,
                "failed",
                {"error": "eval_worker_auth_not_configured"},
            )
            logger.error("eval_worker_auth_not_configured run_id=%s", run_id)
            return
        await run_eval(
            store=self.store,
            team_id=team_id,
            run_id=run_id,
            dataset_id=job["dataset_id"],
            prompt_name=job["prompt_name"],
            versions=job["versions"],
            models=job["models"],
            gateway_base_url=self.gateway_base_url,
            worker_token=self.worker_token,
        )


async def run_worker() -> None:
    settings = get_settings()
    store = PlatformStore(settings.database_url)
    queue = RedisStreamQueue(
        _create_worker_redis_client(settings.redis_url),
        settings.job_queue_prefix,
    )
    try:
        await asyncio.to_thread(store.initialize)
        await queue.ping()
        await StreamWorker(
            queue,
            store,
            gateway_base_url=settings.gateway_base_url,
            worker_token=settings.admin_token,
        ).run()
    finally:
        try:
            await queue.close()
        finally:
            await asyncio.to_thread(store.close)


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    asyncio.run(run_worker())
