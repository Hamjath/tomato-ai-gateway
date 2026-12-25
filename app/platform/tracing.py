import asyncio
import logging
from typing import Any

from app.platform.store import PlatformStore

logger = logging.getLogger("ai_gateway.trace_pipeline")


class TracePipeline:
    def __init__(self, store: PlatformStore, maxsize: int) -> None:
        self.store = store
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0
        self._worker: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._worker = asyncio.create_task(self._run())

    def submit(self, trace: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(trace)
        except asyncio.QueueFull:
            self.dropped += 1
            logger.error("trace_queue_full dropped=%s", self.dropped)

    async def close(self) -> None:
        if self._worker is None:
            return
        await self.queue.put(None)
        await self._worker

    async def _run(self) -> None:
        while True:
            trace = await self.queue.get()
            try:
                if trace is None:
                    return
                await asyncio.to_thread(self.store.save_trace, trace)
            except Exception:
                logger.exception("trace_persist_failed")
            finally:
                self.queue.task_done()
