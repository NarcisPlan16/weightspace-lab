"""Long jobs with progress and cancellation."""
from __future__ import annotations

import threading
import uuid
from contextvars import copy_context
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .i18n import tr
from .store import Problem


class Cancelled(Exception):
    pass


class Job:
    def __init__(self):
        self.id = uuid.uuid4().hex
        self.status, self.progress = "running", 0.0
        self.result: Any = None
        self.data: Any = None  # What a job in progress wants to show.
        self.error: str | None = None
        self._stop = threading.Event()

    def tick(self, progress: float) -> None:
        if self._stop.is_set():
            raise Cancelled
        self.progress = progress

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "progress": round(self.progress, 3),
                "result": self.result, "data": self.data, "error": self.error}


class Jobs:
    def __init__(self, keep: int = 50):
        self.items: OrderedDict[str, Job] = OrderedDict()
        self.keep = keep

    def start(self, work: Callable[[Job], Any]) -> Job:
        job = Job()
        self.items[job.id] = job
        while len(self.items) > self.keep:
            self.items.popitem(last=False)

        def run() -> None:
            try:
                result = work(job)
                job.tick(1.0)
                job.result, job.status = result, "done"
            except Cancelled:
                job.status = "cancelled"
            except Problem as e:
                job.error, job.status = e.message, "failed"
            except Exception as e:
                job.error = tr(f"Unexpected error: {type(e).__name__}.", f"Error inesperat: {type(e).__name__}.")
                job.status = "failed"

        # The copied context gives the job the language of the request that started it.
        threading.Thread(target=copy_context().run, args=(run,), name=f"job-{job.id}", daemon=True).start()
        return job

    def get(self, jid: str) -> Job:
        if jid not in self.items:
            raise Problem("This job no longer exists.", "Aquesta feina ja no existeix.", 404)
        return self.items[jid]

    def cancel(self, jid: str) -> Job:
        job = self.get(jid)
        job._stop.set()
        if job.status == "running":
            job.status = "cancelled"
        return job
