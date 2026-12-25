"""Feines llargues amb progrés i cancel·lació."""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .store import Problem


class Cancelled(Exception):
    pass


class Job:
    def __init__(self):
        self.id = uuid.uuid4().hex
        self.status, self.progress = "running", 0.0
        self.result: Any = None
        self.error: str | None = None
        self._stop = threading.Event()

    def tick(self, progress: float) -> None:
        if self._stop.is_set():
            raise Cancelled
        self.progress = progress

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "progress": round(self.progress, 3),
                "result": self.result, "error": self.error}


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
                job.error, job.status = f"Error inesperat: {type(e).__name__}.", "failed"

        threading.Thread(target=run, name=f"feina-{job.id}", daemon=True).start()
        return job

    def get(self, jid: str) -> Job:
        if jid not in self.items:
            raise Problem("Aquesta feina ja no existeix.", 404)
        return self.items[jid]

    def cancel(self, jid: str) -> Job:
        job = self.get(jid)
        job._stop.set()
        if job.status == "running":
            job.status = "cancelled"
        return job
