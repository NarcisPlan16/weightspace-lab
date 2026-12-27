"""What the user chooses for the whole application, in a file of the data folder."""
from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .problem import Problem

GB = 1e9


class Settings(BaseModel):
    """`matrices`: where the proposed ones wait until they are saved in a version. Without `limit_gb` they are never deleted alone,
    and neither is the log without `log_limit_gb`."""
    matrices: Literal["disk", "memory"] = "disk"
    limit_gb: float | None = Field(2, ge=0.001, le=100_000, allow_inf_nan=False)

    log_limit_gb: float | None = Field(None, ge=0.001, le=100_000, allow_inf_nan=False)

    @property
    def log_limit(self) -> float | None:
        return None if self.log_limit_gb is None else self.log_limit_gb * GB

    @property
    def limit(self) -> float | None:
        return None if self.limit_gb is None else self.limit_gb * GB


class Store:
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        try:
            self.now = Settings.model_validate_json(path.read_text("utf-8-sig"))
        except (OSError, UnicodeDecodeError, ValidationError):
            self.now = Settings()

    def save(self, new: Settings) -> None:
        tmp = self.path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        with self.lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(new.model_dump_json(indent=2), "utf-8")
                os.replace(tmp, self.path)
            except OSError:
                tmp.unlink(missing_ok=True)
                raise Problem("The settings could not be saved.", "No s'ha pogut desar la configuració.", 507) from None
            self.now = new
