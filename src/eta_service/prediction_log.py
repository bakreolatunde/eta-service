"""Save predictions to SQLite from one background thread, so requests never wait on disk."""

import logging
import queue
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

logger = logging.getLogger(__name__)
_STOP = object()  # tells the writer thread to finish


class PredictionLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                "requested_at TEXT, pickup_datetime TEXT, pickup_zone INTEGER, "
                "dropoff_zone INTEGER, eta_seconds REAL, model_version TEXT)"
            )
        self._path = path
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self._thread.start()

    def add(self, row: tuple) -> None:
        """Queue a row and return immediately."""
        self._queue.put(row)

    def flush(self) -> None:
        """Wait until everything queued so far has been handled."""
        self._queue.join()

    def close(self) -> None:
        self._queue.put(_STOP)
        self._thread.join()

    def _write_loop(self) -> None:
        # One connection for the life of the service, used only by this thread
        with closing(sqlite3.connect(self._path)) as db:
            db.execute("PRAGMA synchronous=NORMAL")
            while True:
                batch = [self._queue.get()]
                while not self._queue.empty():
                    batch.append(self._queue.get())
                rows = [item for item in batch if item is not _STOP]
                try:
                    with db:  # one transaction for the whole batch
                        db.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)", rows)
                except sqlite3.Error:
                    logger.exception("Could not save %d predictions", len(rows))
                finally:
                    for _ in batch:
                        self._queue.task_done()
                if len(rows) < len(batch):  # the stop signal was in this batch
                    return
