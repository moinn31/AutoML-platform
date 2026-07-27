"""Isolated UTF-8 logging for one EDA run."""

from __future__ import annotations

import datetime
import logging
import os


class EDALogger:
    """Dual-sink logger with no shared root-logger state."""

    def __init__(self, log_path: str = "eda_output/EDA_Log.txt"):
        self.log_path = log_path
        self.entries: list[str] = []
        parent = os.path.dirname(log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self._logger = logging.getLogger(f"EDA_{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        self._logger.addHandler(handler)

    def _ts(self) -> str:
        return datetime.datetime.now().strftime("%H:%M:%S")

    def _write(self, level: int, label: str, message: str) -> None:
        self.entries.append(f"[{self._ts()}] {label:<5} {message}")
        self._logger.log(level, message)

    def info(self, msg: str):
        self._write(logging.INFO, "INFO", msg)

    def success(self, msg: str):
        self._write(logging.INFO, "OK", msg)

    def warning(self, msg: str):
        self._write(logging.WARNING, "WARN", msg)

    def error(self, msg: str):
        self._write(logging.ERROR, "ERROR", msg)

    def section(self, title: str):
        separator = "-" * 60
        self.entries.append(f"\n{separator}\n  {title.upper()}\n{separator}")
        self._logger.info("SECTION: %s", title)

    def get_log_text(self) -> str:
        return "\n".join(self.entries)

    def close(self) -> None:
        """Flush and detach handlers so long-running sessions do not leak them."""
        for handler in list(self._logger.handlers):
            handler.flush()
            handler.close()
            self._logger.removeHandler(handler)
