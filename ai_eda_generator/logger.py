"""
utils/logger.py — Thread-safe, real-time logger.
Writes to in-memory list (Streamlit display) and to a UTF-8 .txt file.
Unicode-safe on Windows (no cp1252 crash from emoji).
"""

import logging
import datetime
import os


class EDALogger:
    """Dual-sink logger: in-memory list + UTF-8 file."""

    def __init__(self, log_path: str = "eda_output/EDA_Log.txt"):
        self.log_path = log_path
        self.entries: list[str] = []
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        # Use a plain file handler with explicit utf-8 encoding
        self._logger = logging.getLogger(f"EDA_{id(self)}")
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            self._logger.addHandler(fh)

    def _ts(self) -> str:
        return datetime.datetime.now().strftime("%H:%M:%S")

    def info(self, msg: str):
        entry = f"[{self._ts()}] INFO  {msg}"
        self.entries.append(entry)
        self._logger.info(msg)

    def success(self, msg: str):
        entry = f"[{self._ts()}] OK    {msg}"
        self.entries.append(entry)
        self._logger.info(msg)

    def warning(self, msg: str):
        entry = f"[{self._ts()}] WARN  {msg}"
        self.entries.append(entry)
        self._logger.warning(msg)

    def error(self, msg: str):
        entry = f"[{self._ts()}] ERROR {msg}"
        self.entries.append(entry)
        self._logger.error(msg)

    def section(self, title: str):
        sep = "-" * 55
        entry = f"\n{sep}\n  {title.upper()}\n{sep}"
        self.entries.append(entry)
        self._logger.info(f"--- {title} ---")

    def get_log_text(self) -> str:
        return "\n".join(self.entries)
