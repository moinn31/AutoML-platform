"""Shared, resilient loaders for user-supplied tabular data."""

from __future__ import annotations

import io
import csv

import pandas as pd


CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def read_csv_bytes(content: bytes, **kwargs) -> pd.DataFrame:
    """Read CSV bytes while supporting common Unicode and Windows encodings.

    UTF-8 is preferred. CP1252 covers CSVs exported by older versions of
    Microsoft Excel, and Latin-1 is the final lossless single-byte fallback.
    Parser errors are intentionally not swallowed because they usually mean
    the delimiter or row structure is invalid rather than the encoding.
    """
    last_decode_error: UnicodeDecodeError | None = None

    for encoding in CSV_ENCODINGS:
        try:
            # Decode first so an encoding failure cannot occur midway through
            # pandas parsing, and StringIO gives every attempt a fresh stream.
            text = content.decode(encoding)
        except UnicodeDecodeError as exc:
            last_decode_error = exc
            continue

        try:
            read_kwargs = dict(kwargs)
            if "sep" not in read_kwargs and "delimiter" not in read_kwargs:
                try:
                    dialect = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|")
                    read_kwargs["sep"] = dialect.delimiter
                except csv.Error:
                    # A normal comma-separated file remains the safest default.
                    pass
            return pd.read_csv(io.StringIO(text), **read_kwargs)
        except pd.errors.ParserError as exc:
            raise ValueError(
                "The CSV encoding was recognized, but its rows have an "
                "inconsistent number of fields. Check the delimiter and any "
                "unclosed quoted values."
            ) from exc

    # Latin-1 can decode every byte, so this is defensive only.
    raise ValueError("The CSV file uses an unsupported text encoding.") from last_decode_error
