"""Small logging helper so every stage logs consistently.

Kaggle shows stdout inline under each cell, so a plain, timestamped stream
handler is the most useful thing here. Import :func:`get_logger` everywhere
rather than calling ``print`` — it keeps stage timing and warnings legible when
the pipeline runs over hundreds of utterances.
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root = logging.getLogger("oneinbox")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the ``oneinbox`` root."""
    _configure_root()
    return logging.getLogger(f"oneinbox.{name}")


@contextmanager
def log_time(logger: logging.Logger, label: str) -> Iterator[None]:
    """Context manager that logs how long a block took.

    Used to make the notebook's per-stage cost visible (ASR vs prosody vs LLM),
    which matters when you're arguing the layer is cheap enough to sit in a
    real-time voice path.
    """
    start = perf_counter()
    logger.info("%s ...", label)
    try:
        yield
    finally:
        logger.info("%s done in %.2fs", label, perf_counter() - start)
