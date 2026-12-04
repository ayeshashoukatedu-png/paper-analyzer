import logging
import time
from contextlib import contextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("paper-analyzer")


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    yield
    log.info(f"{label} took {time.perf_counter() - start:.2f}s")


def truncate(text: str, n: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rstrip() + "..."