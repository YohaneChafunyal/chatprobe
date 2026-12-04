"""Safety net: no single test may run longer than 2 minutes (a hang or a runaway retry loop
fails loudly with a traceback instead of silently burning CI time)."""
import signal

import pytest


@pytest.fixture(autouse=True)
def _per_test_timeout():
    if not hasattr(signal, "SIGALRM"):          # Windows: no alarm available
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError("test exceeded 120 s: probably a hang or a retry loop that keeps sleeping")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(120)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
