from threading import Event, RLock
from time import monotonic, perf_counter
from typing import Callable, Optional
from uuid import uuid4


class CancellationToken:
    """Thread-safe cooperative cancellation token with response lifecycle ID."""

    def __init__(self, response_id: Optional[str] = None):
        self.response_id: str = response_id or uuid4().hex[:10]
        self._event = Event()
        self._lock = RLock()
        self._reason: str = ""
        self._requested_at: Optional[float] = None
        self._requested_perf: Optional[float] = None
        self._callbacks: list[Callable[[], None]] = []

    @property
    def event(self) -> Event:
        return self._event

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    @property
    def requested_at(self) -> Optional[float]:
        with self._lock:
            return self._requested_at

    @property
    def requested_perf(self) -> Optional[float]:
        with self._lock:
            return self._requested_perf

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Register an immediate callback invoked when cancelled (or immediately if already cancelled)."""
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._callbacks.append(callback)
        if run_now:
            try:
                callback()
            except Exception:
                pass

    def cancel(self, reason: str = "interrupted") -> bool:
        """Signal cancellation once; returns True if this call triggered cancellation."""
        callbacks: list[Callable[[], None]] = []
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason
            self._requested_at = monotonic()
            self._requested_perf = perf_counter()
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()

        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass
        return True
