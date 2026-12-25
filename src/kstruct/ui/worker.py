"""Run long jobs (meshing, solving) off the UI thread."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, Signal, Slot


class Cancelled(Exception):
    """The user cancelled the job (raised at the job's next progress report)."""


class _Relay(QObject):
    """Carries calls from any thread to the UI thread. One for the whole life of the
    program: a QObject per job, connected to closures that hold the window, kept closed
    windows alive (a reference cycle through Qt)."""

    call = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.call.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, fn: Callable[[], None]) -> None:
        fn()


_relay: _Relay | None = None
_threads: list[threading.Thread] = []  # of the jobs still computing, given up or not


def prepare() -> None:
    """Create the relay (on the UI thread, before a thread uses `post`)."""
    global _relay
    if _relay is None:
        _relay = _Relay()


def post(fn: Callable[[], None]) -> None:
    """Have the UI thread call fn() at its next turn; from any thread."""
    _relay.call.emit(fn)


class JobHandle:
    """Lets the UI cancel a running job. Cancelling is cooperative: the job stops at its
    next progress report (or the next poll while meshing), not in the middle of a
    factorization."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._detached = False

    def cancel(self) -> None:
        self._event.set()

    def detach(self) -> None:
        """Cancel, and call none of the callbacks any more (their window is gone)."""
        self._detached = True
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise Cancelled()


def run_job(
    fn: Callable[[Callable[[float, str], None]], object],
    on_done: Callable[[object], None],
    on_failed: Callable[[Exception], None],
    on_progress: Callable[[float, str], None] | None = None,
) -> JobHandle:
    """fn receives a progress callback; callbacks run on the UI thread. The progress
    callback raises Cancelled once the returned handle is cancelled; on_failed then
    receives that Cancelled."""
    prepare()
    handle = JobHandle()
    before = _alive()

    def tell(callback: Callable, *args) -> None:
        def deliver() -> None:
            if not handle._detached:
                callback(*args)

        post(deliver)

    def progress(frac: float, msg: str) -> None:
        handle.check()
        if on_progress is not None:
            tell(on_progress, frac, msg)

    progress.check = handle.check  # for loops that poll without reporting

    def run() -> None:
        log = logging.getLogger("kstruct.worker")
        try:
            # a job given up may still be inside a factorization: two at once would need
            # the memory twice
            for earlier in before:
                while earlier.is_alive():
                    handle.check()
                    earlier.join(0.1)
            result = fn(progress)
            handle.check()  # cancelled during the last stage: drop the result
        except Cancelled as e:
            log.info("background job cancelled")
            tell(on_failed, e)
        except Exception as e:  # report everything to the UI; never die silently
            log.exception("background job failed")
            tell(on_failed, e)
        else:
            tell(on_done, result)

    thread = threading.Thread(target=run, name="kstruct-job")
    _threads[:] = [*before, thread]
    thread.start()
    return handle


def _alive() -> list[threading.Thread]:
    return [t for t in _threads if t.is_alive()]


def running() -> bool:
    """Whether a job is still computing (also one already given up)."""
    return bool(_alive())
