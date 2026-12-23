"""Service.fifo: the engine's single turn, given to the request that has waited longest.

threading.Lock promises no order, and a wait with a timeout starts over at the back.  A queued request interrupts its wait to send a keep-alive or to see
whether its client is still there, so later requests could overtake it again and again.
"""
from __future__ import annotations

import bisect
import itertools
import threading


class TurnLock:
    """threading.Lock's methods, in order of arrival.  ticket() draws a place in the line; acquire(ticket=...) waits at that place, also when it is called again
    after a timeout.  Between two waits the turn passes a ticket by: a client that does not read its keep-alives must not hold up the others."""

    def __init__(self):
        self._mutex, self._held, self._line, self._numbers = threading.Lock(), False, [], itertools.count()

    def ticket(self) -> int:
        return next(self._numbers)

    def acquire(self, blocking: bool = True, timeout: float = -1, ticket: int | None = None) -> bool:
        with self._mutex:
            if not self._held:                  # (nobody waits then: release() hands the turn over)
                self._held = True
                return True
            if not blocking:
                return False
            place = (self.ticket() if ticket is None else ticket, threading.Lock())
            place[1].acquire()
            bisect.insort(self._line, place, key=lambda p: p[0])
        try:
            if place[1].acquire(timeout=timeout):
                return True
        except BaseException:                   # Ctrl+C in the main thread: the turn must not go to a waiter that is gone
            if not self._leave(place):
                self.release()
            raise
        return not self._leave(place)

    def _leave(self, place) -> bool:
        """False: release() gave this place the turn just before the wait ended."""
        with self._mutex:
            if place in self._line:
                self._line.remove(place)
                return True
            return False

    def release(self) -> None:
        with self._mutex:
            if not self._held:
                raise RuntimeError("release unlocked lock")
            if self._line:
                self._line.pop(0)[1].release()
            else:
                self._held = False

    def locked(self) -> bool:
        return self._held

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
