"""Service.fifo: the engine's single turn, given to the request that has waited longest.

threading.Lock promises no order, and a wait with a timeout starts over at the back.  A queued request interrupts its wait to send a keep-alive or to see
whether its client is still there, so later requests could overtake it again and again.
"""
from __future__ import annotations

import bisect
import itertools
import threading


class _Place:
    """One waiter in the line.  `mine`: release() gave it the turn."""
    __slots__ = ("number", "gate", "mine")

    def __init__(self, number: int):
        self.number, self.gate, self.mine = number, threading.Lock(), False
        self.gate.acquire()


class TurnLock:
    """threading.Lock's methods, in order of arrival.  ticket() draws a place in the line; acquire(ticket=...) waits at that place, also when it is called again
    after a timeout.  Between two waits the turn passes a ticket by: a client that does not read its keep-alives must not hold up the others.
    Ctrl+C in acquire() loses no turn.  A second one within microseconds, in the clean-up after the first, still can."""

    def __init__(self):
        self._mutex, self._held, self._line, self._numbers = threading.Lock(), False, [], itertools.count()

    def ticket(self) -> int:
        return next(self._numbers)

    def acquire(self, blocking: bool = True, timeout: float = -1, ticket: int | None = None) -> bool:
        place = took = None
        try:
            with self._mutex:
                if not self._held:              # (nobody waits then: release() hands the turn over)
                    self._held = took = True
                    return True
                if not blocking:
                    return False
                place = _Place(self.ticket() if ticket is None else ticket)
                bisect.insort(self._line, place, key=lambda p: p.number)
            if not place.gate.acquire(timeout=timeout):
                self._leave(place)
            return place.mine                   # also when release() gave it the turn just after the wait had ended
        except BaseException:                   # Ctrl+C in the main thread: the turn must not stay with a caller or go to a waiter that is gone
            if place is not None:
                self._leave(place)
            if took or (place is not None and place.mine):
                self.release()
            raise

    def _leave(self, place: _Place) -> None:
        with self._mutex:
            if place in self._line:
                self._line.remove(place)

    def release(self) -> None:
        with self._mutex:
            if not self._held:
                raise RuntimeError("release unlocked lock")
            if self._line:
                place = self._line[0]           # Python looks for signals after calls: none between taking the waiter out and waking it
                place.mine = True
                del self._line[0]
                place.gate.release()
            else:
                self._held = False

    def locked(self) -> bool:
        return self._held

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
