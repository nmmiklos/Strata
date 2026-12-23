"""The engine's single turn goes to the request that has waited longest (serve/turn_lock.py)."""
import random
import threading
import time
import unittest
from unittest import mock

from serve.turn_lock import TurnLock, _Place


class Order(unittest.TestCase):
    def setUp(self):
        self.lock, self.served = TurnLock(), []
        self.lock.acquire()

    def waiter(self, name, **how):
        n = len(self.lock._line)

        def wait():
            if self.lock.acquire(**how):
                self.served.append(name)
                self.lock.release()
        t = threading.Thread(target=wait, daemon=True)
        t.start()
        end = time.monotonic() + 5
        while len(self.lock._line) == n and time.monotonic() < end:
            time.sleep(0.001)
        return t

    def finish(self, *threads):
        self.lock.release()
        for t in threads:
            t.join(5)
            self.assertFalse(t.is_alive(), "a waiter never got the turn")
        self.assertFalse(self.lock.locked())

    def test_the_longest_wait_is_served_first(self):
        self.finish(*[self.waiter(i) for i in range(20)])
        self.assertEqual(self.served, list(range(20)))

    def test_a_timeout_does_not_lose_the_place(self):
        first = self.lock.ticket()
        self.assertFalse(self.lock.acquire(timeout=0.01, ticket=first))         # (a keep-alive is sent here)
        later = [self.waiter(i) for i in (2, 3)]
        self.finish(self.waiter(1, ticket=first), *later)
        self.assertEqual(self.served, [1, 2, 3])

    def test_a_place_nobody_waits_at_does_not_hold_up_the_others(self):
        self.lock.ticket()
        self.finish(self.waiter("later"))
        self.assertEqual(self.served, ["later"])
        self.assertTrue(self.lock.acquire(blocking=False))

    def test_like_a_plain_lock(self):
        self.assertTrue(self.lock.locked())
        self.assertFalse(self.lock.acquire(blocking=False))
        self.assertFalse(self.lock.acquire(timeout=0))
        self.assertFalse(self.lock.acquire(timeout=0.01))
        self.assertEqual(self.lock._line, [])
        self.lock.release()
        with self.lock:
            self.assertTrue(self.lock.locked())
        self.assertRaises(RuntimeError, self.lock.release)

    def test_an_interrupted_wait_gives_the_turn_back(self):
        """Ctrl+C while the main thread waits, before and after the turn was handed to it."""
        lock = self.lock

        class Interrupted:
            handed = False

            def acquire(self, timeout=None):
                if timeout is not None:
                    if self.handed:
                        lock.release()
                    raise KeyboardInterrupt

            def release(self):
                pass
        for Interrupted.handed in (False, True):
            with self.subTest(handed=Interrupted.handed), mock.patch("serve.turn_lock.threading.Lock", Interrupted):
                self.assertRaises(KeyboardInterrupt, lock.acquire)
            self.assertEqual((lock._line, lock.locked()), ([], not Interrupted.handed))

    def test_interrupt_after_the_first_call_in_handoff(self):
        """A pending signal can run as soon as pop() or gate.release() returns."""
        import sys

        lock = self.lock
        first, second = _Place(lock.ticket()), _Place(lock.ticket())
        lock._line.extend((first, second))

        def interrupt(frame, event, func):
            if frame.f_code is TurnLock.release.__code__ and event == "c_return":
                raise KeyboardInterrupt

        saved = sys.getprofile()
        try:
            sys.setprofile(interrupt)
            self.assertRaises(KeyboardInterrupt, lock.release)
        finally:
            sys.setprofile(saved)
        self.assertTrue(first.mine)
        self.assertTrue(first.gate.acquire(blocking=False))
        self.assertEqual(lock._line, [second])
        self.assertFalse(second.mine)
        lock.release()
        self.assertTrue(second.gate.acquire(blocking=False))
        lock.release()
        self.assertFalse(lock.locked())

    def test_a_turn_given_back_by_an_interrupted_waiter_goes_to_the_next_one_once(self):
        """Ctrl+C just after the turn was handed over, with one more waiter behind: that waiter gets the turn and keeps it."""
        lock, behind = self.lock, []

        class Interrupted:
            def acquire(self, timeout=None):
                if timeout is not None:
                    behind.append(_Place(lock.ticket()))
                    lock._line.append(behind[0])
                    lock.release()                      # the holder is done: the turn is ours
                    raise KeyboardInterrupt

            def release(self):
                pass
        with mock.patch("serve.turn_lock.threading.Lock", Interrupted):
            self.assertRaises(KeyboardInterrupt, lock.acquire)
        self.assertEqual((lock._line, lock.locked(), behind[0].mine), ([], True, True))
        lock.release()                                  # the waiter behind is done
        self.assertFalse(lock.locked())

    def test_a_turn_given_while_an_interrupted_waiter_leaves_the_line(self):
        """Ctrl+C in the wait, and release() hands the turn over just before the clean-up takes the waiter out of the line."""
        lock, mutex = self.lock, self.lock._mutex

        class Handing:
            taken = 0

            def __enter__(self):
                self.taken += 1
                if self.taken == 2:                     # first to stand in the line, then to leave it
                    lock._mutex = mutex
                    lock.release()
                return mutex.__enter__()

            def __exit__(self, *exc):
                return mutex.__exit__(*exc)

        class Interrupted:
            def acquire(self, timeout=None):
                if timeout is not None:
                    raise KeyboardInterrupt

            def release(self):
                pass
        lock._mutex = Handing()
        with mock.patch("serve.turn_lock.threading.Lock", Interrupted):
            self.assertRaises(KeyboardInterrupt, lock.acquire)
        self.assertEqual((lock._line, lock.locked()), ([], False))
        self.assertTrue(lock.acquire(blocking=False))

    def test_a_turn_given_just_after_a_timeout_is_kept(self):
        """release() hands the turn over between the end of the wait and the moment the waiter leaves the line."""
        lock = self.lock

        class Late:
            def acquire(self, timeout=None):
                if timeout is not None:
                    lock.release()
                return False                            # the wait itself ended without the turn

            def release(self):
                pass
        with mock.patch("serve.turn_lock.threading.Lock", Late):
            self.assertTrue(lock.acquire(timeout=0.01))
        self.assertEqual((lock._line, lock.locked()), ([], True))
        lock.release()
        self.assertFalse(lock.locked())

    def test_an_interrupt_after_a_timeout_gives_the_turn_back(self):
        """Ctrl+C while the thread takes itself out of the line, just after the turn was handed to it."""
        lock, mutex = self.lock, self.lock._mutex

        class Interrupted:
            taken = 0

            def __enter__(self):
                self.taken += 1
                if self.taken == 2:                     # first to stand in the line, then to leave it
                    lock._mutex = mutex
                    lock.release()
                    raise KeyboardInterrupt
                return mutex.__enter__()

            def __exit__(self, *exc):
                return mutex.__exit__(*exc)
        lock._mutex = Interrupted()
        self.assertRaises(KeyboardInterrupt, lock.acquire, timeout=0)
        self.assertEqual((lock._line, lock.locked()), ([], False))
        self.assertTrue(lock.acquire(blocking=False))

    def test_an_interrupt_right_after_standing_in_line(self):
        """Ctrl+C at the first place where Python looks for signals after the place was put into the line (the end of `with self._mutex`)."""
        lock, mutex = self.lock, self.lock._mutex

        class Interrupted:
            def __enter__(self):
                return mutex.__enter__()

            def __exit__(self, *exc):
                mutex.__exit__(*exc)
                lock._mutex = mutex
                raise KeyboardInterrupt
        lock._mutex = Interrupted()
        self.assertRaises(KeyboardInterrupt, lock.acquire, timeout=5)
        self.assertEqual(lock._line, [])
        lock.release()                                  # the holder is done: nobody waits, so the turn is free
        self.assertTrue(lock.acquire(blocking=False))

    def test_an_interrupt_right_after_taking_the_free_turn(self):
        lock, mutex = TurnLock(), None
        mutex = lock._mutex

        class Interrupted:
            def __enter__(self):
                return mutex.__enter__()

            def __exit__(self, *exc):
                mutex.__exit__(*exc)
                lock._mutex = mutex
                raise KeyboardInterrupt
        lock._mutex = Interrupted()
        self.assertRaises(KeyboardInterrupt, lock.acquire)
        self.assertTrue(lock.acquire(blocking=False))   # the caller never got the turn, so it is free

    def test_many_threads_with_timeouts(self):
        """One holder at a time, and no turn is lost when it is handed over just as a wait ends."""
        self.lock.release()
        inside, wrong, done = [], [], []

        def work(seed):
            rnd = random.Random(seed)
            for _ in range(150):
                place = self.lock.ticket()
                while not self.lock.acquire(timeout=rnd.choice((0, 0.00002, 0.0001, 0.001)), ticket=place):
                    pass
                inside.append(seed)
                if len(inside) != 1:
                    wrong.append(list(inside))
                inside.pop()
                self.lock.release()
            done.append(seed)
        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual((sorted(done), wrong, self.lock.locked(), self.lock._line), (list(range(12)), [], False, []))


if __name__ == "__main__":
    unittest.main()
