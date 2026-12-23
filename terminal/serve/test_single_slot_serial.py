"""Muse Glimmer with one slot (`--parallel 1`, what every default install passes) takes requests one at a time.

strata-glimmer reports batch_slots=1 for it, and the server used that slot like a batch: when a second request arrived, the running one was STOPped
and went on as `BGEN 0`.  With one slot that command drops the prompt cache, reads the whole prompt again without a word (87 s at 77K tokens) and does
not draft.  A much shorter second request during a prompt read also sent `BYIELD`, which strata-glimmer does not know: the second request failed with
"unknown command" and the NEXT request was answered with the second one's text.

The fake engine below keeps the parts of glimmer_main.cpp's line protocol this depends on: STOP is seen only at the front of the queue, an unknown line
is answered with ERR when its turn comes, BGEN starts from token 0, GEN keeps the prompt cache.  Its reply is the prompt's first token, repeated, so
every reply shows whose it is.  No GPU, no model.
"""
import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate

FAKE = r'''
import collections, sys, threading, time
args = sys.argv[1:]
slots = max(1, int(args[args.index("--parallel") + 1] if "--parallel" in args else args[args.index("--batch") + 1]))
log = open(args[args.index("--log") + 1], "a", buffering=1)
q, cv, eof = collections.deque(), threading.Condition(), []

def read():
    for line in sys.stdin:
        with cv:
            q.append(line.strip())
            cv.notify_all()
    with cv:
        eof.append(1)
        cv.notify_all()

def say(*lines):
    sys.stdout.write("".join(x + "\n" for x in lines))
    sys.stdout.flush()

def stopped():
    with cv:
        if q and q[0] == "STOP":
            q.popleft()
            return True
        return False

threading.Thread(target=read, daemon=True).start()
say(f"INFO engine=0 arch=muse-glimmer backend=cuda gpus=1 vocab=258 batch_slots={slots} mtp=1 images=1 prefix_cache=1", "READY 65536 stop")
live, active = [], {}

def shared(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n

while True:
    with cv:
        while not q and not eof and not active:
            cv.wait()
        line = q.popleft() if q else None
    if line is None:
        if not active:
            break
        time.sleep(0.002)
        for s, (tok, left, made) in list(active.items()):
            say(f"BT {s} {tok}")
            active[s] = (tok, left - 1, made + 1)
            if left <= 1:
                say(f"BDONE {s} {made + 1} length 1.0")
                del active[s]
        continue
    f = line.split()
    if line == "QUIT":
        break
    elif line == "STOP":
        log.write("STOP\n")
        for s in list(active):
            say(f"BDONE {s} {active.pop(s)[2]} cancel 1.0")
    elif f and f[0] == "BSTOP":
        s = int(f[1])
        if s in active:
            say(f"BDONE {s} {active.pop(s)[2]} cancel 1.0")
    elif f and f[0] in ("GEN", "BGEN"):
        ids = [int(x) for x in f[-1].split(",")]
        bgen = f[0] == "BGEN"
        new = int(f[2] if bgen else f[1])
        kept = 0 if bgen else min(shared(live, ids), len(ids) - 1)
        log.write(f"{f[0]} prompt={len(ids)} kept={kept}\n")
        pos, stop = kept, False
        while pos < len(ids) and not stop:
            time.sleep(0.01)
            pos = min(len(ids), pos + 64)
            if not bgen:
                stop = stopped()
                say(f"PP {pos} {len(ids)} 1.0 1.0")
        if bgen:
            live = []
            more = new > 1
            say(f"T {ids[0]}", f"DONE 1 {len(ids)} 1.0 0.0 {'continue' if more else 'length'} 0 0 0", f"BADM {f[1]} {int(more)}")
            if more:
                active[int(f[1])] = (ids[0], new - 1, 1)
            continue
        made = 0
        while made < new and not stop:
            time.sleep(0.002)
            say(f"T {ids[0]}")
            made += 1
            stop = stopped()
        live = ids[:pos] + [ids[0]] * max(0, made - 1)
        say(f"DONE {made} {len(ids)} 1.0 1.0 {'cancel' if stop else 'length'} 0 0 {kept}")
    elif line:
        log.write(f"UNKNOWN {line}\n")
        say(f"ERR unknown command (expected GEN, BGEN, BSTOP, STOP, PREFILL, ENC_IMG, IMG, or QUIT; got: {line[:64]})")
'''


class Request(threading.Thread):
    """One request through Service.run (where a serial engine's queue is), on a thread of its own as in the HTTP server."""
    def __init__(self, svc, ids, max_new, sampling=None):
        super().__init__(daemon=True)
        self.svc, self.ids, self.max_new, self.sampling = svc, ids, max_new, sampling or {}
        self.cancel, self.text, self.error, self.done = threading.Event(), "", None, None
        self.start()

    def run(self):
        try:
            for kind, x in self.svc.run(self.ids, False, None, self.max_new, self.sampling, self.cancel):
                if kind == "event":
                    self.text += x.text or ""
                elif kind == "done":
                    self.done = x
        except Exception as e:                      # noqa: BLE001
            self.error = e

    def wait_for_text(self, n):
        end = time.monotonic() + 20
        while len(self.text) < n and self.is_alive() and time.monotonic() < end:
            time.sleep(0.001)
        return self


def prompt(letter, n):
    """n tokens that begin with `letter` (the fake's reply repeats it)."""
    return [ord(letter)] + [65 + i % 26 for i in range(n - 1)]


class SingleSlot(unittest.TestCase):
    def begin(self, *args, exe="strata-glimmer"):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "fake.py", Path(tmp.name) / "log.txt"
        script.write_text(FAKE, encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        popen, self.printed = subprocess.Popen, io.StringIO()
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: popen([sys.executable, "-B", str(script), *cmd[1:]], **kw)), \
                contextlib.redirect_stdout(self.printed):
            engine = server.StrataEngine(exe, [*args, "--log", str(self.log)])
        self.addCleanup(engine.close)
        self.svc = server.Service(engine, server.ByteTokenizer(), ChatTemplate(Path(server.__file__).parent / "chat_template.jinja"))
        return engine

    def commands(self):
        return self.log.read_text(encoding="utf-8").splitlines()

    def finish(self, *requests):
        for r in requests:
            r.join(30)
            self.assertFalse(r.is_alive(), "a request never ended")

    def test_a_second_request_waits_while_the_first_one_writes(self):
        engine = self.begin("--parallel", "1")
        chat = prompt("a", 900)
        self.finish(Request(self.svc, chat, 2))
        first = Request(self.svc, chat + prompt("x", 40), 200).wait_for_text(10)
        second = Request(self.svc, prompt("b", 300), 30)
        self.finish(first, second)
        self.assertEqual((first.error, first.text), (None, "a" * 200))
        self.assertEqual((second.error, second.text), (None, "b" * 30))
        # the running request is not stopped, keeps its cache, and nothing is read twice
        self.assertEqual(self.commands(), ["GEN prompt=900 kept=0", "GEN prompt=940 kept=900", "GEN prompt=300 kept=0"])
        self.assertEqual(engine.batch, 0)

    def test_a_short_request_during_a_long_prompt_read(self):
        self.begin("--parallel", "1")
        first = Request(self.svc, prompt("a", 4000), 60)
        time.sleep(0.1)                                         # the read takes 0.6 s
        second = Request(self.svc, prompt("b", 300), 30)
        self.finish(first, second)
        third = Request(self.svc, prompt("c", 300), 20)
        self.finish(third)
        self.assertEqual([(r.text, r.error) for r in (first, second, third)], [("a" * 60, None), ("b" * 30, None), ("c" * 20, None)])     # each its own reply
        self.assertEqual([c.split()[0] for c in self.commands()], ["GEN"] * 3)

    def test_an_image_request_waits_while_a_text_request_writes(self):
        self.begin("--parallel", "1")
        first = Request(self.svc, prompt("a", 900), 200).wait_for_text(10)
        picture = Request(self.svc, prompt("p", 300), 30, {"strata_hy4_images": ["picture.png"]})
        self.finish(first, picture)
        self.assertEqual((first.text, picture.text), ("a" * 200, "p" * 30))
        self.assertEqual([c.split()[0] for c in self.commands()], ["GEN"] * 2)

    def test_a_one_token_request_keeps_the_prompt_cache(self):
        self.begin("--parallel", "1")
        chat = prompt("a", 900)
        for n in (1, 5):
            self.finish(Request(self.svc, chat, n))
        self.assertEqual(self.commands(), ["GEN prompt=900 kept=0", "GEN prompt=900 kept=899"])

    def test_a_client_that_leaves_the_queue_does_not_stop_the_running_request(self):
        self.begin("--parallel", "1")
        first = Request(self.svc, prompt("a", 900), 240).wait_for_text(10)      # (under the 256 equal tokens that end a reply)
        second = Request(self.svc, prompt("b", 300), 30)
        time.sleep(0.05)
        second.cancel.set()
        self.finish(first)
        third = Request(self.svc, prompt("c", 300), 20)
        self.finish(third)
        self.assertEqual((first.text, second.text, third.text), ("a" * 240, "", "c" * 20))
        self.assertEqual([c.split()[0] for c in self.commands()], ["GEN"] * 2)

    def test_waiting_requests_run_in_order_of_arrival_and_a_leaving_one_goes_at_once(self):
        self.begin("--parallel", "1")
        with mock.patch.object(server, "QUEUE_BEAT_S", 0.03):                    # several keep-alives per wait: each one used to cost the place in the queue
            requests = [Request(self.svc, prompt("a", 900), 120).wait_for_text(10)]
            for i in range(1, 6):
                requests.append(Request(self.svc, prompt("a", 900 + i), 1))
                while self.svc.status["queued"] < i:
                    time.sleep(0.001)
            requests[3].cancel.set()
            requests[3].join(5)
            self.assertTrue(requests[0].is_alive(), "it left only when the turn was free")
            self.finish(*requests)
        self.assertEqual([c.split()[1] for c in self.commands()], [f"prompt={n}" for n in (900, 901, 902, 904, 905)])

    def test_session_files_are_refused_before_the_engine_sees_them(self):
        """strata-glimmer has no SAVE / RESTORE; its "unknown command" ends the engine."""
        engine = self.begin("--parallel", "1")
        with tempfile.TemporaryDirectory() as folder:
            self.svc.slot_save_path = folder
            (Path(folder) / "chat").touch()
            for action in ("save", "restore"):
                code, body = self.svc.slot_action("0", action, "chat")
                self.assertEqual((code, body["error"]["message"]), (501, "Muse Glimmer does not support session files"))
        self.finish(Request(self.svc, prompt("a", 300), 5))
        self.assertTrue(engine.alive())
        self.assertEqual(self.commands(), ["GEN prompt=300 kept=0"])

    def test_the_start_says_nothing_about_one_slot(self):
        self.begin("--parallel", "1")
        self.assertNotIn("parallel requests:", self.printed.getvalue())

    def test_two_slots_still_run_together_and_never_yield(self):
        engine = self.begin("--parallel", "2")
        self.assertEqual(engine.batch, 2)
        first = Request(self.svc, prompt("a", 4000), 200)
        time.sleep(0.1)                                         # during the read: BYIELD was sent here
        second = Request(self.svc, prompt("b", 300), 30)
        self.finish(first, second)
        third = Request(self.svc, prompt("c", 300), 20)
        self.finish(third)
        self.assertEqual([(r.text, r.error) for r in (first, second, third)], [("a" * 200, None), ("b" * 30, None), ("c" * 20, None)])
        self.assertFalse([c for c in self.commands() if c.startswith("UNKNOWN")])
        self.assertIn("BGEN", {c.split()[0] for c in self.commands()})

    def test_one_slot_of_another_engine_is_left_alone(self):
        self.assertEqual(self.begin("--batch", "1", exe="strata").batch, 1)


class LeavingTheLine(unittest.TestCase):
    """A client that leaves while its request waits for the turn outside generate(): for a picture, or for an engine that has to be started."""

    def setUp(self):
        self.svc = server.Service.__new__(server.Service)
        self.svc.fifo = server.TurnLock()

    def waiter(self, enter):
        """Runs `with enter(cancel)` in a thread while the turn is taken; returns its cancel event, the thread and what happened."""
        cancel, seen = threading.Event(), []

        def wait():
            try:
                with enter(cancel):
                    seen.append("ran")
            except (server.ClientGone, server.QueueCancelled) as e:
                seen.append(type(e).__name__)
        t = threading.Thread(target=wait, daemon=True)
        t.start()
        end = time.monotonic() + 5
        while not self.svc.fifo._line and time.monotonic() < end:
            time.sleep(0.001)
        return cancel, t, seen

    def test_it_does_not_run_when_the_turn_comes_right_after(self):
        for enter, error in ((self.svc._turn, "ClientGone"), (lambda c: self.svc._inference_fifo(None, c), "QueueCancelled")):
            with self.subTest(error=error):
                self.svc.fifo.acquire()
                cancel, t, seen = self.waiter(enter)
                cancel.set()
                self.svc.fifo.release()
                t.join(5)
                self.assertEqual((seen, self.svc.fifo.locked()), ([error], False))

    def test_it_leaves_while_the_turn_is_taken(self):
        with self.svc.fifo:
            cancel, t, seen = self.waiter(lambda c: self.svc._inference_fifo(None, c))
            cancel.set()
            t.join(5)
            self.assertEqual((seen, self.svc.fifo._line), (["QueueCancelled"], []))


if __name__ == "__main__":
    unittest.main()
