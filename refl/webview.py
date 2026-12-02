"""A local, view-only web page that shows the main task and each fork's thinking while they stream.

The engine reports every model request here, with the pieces of its reply as they arrive, and a small HTTP server
on 127.0.0.1 sends them to the page as server-sent events. The server runs in threads of its own.
"""

import asyncio
import bisect
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .style import CHAT_MARK, is_detail
from .webpage import PAGE

DEFAULT_PORT = 8765
# Records kept for a page that connects later or reloads. A streamed token takes one record.
_MOST_RECORDS = 300_000
# Seconds between two sends to a page, so that tokens travel in batches, and the most between two signs of life.
_BATCH = 0.1
_ALIVE = 15
# Seconds between two reports of a streaming reply's speed.
_RATE = 1.0
# The page loads nothing from elsewhere.
_POLICY = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'"


class WebView:
    """Collect what happens in a Reflect run, and serve it to browsers on this computer.

    Everything is a numbered record, so a page that connects late or reloads gets the whole run so far.
    """

    def __init__(self, port=None):
        # Port None takes the default port, or any free one while another program has that.
        self.server = _bind(port)
        self.server.view = self
        self.url = f"http://127.0.0.1:{self.server.server_port}/"
        self.changed = threading.Condition()
        self.records = []
        self.numbers = []
        self.number = 0
        self.items = 0
        self.info = {}
        self.closed = False
        self.readers = 0
        threading.Thread(target=self.server.serve_forever, args=(0.1,), daemon=True).start()

    # From Reflect.

    def describe(self, **info):
        """Set what the page's header says about the run, such as the models and the workspace."""
        self.info.update(info)
        self._add(t="info", info=dict(self.info))

    def task(self, prompt):
        self._item(type="task", text=prompt)

    def finished(self, error=None):
        self._item(type="line", column="main", ends=True, style="error" if error else "done",
                   text=f"Task stopped: {error}" if error else "Task finished")

    def message(self, text):
        """Take one of Reflect's terminal messages, all of them, also those the terminal leaves out."""
        # The main branch's thinking and narration are already on the page, as its replies streamed.
        if not text.startswith(("Thinking\n", CHAT_MARK)):
            self._item(type="line", column="forks" if is_detail(text) else "main", text=text)

    def request(self, actor, model, fork, branch=None):
        """Add one model request, and return it to take the pieces of its reply. `branch` is the fork's first node.

        The page puts one actor's forks of a phase, such as a reviewer and the verifier of its facts, on one card.
        """
        return _Request(self, self._item(type="request", actor=actor, model=model, fork=fork, branch=branch))

    def result(self, kind, name, result, detail=""):
        """How an idea, finding, claim, or ruling ended, such as ("idea", "Analogy", "proven", the idea)."""
        self._add(t="result", kind=kind, name=name, result=result, detail=detail)

    def progress(self, **fields):
        """Take the engine's progress, as the status panel does: the phase, its counts, and what actors do."""
        # Streamed pieces come through each request, with their whole text.
        fields.pop("stream", None)
        phase = fields.pop("phase", None)
        if phase is not None:
            self._add(t="phase", phase=phase)
        actor = fields.pop("actor", None)
        if actor is not None:
            name, doing, tone = actor
            self._add(t="actor", name=name, doing=doing, tone=tone)
        counts = {name: list(value) for name, value in fields.items() if isinstance(value, tuple)}
        if counts:
            self._add(t="counts", counts=counts)

    def close(self):
        """Send the pages what is left, tell them the run has ended, and stop the server."""
        with self.changed:
            self.closed = True
            self.changed.notify_all()
            self.changed.wait_for(lambda: not self.readers, timeout=2)
        self.server.shutdown()
        self.server.server_close()

    # The records.

    def _item(self, **record):
        with self.changed:
            self.items += 1
            self._add(t="item", id=self.items, at=time.time(), **record)
            return self.items

    def _add(self, **record):
        with self.changed:
            self.number += 1
            self.records.append(record)
            self.numbers.append(self.number)
            if len(self.records) > _MOST_RECORDS:
                self._forget()
            self.changed.notify_all()

    def _forget(self):
        """Drop the older half, but keep what introduces an item that goes on, so that its later text has a place."""
        half = len(self.records) // 2
        going_on = {record["id"] for record in self.records[half:] if "id" in record}
        kept = [index for index in range(half)
                if self.records[index]["t"] == "item" and self.records[index]["id"] in going_on]
        self.records = [self.records[index] for index in kept] + self.records[half:]
        self.numbers = [self.numbers[index] for index in kept] + self.numbers[half:]

    def read(self, after, wait=_ALIVE):
        """The records numbered after `after`, waiting up to `wait` seconds for one, and the latest number."""
        with self.changed:
            if self.number <= after and not self.closed:
                self.changed.wait(wait)
            return self.records[bisect.bisect_right(self.numbers, after):], self.number


class _Request:
    """One model request on the page."""

    def __init__(self, view, item):
        self.view = view
        self.item = item
        self.started = time.monotonic()
        self.tokens = 0
        # Seconds until the first piece, and when the speed was last reported.
        self.first = self.reported = None
        self.numbers = {}

    def piece(self, kind, text):
        """A streamed piece of the reply: kind is thinking, writing, or tool."""
        if text:
            # A streamed piece is about one token.
            self.tokens += 1
            self.view._add(t="text", id=self.item, kind=kind, text=text)
            now = time.monotonic()
            if self.first is None:
                self.first, self.reported = now - self.started, now
            elif now - self.reported >= _RATE:
                self.reported = now
                self.view._add(t="rate", id=self.item, tokens=self.tokens,
                               rate=round((self.tokens - 1) / (now - self.started - self.first), 1))

    def usage(self, usage, timings):
        """The server's token counts and speeds of the reply."""
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        values = {"prompt": usage.get("prompt_tokens"), "reply": usage.get("completion_tokens"),
                  "cached": timings.get("cache_n") if cached is None else cached,
                  "read_speed": timings.get("prompt_per_second"), "speed": timings.get("predicted_per_second"),
                  "drafted": timings.get("draft_n"), "accepted": timings.get("draft_n_accepted")}
        self.numbers = {name: value for name, value in values.items() if isinstance(value, (int, float))}


    def end(self, message=None, error=None):
        message = message or {}
        if not self.tokens:
            # A server that does not stream sends the reply whole.
            for field, kind in (("reasoning_content", "thinking"), ("content", "writing")):
                if isinstance(message.get(field), str) and message[field]:
                    self.view._add(t="text", id=self.item, kind=kind, text=message[field])
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                calls.append([str(function.get("name")), str(function.get("arguments"))])
        if isinstance(error, asyncio.CancelledError):
            note = "cancelled"
        else:
            note = "" if error is None else str(error) or type(error).__name__
        self.view._add(t="end", id=self.item, calls=calls, error=note, tokens=self.tokens,
                       seconds=round(time.monotonic() - self.started, 1),
                       first=None if self.first is None else round(self.first, 1), numbers=self.numbers)


def _merged(records):
    """Join neighbouring pieces of one reply, which arrive one token at a time."""
    merged = []
    for record in records:
        last = merged[-1] if merged else None
        if (last and record["t"] == last["t"] == "text" and record["id"] == last["id"]
                and record["kind"] == last["kind"]):
            last["text"] += record["text"]
        else:
            merged.append(dict(record))
    return merged


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, this option would let a second server take a port that another one listens on.
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):  # A browser that went away is no error.
            super().handle_error(request, client_address)


def _bind(port):
    if port is not None:
        try:
            return _Server(("127.0.0.1", port), _Handler)
        except OSError as error:
            raise OSError(f"The web view cannot use port {port} ({error}). Pass another --web-port.") from error
    try:
        return _Server(("127.0.0.1", DEFAULT_PORT), _Handler)
    except OSError:
        return _Server(("127.0.0.1", 0), _Handler)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        port = self.server.server_port
        # A website could point a host name of its own at 127.0.0.1 and then read this page's text, which holds
        # the project's files. Its requests carry that name.
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.send_error(403)
        elif self.path == "/":
            page = PAGE.encode("utf-8")
            self._head("text/html; charset=utf-8", len(page))
            self.wfile.write(page)
        elif self.path == "/events":
            self._head("text/event-stream")
            self._events(self.server.view)
        else:
            self.send_error(404)

    def _head(self, kind, length=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def _events(self, view):
        with view.changed:
            view.readers += 1
        try:
            self._send([{"t": "reset", "info": dict(view.info)}])
            seen = 0
            while True:
                closed = view.closed  # Read first, so that records added before closing are still sent.
                records, seen = view.read(seen)
                if records:
                    self._send(_merged(records))
                elif not closed:
                    self.wfile.write(b": alive\n\n")
                    self.wfile.flush()
                if closed:
                    self._send([{"t": "bye"}])
                    return
                time.sleep(_BATCH)
        except OSError:
            pass  # The page was closed or reloaded.
        finally:
            with view.changed:
                view.readers -= 1
                view.changed.notify_all()

    def _send(self, records):
        self.wfile.write(f"data: {json.dumps(records)}\n\n".encode("ascii"))
        self.wfile.flush()

    def log_message(self, format, *args):
        pass  # Reflect's terminal shows its own messages only.
