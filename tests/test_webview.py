import asyncio
import http.client
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from refl import webview
from refl.client import ServerError
from refl.webpage import PAGE
from refl.webview import WebView
from tests.fakes import call, make_engine, reflection_route, text, verdict


class _Page:
    """Read the events of a web view as the page's EventSource does."""

    def __init__(self, view):
        self.connection = http.client.HTTPConnection("127.0.0.1", view.server.server_port, timeout=5)
        self.connection.request("GET", "/events")
        self.reply = self.connection.getresponse()

    def next(self):
        while True:
            line = self.reply.readline()
            if not line:
                raise AssertionError("The event stream ended")
            if line.startswith(b"data: "):
                return json.loads(line[len(b"data: "):])

    def close(self):
        self.connection.close()


class WebViewTest(unittest.TestCase):
    def setUp(self):
        self.view = WebView(0)
        self.addCleanup(self.view.close)

    def get(self, path, host=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.view.server.server_port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", path, headers={"Host": host} if host else {})
        reply = connection.getresponse()
        return reply.status, reply.read().decode("utf-8")

    def test_a_page_gets_each_request_with_its_reply_and_tool_calls(self):
        view = self.view
        view.describe(model="main", fork_model="critic")
        view.task("Check it.")
        request = view.request("Skeptic", "critic", True, 7)
        request.piece("thinking", "Let me")
        request.piece("thinking", " look.")
        request.piece("tool", '{"path": "a.txt"}')
        request.end({"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]})
        view.message("reflect read_file a.txt")
        # The main branch's thinking and narration are on the page already, as its replies streamed.
        view.message("Thinking\nHm.")
        view.message("» Reading a.txt.")
        view.progress(phase="Reflection", reviewers=(1, 3), actor=("Skeptic", "reading", "work"),
                      stream=("Skeptic", "thinking", 2, 1.0, "look."))
        page = _Page(view)
        self.addCleanup(page.close)
        self.assertEqual(page.next(), [{"t": "reset", "info": {"model": "main", "fork_model": "critic"}}])
        records = page.next()
        self.assertEqual([record["t"] for record in records],
                         ["info", "item", "item", "text", "text", "end", "item", "phase", "actor", "counts"])
        self.assertEqual({name: value for name, value in records[2].items() if name != "at"},
                         {"t": "item", "id": 2, "type": "request", "actor": "Skeptic", "model": "critic",
                          "fork": True, "branch": 7})
        # Neighbouring pieces travel as one.
        self.assertEqual((records[3]["kind"], records[3]["text"]), ("thinking", "Let me look."))
        end = records[5]
        self.assertEqual((end["calls"], end["error"], end["tokens"]), ([["read_file", '{"path": "a.txt"}']], "", 3))
        self.assertEqual((records[6]["column"], records[6]["text"]), ("forks", "reflect read_file a.txt"))
        self.assertEqual(records[9]["counts"], {"reviewers": [1, 3]})
        # A page that is open gets what happens next, and hears when the run ends.
        view.finished()
        self.assertEqual(page.next()[0]["text"], "Task finished")
        view.close()
        self.assertEqual(page.next(), [{"t": "bye"}])

    def test_a_reply_that_did_not_stream_is_shown_whole(self):
        self.view.request("Main branch", "main", False).end({"reasoning_content": "Hm.", "content": "Done."})
        self.view.request("Main branch", "main", False).end(error=ServerError("The server stopped."))
        records, _ = self.view.read(0)
        self.assertEqual([(record["kind"], record["text"]) for record in records if record["t"] == "text"],
                         [("thinking", "Hm."), ("writing", "Done.")])
        self.assertEqual([record["error"] for record in records if record["t"] == "end"], ["", "The server stopped."])

    def test_only_this_computers_own_name_is_answered(self):
        port = self.view.server.server_port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            status, page = self.get("/", host)
            self.assertEqual((status, "EventSource" in page), (200, True))
        # Another name that resolves to 127.0.0.1 would let its website read the page.
        for path in ("/", "/events"):
            self.assertEqual(self.get(path, f"attacker.example:{port}")[0], 403)
        self.assertEqual(self.get("/other")[0], 404)
        self.assertNotIn("innerHTML", PAGE)

    def test_a_taken_port_is_refused_when_named_and_avoided_otherwise(self):
        taken = self.view.server.server_port
        with self.assertRaisesRegex(OSError, f"cannot use port {taken}"):
            WebView(taken)
        with mock.patch.object(webview, "DEFAULT_PORT", taken):
            other = WebView()
        self.addCleanup(other.close)
        self.assertNotEqual(other.server.server_port, taken)

    def test_old_records_are_forgotten_but_not_what_goes_on(self):
        with mock.patch.object(webview, "_MOST_RECORDS", 20):
            self.view.task("An old task.")
            request = self.view.request("Main branch", "main", False)
            for number in range(100):
                request.piece("thinking", str(number))
        records, latest = self.view.read(0)
        self.assertLessEqual(len(records), 21)
        self.assertEqual(latest, 102)
        self.assertEqual((records[0]["t"], records[0]["id"]), ("item", 2))
        self.assertEqual(records[-1]["text"], "99")
        self.assertEqual(self.view.read(101)[0], records[-1:])

    def test_the_engine_reports_every_request_with_its_model(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "status.txt").write_text("old_ready\n", encoding="utf-8")
            engine, server, _ = make_engine(Path(directory), [
                text("It is ready. <verify>status.txt says old_ready</verify>"),
                call("read_file", path="status.txt"), verdict("supported", "status.txt line 1"),
                text("It is ready."),
            ], fork_model="critic", watch=self.view)
            asyncio.run(engine.respond("Is it ready?"))
        records, _ = self.view.read(0)
        requests = [record for record in records if record.get("type") == "request"]
        self.assertEqual([(record["model"], record["fork"]) for record in requests],
                         [("model", False), ("critic", True), ("critic", True), ("model", False)])
        self.assertEqual([request["streamed"] for request in server.requests], [True] * 4)
        # Both requests of one check come from the same fork.
        self.assertEqual(len({(record["actor"], record["branch"]) for record in requests if record["fork"]}), 1)
        ends = [record for record in records if record["t"] == "end"]
        self.assertEqual(len(ends), 4)
        self.assertEqual(ends[0]["numbers"], {"prompt": 100, "reply": 5, "speed": 9.5})
        self.assertEqual([(record["kind"], record["name"], record["result"], record["detail"])
                          for record in records if record["t"] == "result"],
                         [("claim", "Verifier 1", "verified", "status.txt says old_ready")])
        self.assertIn("It", [record.get("text", "").strip() for record in records])

    def test_each_reviewers_idea_reports_how_it_ended(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "a.txt").write_text("a\n", encoding="utf-8")
            route = reflection_route(facts={"Known alternative": "a.txt line 1 says a",
                                            "Analogy": "a.txt line 1 says b", "Naive shortcut": ""},
                                     statuses={"says b": "contradicted"})
            engine, _, _ = make_engine(Path(directory), [text("Done.")], route=route, watch=self.view)
            asyncio.run(engine.respond("Look at a.txt."))
            asyncio.run(engine.reflect())
        records, _ = self.view.read(0)
        results = {record["name"]: (record["result"], record["detail"])
                   for record in records if record["t"] == "result" and record["kind"] == "idea"}
        self.assertEqual(results["Known alternative"], ("proven", "Known alternative idea"))
        self.assertEqual(results["Analogy"], ("dropped", "Facts refuted: Analogy idea"))
        self.assertEqual(results["Naive shortcut"], ("dropped", "No facts named: Naive shortcut idea"))

    def test_a_failed_request_ends_with_its_error(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _, _ = make_engine(Path(directory), [ServerError("The server stopped.")], watch=self.view)
            with self.assertRaises(ServerError):
                asyncio.run(engine.respond("hi"))
        records, _ = self.view.read(0)
        self.assertEqual([record["error"] for record in records if record["t"] == "end"], ["The server stopped."])


if __name__ == "__main__":
    unittest.main()
