import asyncio
import json
import socket
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from refl.client import THINKING_BUDGET_MESSAGE, ContextLimitError, LlamaClient, ServerError, ServerProperties, TokenLimitError
from refl.transport import HttpClient

_REPLY = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hi."}}]}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        url = urllib.parse.urlsplit(self.path)
        request = SimpleNamespace(method=self.command, path=url.path, params=dict(urllib.parse.parse_qsl(url.query)),
                                  json=json.loads(body) if body else None, headers=self.headers)
        # A handler returns the status and a JSON payload, or a text body with its content type.
        status, payload, *kind = self.server.handler(request)
        data = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", kind[0] if kind else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # The client stopped waiting.

    do_POST = do_GET

    def log_message(self, format, *args):
        pass


class LocalServer:
    """An HTTP server on a free local port that answers each request with handler(request)."""

    def __init__(self, handler):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.handler = handler
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *exc_info):
        self.server.shutdown()
        self.server.server_close()


def serve(handler, use, **options):
    """Run use(client) with a LlamaClient whose requests go to handler."""
    with LocalServer(handler) as server:
        return asyncio.run(use(LlamaClient(HttpClient(server.url, **options))))


class ClientTest(unittest.TestCase):
    def test_slot_queries_name_the_router_model(self):
        seen = []

        def handler(request):
            seen.append((request.path, request.params))
            if request.params.get("model") != "fork model":
                return 400, {"error": "model required"}
            return 200, [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}]

        async def use(client):
            self.assertEqual(await client.slots("fork model"), (2, 1))
            self.assertEqual(len(await client.slot_stats("fork model")), 2)

        serve(handler, use)
        self.assertEqual(seen, [("/slots", {"model": "fork model"})] * 2)

    def test_properties_report_the_context_the_build_and_the_effort_levels(self):
        seen = []

        def handler(request):
            seen.append((request.path, request.params.get("model")))
            return 200, {
                "default_generation_settings": {"n_ctx": 32768}, "build_info": "b12560-6aee50801",
                "chat_template_caps": {"reasoning_effort_levels": ["low", "medium", "xhigh"],
                                       "reasoning_effort_rejected": ["minimal", "max"]},
                "modalities": {"vision": True, "audio": False},
            }

        result = serve(handler, lambda client: client.properties("qwen"))
        self.assertEqual(result, ServerProperties(32768, "b12560-6aee50801", ["low", "medium", "xhigh"],
                                                  ["minimal", "max"], vision=True))
        self.assertEqual(seen, [("/props", "qwen")])

    def test_models_lists_every_model_a_router_serves(self):
        listed = {"data": [{"id": "qwen38"}, {"id": "inkling2"}]}
        self.assertEqual(serve(lambda request: (200, listed), lambda client: client.models()), ["qwen38", "inkling2"])
        self.assertEqual(serve(lambda request: (200, listed), lambda client: client.default_model()), "qwen38")
        with self.assertRaisesRegex(ServerError, "No model found"):
            serve(lambda request: (200, {"data": []}), lambda client: client.default_model())

    def test_a_thinking_switch_shows_in_the_rendered_template(self):
        seen = []

        def handler(request, reads_switch):
            seen.append((request.path, request.json["model"], request.json["chat_template_kwargs"]))
            thinking = reads_switch and request.json["chat_template_kwargs"]["enable_thinking"]
            return 200, {"prompt": "<user>Hi.<model>" + ("<think>" if thinking else "")}

        for reads_switch in (True, False):
            found = serve(lambda request: handler(request, reads_switch),
                          lambda client: client.has_thinking_switch("qwen"))
            self.assertIs(found, reads_switch)
        self.assertEqual(seen[:2], [("/apply-template", "qwen", {"enable_thinking": True}),
                                    ("/apply-template", "qwen", {"enable_thinking": False})])
        # Basalt has no /apply-template, so nothing is known about its template.
        self.assertIsNone(serve(lambda request: (404, {"error": "Not Found"}),
                                lambda client: client.has_thinking_switch("qwen")))

    def test_a_router_without_the_model_reports_no_context_size(self):
        def handler(request):
            return 200, {"role": "router", "default_generation_settings": {"n_ctx": 0}}

        self.assertEqual(serve(handler, lambda client: client.properties("qwen")), ServerProperties())

    def test_completion_returns_the_context_tokens(self):
        def handler(request):
            return 200, {**_REPLY, "usage": {"prompt_tokens": 40, "completion_tokens": 2, "total_tokens": 42}}

        message, tokens = serve(handler, lambda client: client.complete("qwen", [], [], 16))
        self.assertEqual((message["content"], tokens), ("Hi.", 42))

    def test_a_request_that_does_not_fit_raises_a_context_error(self):
        def handler(request):
            return 400, {"error": {
                "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 33010, "n_ctx": 32768,
                "message": "request (33010 tokens) exceeds the available context size (32768 tokens)",
            }}

        with self.assertRaises(ContextLimitError) as raised:
            serve(handler, lambda client: client.complete("qwen", [], [], 16))
        self.assertEqual((raised.exception.tokens, raised.exception.n_ctx), (33010, 32768))
        self.assertEqual(str(raised.exception),
                         "The request needs 33,010 tokens, but llama-server holds 32,768 tokens of context per slot.")

    def test_a_basalt_request_that_does_not_fit_counts_the_reply(self):
        def handler(request):
            return 400, {"error": {"type": "invalid_request_error", "message": (
                "request exceeds the context window: prompt (80052 tokens) + max tokens (16384) exceeds the "
                "context (65536); requests are never truncated.")}}

        with self.assertRaises(ContextLimitError) as raised:
            serve(handler, lambda client: client.complete("qwen", [], [], 16384))
        error = raised.exception
        self.assertEqual((error.tokens, error.reply_tokens, error.n_ctx), (80052, 16384, 65536))
        self.assertTrue(str(error).startswith(
            "The request needs 80,052 tokens plus 16,384 for the reply, but the server holds 65,536 tokens"))

    def test_a_session_is_sent_as_a_header_only_when_given(self):
        seen = []

        def handler(request):
            seen.append(request.headers.get("x-session-id"))
            return 200, _REPLY

        async def use(client):
            await client.complete("qwen", [], [], 16, session="abc-7")
            await client.complete("qwen", [], [], 16)

        serve(handler, use)
        self.assertEqual(seen, ["abc-7", None])

    def test_other_error_replies_name_the_endpoint_and_the_message(self):
        def handler(request):
            return 503, {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}

        with self.assertRaisesRegex(ServerError, "^/health returned HTTP 503: Loading model$"):
            serve(handler, lambda client: client.check_health())

    def test_a_streamed_reply_reports_its_pieces_and_joins_into_the_same_message(self):
        def event(delta, finish=None, usage=None):
            data = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                data["usage"] = usage
            return f"data: {json.dumps(data)}\n\n"

        stream = "".join([
            event({"role": "assistant", "content": ""}), ": keep-alive\n\n",
            event({"reasoning_content": "Read "}), event({"reasoning_content": "it."}),
            event({"content": "Reading."}),
            event({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                   "function": {"name": "read_file", "arguments": "{\"pa"}}]}),
            event({"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"a.txt\"}"}}]}),
            event({}, finish="tool_calls", usage={"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}),
            'data: {"choices": [], "timings": {"predicted_per_second": 9.5}}\n\n',
            "data: [DONE]\n\n",
        ])
        payloads, pieces, counted = [], [], []

        def handler(request):
            payloads.append(request.json)
            return 200, stream, "text/event-stream"

        message, tokens = serve(handler, lambda client: client.complete(
            "qwen", [], [], 64, on_text=lambda kind, text: pieces.append((kind, text)),
            on_usage=lambda usage, timings: counted.append((usage["prompt_tokens"], timings))))
        self.assertEqual(counted, [(40, {"predicted_per_second": 9.5})])
        self.assertEqual((payloads[0]["stream"], payloads[0]["stream_options"]), (True, {"include_usage": True}))
        self.assertEqual(pieces, [("thinking", "Read "), ("thinking", "it."), ("writing", "Reading."),
                                  ("tool", "{\"pa"), ("tool", "th\": \"a.txt\"}")])
        self.assertEqual(message, {"role": "assistant", "content": "Reading.", "reasoning_content": "Read it.",
                                   "tool_calls": [{"id": "c1", "type": "function", "function": {
                                       "name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]})
        self.assertEqual(tokens, 49)

    def test_a_cut_off_reply_carries_the_tokens_that_tell_why(self):
        usage = {"prompt_tokens": 500, "completion_tokens": 12, "total_tokens": 512}
        reply = {"choices": [{"message": {"role": "assistant", "content": "Half"}, "finish_reason": "length"}],
                 "usage": usage}

        with self.assertRaises(TokenLimitError) as raised:
            serve(lambda request: (200, reply), lambda client: client.complete("qwen", [], [], 64))
        self.assertEqual((raised.exception.prompt_tokens, raised.exception.reply_tokens), (500, 12))

    def test_a_streamed_request_that_does_not_fit_still_raises_the_context_error(self):
        def handler(request):
            return 400, {"error": {"type": "exceed_context_size_error", "n_prompt_tokens": 900, "n_ctx": 512,
                                   "message": "too long"}}

        with self.assertRaises(ContextLimitError):
            serve(handler, lambda client: client.complete("qwen", [], [], 16, on_text=lambda kind, text: None))

    def test_a_reply_that_fails_while_it_streams_is_an_error_and_not_the_reply(self):
        def piece(content, finish=None):
            return {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}]}

        def complete(*events):
            stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return serve(lambda request: (200, stream, "text/event-stream"),
                         lambda client: client.complete("qwen", [], [], 16, on_text=lambda kind, text: None))

        # After the first piece the status is already sent, so llama-server and Basalt report a failure as an event.
        failed = {"error": {"code": 500, "message": "Failed to parse input at pos 12", "type": "server_error"}}
        with self.assertRaisesRegex(
                ServerError, "^/v1/chat/completions failed while its reply streamed: Failed to parse input at pos 12$"):
            complete(piece("Half"), failed)
        too_long = {"error": {"type": "exceed_context_size_error", "n_prompt_tokens": 900, "n_ctx": 512,
                              "message": "too long"}}
        with self.assertRaises(ContextLimitError) as raised:
            complete(piece("Half"), too_long)
        self.assertEqual((raised.exception.tokens, raised.exception.n_ctx), (900, 512))
        # A stream that just stops has no finish reason.
        with self.assertRaisesRegex(ServerError, "ended its streamed reply before the reply was complete$"):
            complete(piece("Half"))
        message, _ = complete(piece("Half"), piece(" and half.", "stop"))
        self.assertEqual(message["content"], "Half and half.")

    def test_thinking_settings_are_sent_only_with_thinking(self):
        payloads = []

        def handler(request):
            payloads.append(request.json)
            return 200, _REPLY

        async def use(client):
            await client.complete("qwen", [], [], 2048, thinking_budget=1024, reasoning_effort="low")
            await client.complete("qwen", [], [], 2048, thinking=False, thinking_budget=1024, reasoning_effort="low")
            await client.complete("qwen", [], [], 2048)

        serve(handler, use)
        self.assertEqual(payloads[0]["reasoning_budget_tokens"], 1024)
        self.assertEqual(payloads[0]["reasoning_budget_message"], f"\n\n{THINKING_BUDGET_MESSAGE}\n")
        self.assertEqual(payloads[0]["reasoning_effort"], "low")
        fields = {"reasoning_budget_tokens", "reasoning_budget_message", "reasoning_effort"}
        self.assertFalse(fields & (set(payloads[1]) | set(payloads[2])))

    def test_a_budget_of_zero_switches_thinking_off_and_no_limit_is_named(self):
        payloads = []

        def handler(request):
            payloads.append(request.json)
            return 200, _REPLY

        async def use(client):
            await client.complete("qwen", [], [], 2048, thinking_budget=0, reasoning_effort="low")
            await client.complete("qwen", [], [], 2048, thinking_budget=-1)

        serve(handler, use)
        zero, unlimited = payloads
        # Basalt reads a budget of 0 as no limit, so thinking is switched off as well.
        self.assertEqual((zero["chat_template_kwargs"], zero["reasoning_budget_tokens"]),
                         ({"enable_thinking": False}, 0))
        self.assertNotIn("reasoning_effort", zero)
        # Without the field, a server applies its own configured budget.
        self.assertEqual(unlimited["reasoning_budget_tokens"], -1)
        self.assertNotIn("chat_template_kwargs", unlimited)
        self.assertNotIn("reasoning_budget_message", unlimited)

    def test_a_reasoning_effort_that_the_server_refuses_is_found(self):
        def handler(request):
            if request.json.get("reasoning_effort") not in (None, "low"):
                return 400, {"error": {"message": "unknown reasoning effort 'lo'"}}
            return 200, {"prompt": "Hi."}

        self.assertEqual(serve(handler, lambda client: client.rejected_effort("qwen", "lo")),
                         "/apply-template returned HTTP 400: unknown reasoning effort 'lo'")
        self.assertIsNone(serve(handler, lambda client: client.rejected_effort("qwen", "low")))
        # A server without the endpoint, or one that refuses the request with or without a level, says nothing
        # about the level.
        for status in (404, 400):
            self.assertIsNone(serve(lambda request: (status, {"error": "no"}),
                                    lambda client: client.rejected_effort("qwen", "lo")))


class TransportTest(unittest.TestCase):
    def test_requests_keep_the_url_path_query_headers_and_text(self):
        seen = []

        def handler(request):
            seen.append((request.path, request.params, request.headers.get("Authorization"), request.json))
            return 200, {"ok": True}

        async def use(client):
            await client.request("GET", "/props", params={"model": "qwen 3"})
            return await client.request("POST", "/v1/chat/completions", json={"content": "Grüße"})

        with LocalServer(handler) as server:
            client = HttpClient(server.url + "/llama/", headers={"Authorization": "Bearer key"})
            response = asyncio.run(use(client))
        self.assertEqual(response.json(), {"ok": True})
        self.assertEqual(seen, [
            ("/llama/props", {"model": "qwen 3"}, "Bearer key", None),
            ("/llama/v1/chat/completions", {}, "Bearer key", {"content": "Grüße"}),
        ])

    def test_a_server_that_is_not_running_is_reported(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        with self.assertRaisesRegex(ServerError, f"^Could not reach llama-server at {url}: "):
            asyncio.run(LlamaClient(HttpClient(url)).check_health())

    def test_a_slow_reply_times_out(self):
        def handler(request):
            time.sleep(1.5)
            return 200, _REPLY

        with self.assertRaisesRegex(ServerError, "^llama-server did not finish its reply within 0.3 s. Raise --timeout"):
            serve(handler, lambda client: client.complete("qwen", [], [], 16), timeout=0.3)

    def test_a_cancelled_request_stops_waiting_for_the_reply(self):
        def handler(request):
            time.sleep(3)
            return 200, _REPLY

        async def use(client):
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(client.complete("qwen", [], [], 16), 0.3)

        started = time.monotonic()
        serve(handler, use)
        # asyncio.run waits for the worker thread, so a quick return shows that the thread stopped reading.
        self.assertLess(time.monotonic() - started, 2)

    def test_localhost_reaches_a_server_that_listens_on_ipv4_only(self):
        with LocalServer(lambda request: (200, {"status": "ok"})) as server:
            client = HttpClient(f"http://localhost:{server.server.server_port}")
            started = time.monotonic()
            for _ in range(3):
                asyncio.run(client.request("GET", "/health"))
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(client.last_address[0], socket.AF_INET)

    def test_invalid_urls_are_rejected(self):
        for url in ("localhost:8080", "ftp://localhost", "http://localhost:port", "http://localhost:8080/?a=1"):
            with self.assertRaisesRegex(ValueError, "Invalid llama-server URL"):
                HttpClient(url)


if __name__ == "__main__":
    unittest.main()
