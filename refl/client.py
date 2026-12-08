import re
from dataclasses import dataclass

from .transport import ReplyTimeout, TransportError


# Text that llama-server writes at the end of a thinking block that used up its budget.
THINKING_BUDGET_MESSAGE = "Thinking budget reached. I will act on the best plan so far."
# Basalt writes its own sentence there and ignores the one that a request names.
BUDGET_ENDINGS = (THINKING_BUDGET_MESSAGE, "I have thought about this long enough; time to give my answer.")

# Basalt's reply to a request that does not fit. Unlike llama-server, it counts max_tokens against the context.
_BASALT_CONTEXT_ERROR = re.compile(
    r"prompt \((\d+) tokens\) \+ max tokens \((\d+)\) exceeds the context \((\d+)\)")


class ServerError(RuntimeError):
    """An unavailable llama-server or an invalid completion response. `status` is the HTTP status of a refused
    request."""

    status = None


class TokenLimitError(ServerError):
    """A reply that was cut off before it was complete: at its output token limit, or, on llama-server, at the end
    of the slot's context. The server's token counts tell which."""

    def __init__(self, message, *, prompt_tokens=None, reply_tokens=None):
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.reply_tokens = reply_tokens


class ContextLimitError(ServerError):
    """A request that does not fit in the context of a llama-server slot."""

    def __init__(self, tokens, n_ctx, advice="", *, reply_tokens=None, filled=False):
        if filled:
            # llama-server accepted the request and cut its reply off at the end of the context.
            message = (f"The conversation takes {tokens:,} of the {n_ctx:,} tokens of context per slot, which "
                       f"leaves too little for the reply.")
        elif reply_tokens is None:
            message = (f"The request needs {tokens:,} tokens, but llama-server holds {n_ctx:,} tokens of context "
                       f"per slot.")
        else:
            message = (f"The request needs {tokens:,} tokens plus {reply_tokens:,} for the reply, but the server "
                       f"holds {n_ctx:,} tokens of context per slot. This server counts --max-tokens against the "
                       f"context, so a lower --max-tokens leaves more room for the conversation.")
        super().__init__(f"{message} {advice}".strip())
        self.tokens = tokens
        self.n_ctx = n_ctx
        # The reply tokens that the server counted against the context, or None if it counts the prompt only.
        self.reply_tokens = reply_tokens


@dataclass
class ServerProperties:
    """What /props reports about the server and its chat template. None means the server did not say."""

    context_size: int = None
    build: str = None
    # Reasoning effort values that the template renders distinctly, lowest first, and the values it raises an
    # error for.
    effort_levels: list = None
    rejected_efforts: list = None
    # Whether the server takes images, which needs a vision model and its --mmproj file.
    vision: bool = None


def _pieces(event):
    """The (kind, text) pieces of one streamed chat completion event."""
    for choice in event.get("choices") or []:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if not isinstance(delta, dict):
            continue
        for field, kind in (("reasoning_content", "thinking"), ("content", "writing")):
            if isinstance(delta.get(field), str) and delta[field]:
                yield kind, delta[field]
        for call in delta.get("tool_calls") or []:
            arguments = (call.get("function") or {}).get("arguments") if isinstance(call, dict) else None
            if isinstance(arguments, str) and arguments:
                yield "tool", arguments


def _assemble(events):
    """Join the events of a streamed reply into the response that the same request without streaming gets."""
    content, reasoning, calls, finish, usage, timings = [], [], {}, None, None, None
    for event in events:
        if not isinstance(event, dict):
            continue
        usage = event.get("usage") or usage
        timings = event.get("timings") or timings
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            if isinstance(delta.get("reasoning_content"), str):
                reasoning.append(delta["reasoning_content"])
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part.get("index", len(calls)),
                                        {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.get("id") or call["id"]
                function = part.get("function") or {}
                call["function"]["name"] += function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
    message = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    data = {"choices": [{"message": message, "finish_reason": finish}]}
    if usage is not None:
        data["usage"] = usage
    if timings is not None:
        data["timings"] = timings
    return data


def _strings(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else None


def _refusal(detail, what, fallback="", status=None):
    """The error for a server's "error" object: a context error if it names the tokens, else `what` and its message."""
    if isinstance(detail, dict):
        tokens, n_ctx = detail.get("n_prompt_tokens"), detail.get("n_ctx")
        if detail.get("type") == "exceed_context_size_error" and isinstance(tokens, int) and isinstance(n_ctx, int):
            return ContextLimitError(tokens, n_ctx)
        detail = detail.get("message")
        match = _BASALT_CONTEXT_ERROR.search(detail) if isinstance(detail, str) else None
        if match:
            tokens, reply_tokens, n_ctx = map(int, match.groups())
            return ContextLimitError(tokens, n_ctx, reply_tokens=reply_tokens)
    error = ServerError(f"{what}: {detail or fallback}")
    error.status = status
    return error


def _streamed(events, path):
    """The response of a streamed reply, or the error that ended it.

    Once a reply streams, its status is 200, so llama-server and Basalt report a failure as an event with an
    "error" object, such as a tool call that the server could not parse. Read as an ordinary event, it carried
    no text, and the half-finished reply before it was taken for the whole one. A stream that ends without a
    finish reason was cut off the same way, by a server that went away.
    """
    for event in events:
        if isinstance(event, dict) and event.get("error") is not None:
            raise _refusal(event["error"], f"{path} failed while its reply streamed", "no reason given")
    data = _assemble(events)
    if data["choices"][0]["finish_reason"] is None:
        raise ServerError(f"{path} ended its streamed reply before the reply was complete")
    return data


class LlamaClient:
    def __init__(self, http):
        self.http = http

    async def _request(self, method, path, **kwargs):
        try:
            response = await self.http.request(method, path, **kwargs)
        except ReplyTimeout as error:
            raise ServerError(f"llama-server did not finish its reply within {error.seconds} s. Raise --timeout, "
                              f"or lower --max-tokens.") from error
        except TransportError as error:
            raise ServerError(f"Could not reach llama-server at {self.http.base_url}: {error}") from error
        if response.events is not None:
            return _streamed(response.events, path)
        try:
            data = response.json()
        except ValueError:
            data = None
        if not response.is_success:
            raise _refusal(data.get("error") if isinstance(data, dict) else None,
                           f"{path} returned HTTP {response.status}", response.reason, response.status)
        return data

    async def check_health(self):
        data = await self._request("GET", "/health", timeout=5)
        if not isinstance(data, dict) or data.get("status") != "ok":
            raise ServerError("Unexpected /health response. Check the llama-server URL.")

    async def models(self):
        """The model IDs that /v1/models lists, in its order. A router lists each model it serves."""
        data = await self._request("GET", "/v1/models", timeout=5)
        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise ServerError("Unexpected /v1/models response")
        return [entry.get("id") if isinstance(entry, dict) else None for entry in entries]

    async def default_model(self):
        try:
            model = (await self.models())[0]
        except IndexError as error:
            raise ServerError("No model found at /v1/models. Load a GGUF or pass --model.") from error
        if not isinstance(model, str) or not model:
            raise ServerError("Invalid model ID at /v1/models. Pass --model to select a model.")
        return model

    async def properties(self, model):
        """Return the context size per slot, the build, and the template's reasoning effort levels."""
        # A router serves several models and answers for one of them only when the request names it.
        data = await self._request("GET", "/props", params={"model": model}, timeout=5)
        if not isinstance(data, dict):
            raise ServerError("Unexpected /props response")
        settings = data.get("default_generation_settings")
        n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
        build = data.get("build_info")
        caps = data.get("chat_template_caps")
        caps = caps if isinstance(caps, dict) else {}
        modalities = data.get("modalities")
        modalities = modalities if isinstance(modalities, dict) else {}
        return ServerProperties(
            context_size=n_ctx if isinstance(n_ctx, int) and n_ctx > 0 else None,
            build=build if isinstance(build, str) and build else None,
            effort_levels=_strings(caps.get("reasoning_effort_levels")),
            rejected_efforts=_strings(caps.get("reasoning_effort_rejected")),
            vision=vision if isinstance(vision := modalities.get("vision"), bool) else None,
        )

    async def slots(self, model=None):
        slots = await self.slot_stats(model)
        if not isinstance(slots, list) or not all(
            isinstance(slot, dict) and isinstance(slot.get("is_processing"), bool) for slot in slots
        ):
            raise ServerError("Unexpected /slots response")
        return len(slots), sum(slot["is_processing"] for slot in slots)

    async def slot_stats(self, model=None):
        """What /slots reports about each slot, such as whether it is busy and the tokens it generated."""
        slots = await self._request("GET", "/slots", params={"model": model} if model else None, timeout=5)
        if not isinstance(slots, list):
            raise ServerError("Unexpected /slots response")
        return slots

    async def apply_template(self, messages, tools, *, model=None, template_kwargs=None, reasoning_effort=None):
        """Render messages with the server's chat template without running the model."""
        payload = {"messages": messages, "tools": tools}
        if model is not None:
            payload["model"] = model
        if template_kwargs is not None:
            payload["chat_template_kwargs"] = template_kwargs
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        data = await self._request("POST", "/apply-template", json=payload, timeout=30)
        prompt = data.get("prompt") if isinstance(data, dict) else None
        if not isinstance(prompt, str):
            raise ServerError("Unexpected /apply-template response")
        return prompt

    async def has_thinking_switch(self, model):
        """Whether the chat template renders thinking switched off unlike switched on, or None if that is unknown.

        The server reads `enable_thinking` for /apply-template as it does for a completion, so no model request is
        needed. Both values are named, because the server's own default can be either.
        """
        messages = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hi."}]
        try:
            on, off = [await self.apply_template(messages, [], model=model,
                                                 template_kwargs={"enable_thinking": enabled})
                       for enabled in (True, False)]
        except ServerError:
            return None
        return on != off

    async def rejected_effort(self, model, effort):
        """The server's reason if it refuses every request with this reasoning effort, or None if it takes it or
        cannot say.

        Basalt lists no levels in /props and answers a level it does not know with HTTP 400, so a mistyped one
        would fail each request that names it.
        """
        messages = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hi."}]
        try:
            await self.apply_template(messages, [], model=model, reasoning_effort=effort)
        except ServerError as error:
            if error.status != 400:
                return None
            # The same request without the level must work, or the level is not what the server refused.
            try:
                await self.apply_template(messages, [], model=model)
            except ServerError:
                return None
            return str(error)
        return None

    async def complete(self, model, messages, tools, max_tokens, *, response_format=None, temperature=0.0,
                       thinking=True, tool_choice=None, thinking_budget=None, reasoning_effort=None, session=None,
                       on_text=None, on_usage=None):
        """Return the assistant message and the tokens the request used in the context, or None for those.

        With `on_text`, the reply streams, and each piece goes to on_text(kind, text) as it arrives: kind is
        thinking, writing, or tool. The returned message is the same as without streaming. on_usage(usage, timings)
        gets the server's token counts and speeds of a reply, also of one cut off at its token limit.
        """
        payload = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if not thinking or thinking_budget == 0:
            # Chat templates with a thinking mode, such as Qwen3's, read this flag. Others ignore it. A budget of 0
            # needs it too, because Basalt reads a budget of 0 as no limit.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if thinking:
            if thinking_budget is not None:
                # The server ends the thinking block after this many tokens, so the reply still has room for an
                # answer. -1 is sent too: without the field, a server applies its own configured budget. Builds
                # without this feature ignore both fields.
                payload["reasoning_budget_tokens"] = thinking_budget
                if thinking_budget > 0:
                    payload["reasoning_budget_message"] = f"\n\n{THINKING_BUDGET_MESSAGE}\n"
            if reasoning_effort is not None and thinking_budget != 0:
                # The server passes the level to chat templates that read it, such as Qwen3.8's.
                payload["reasoning_effort"] = reasoning_effort
        # Servers such as Basalt keep a conversation on one slot by this header, so its cached context is reused.
        # llama-server ignores it and picks the slot whose cache matches the prompt best.
        headers = {"x-session-id": session} if session else None
        def relay(event):
            for kind, text in _pieces(event):
                on_text(kind, text)

        if on_text is not None:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        data = await self._request("POST", "/v1/chat/completions", json=payload, headers=headers,
                                   on_event=relay if on_text is not None else None)
        if on_usage is not None and isinstance(data, dict):
            usage, timings = data.get("usage"), data.get("timings")
            on_usage(usage if isinstance(usage, dict) else {}, timings if isinstance(timings, dict) else {})
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ServerError("Invalid chat completion response") from error
        if choice.get("finish_reason") == "length":
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            counts = [usage.get(key) for key in ("prompt_tokens", "completion_tokens")]
            prompt, reply = [count if isinstance(count, int) else None for count in counts]
            raise TokenLimitError("Completion reached its token limit. Increase --max-tokens.",
                                  prompt_tokens=prompt, reply_tokens=reply)
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ServerError("Expected an assistant message in the chat completion")
        usage = data.get("usage")
        tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
        return message, (tokens if isinstance(tokens, int) and tokens > 0 else None)
