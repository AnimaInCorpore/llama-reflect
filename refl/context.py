"""Keeping conversations within the server's context: leaving out old thinking, shortening long output, and
standing a summary or one line per step for the older part of a conversation.

In a session that ran out of context at 98,398 tokens, the main branch's earlier thinking made up 163,824 of the
286,284 characters sent, about 55,000 tokens. Reflect sent every reasoning_content back, and the server's chat
template rendered all of it. Results of earlier steps are in the narration, the tool calls, and their results.
"""

import json

# Assistant messages, latest first, whose thinking goes back to the server. The latest thinking explains the
# pending tool calls; earlier steps show their conclusions in their narration and results.
KEPT_THINKING = 1
# Messages at the end of the conversation that shortening leaves as they are.
KEPT_RECENT = 12
# Strings in tool call arguments, and tool output, longer than this many characters are cut when shortened.
_LONG_ARGUMENT = 600
_LONG_OUTPUT = 1500
_HEAD = 400
_TAIL = 300
# The share of the room for the conversation at which the main branch is compacted: the model sums up the older
# steps, and the summary stands for them from then on.
COMPACT_SHARE = 0.8
# The share of that room that the latest steps may keep as they are when the main branch is compacted.
KEPT_SHARE = 0.15
# The older conversation that a fork still gets whole, in tokens. Beyond that it gets one line per older step.
FORK_HISTORY = 16_000
# About how many characters make a token. A session used about 3.1.
CHARS_PER_TOKEN = 3
# The header of the message that stands for the older steps of a compacted conversation.
SUMMARY_HEADER = "Summary of earlier work"
# An image costs about 870 tokens at 640 by 360, whatever the length of its data URL.
_IMAGE_CHARS = 3000
# The longest line for one step, and for what the user or Reflect said to the model.
_STEP_LINE = 200
_MESSAGE_LINE = 300


def without_old_thinking(messages, kept=KEPT_THINKING):
    """Leave out reasoning_content of all assistant messages but the latest `kept`."""
    result, seen = [], 0
    for message in reversed(messages):
        if message.get("role") == "assistant" and "reasoning_content" in message:
            seen += 1
            if seen > kept:
                message = {key: value for key, value in message.items() if key != "reasoning_content"}
        result.append(message)
    return list(reversed(result))


def _cut(text, head=_HEAD, tail=_TAIL):
    left = len(text) - head - tail
    return f"{text[:head]}\n[{left:,} characters left out to save context]\n{text[-tail:]}"


def _short_arguments(arguments):
    try:
        values = json.loads(arguments)
    except (TypeError, ValueError):
        return arguments
    if not isinstance(values, dict):
        return arguments
    changed = False
    for key, value in values.items():
        if isinstance(value, str) and len(value) > _LONG_ARGUMENT:
            values[key] = (f"{value[:_HEAD]}\n[{len(value) - _HEAD:,} more characters left out to save context. "
                           f"Read the file for its current text.]")
            changed = True
    return json.dumps(values, ensure_ascii=False) if changed else arguments


def _short_result(content):
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        return _cut(content) if isinstance(content, str) and len(content) > _LONG_OUTPUT else content
    if not isinstance(result, dict):
        return content
    changed = False
    if "image" in result:
        result.pop("image")
        result["output"] = (f"{result.get('output', '')}\n[The image is left out to save context. Use view_image "
                            f"to look at it again.]").strip()
        changed = True
    output = result.get("output")
    if isinstance(output, str) and len(output) > _LONG_OUTPUT:
        result["output"] = _cut(output)
        changed = True
    return json.dumps(result, ensure_ascii=False) if changed else content


def shorten(messages, count):
    """Shorten the messages before index `count`: cut long tool output and long tool call arguments, such as a
    file's content in write_file, and leave out images. The system prompt and user messages stay as they are.
    """
    shortened = []
    for index, message in enumerate(messages):
        if index < count:
            if message.get("role") == "tool":
                message = {**message, "content": _short_result(message.get("content"))}
            elif message.get("role") == "assistant" and message.get("tool_calls"):
                message = {**message, "tool_calls": [
                    {**call, "function": {**call["function"],
                                          "arguments": _short_arguments(call["function"].get("arguments"))}}
                    if isinstance(call.get("function"), dict) else call
                    for call in message["tool_calls"]]}
        shortened.append(message)
    return shortened


def characters(message):
    """About how much text a message sends, without old thinking, and with an image counted by its cost."""
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content or "", ensure_ascii=False)
    size = len(text)
    if message.get("role") == "tool" and '"image"' in text:
        try:
            result = json.loads(text)
        except ValueError:
            result = None
        if isinstance(result, dict) and isinstance(result.get("image"), str):
            size += _IMAGE_CHARS - len(result["image"])
    return size + sum(len(json.dumps(call.get("function"), ensure_ascii=False))
                      for call in message.get("tool_calls") or [])


def tail_start(messages, keep):
    """The index where the latest part of a conversation starts: the earliest assistant or user message from which
    at most `keep` characters follow, or else the latest one. Tool results stay with the calls they answer.
    None for a conversation without such a message after the system prompt.
    """
    total, start = 0, None
    for index in range(len(messages) - 1, 0, -1):
        total += characters(messages[index])
        if messages[index]["role"] == "tool":
            continue
        if start is not None and total > keep:
            break
        start = index
        if total > keep:
            break
    return start


def _line(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _outcome(content):
    """A tool result in a few words."""
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        result = None
    if not isinstance(result, dict):
        result = {"output": content}
    if "error" in result:
        return f"error: {result['error']}"
    lines = [line.strip() for line in str(result.get("output") or "").splitlines() if line.strip()]
    if result.get("exit_code") is not None:
        # A command's errors and totals come last.
        return f"exit {result['exit_code']}" + (f": {lines[-1]}" if lines else "")
    return f"{len(lines):,} lines" if len(lines) > 1 else lines[0] if lines else "no output"


def _steps(messages, describe):
    """(kind, text, result) of what happened in `messages`: a message to the model, the model's words, or a tool
    call, as `describe(function)` names it, with its result."""
    calls = {}
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role == "user" and isinstance(content, str):
            yield "user", content, None
        elif role == "assistant":
            if isinstance(content, str) and content.strip():
                yield "said", content.strip(), None
            for call in message.get("tool_calls") or []:
                calls[call.get("id")] = call.get("function")
        elif role == "tool":
            function = calls.get(message.get("tool_call_id"))
            yield "step", describe(function) if function else "tool call", content


def step_lines(messages, describe):
    """One line for each message to the model, the model's words, and each tool call with its result."""
    lines = []
    for kind, text, result in _steps(messages, describe):
        if kind == "step":
            lines.append(_line(f"- {text} -> {_outcome(result)}", _STEP_LINE))
        elif kind == "said":
            lines.append(_line(f"- you said: {text}", _STEP_LINE))
        else:
            lines.append(_line(f"- told to you: {text}", _MESSAGE_LINE))
    return lines


def latest(lines, limit):
    """The latest of `lines` within `limit` characters, with a note on how many earlier ones are left out."""
    total, start = 0, len(lines)
    while start and total + len(lines[start - 1]) < limit:
        start -= 1
        total += len(lines[start]) + 1
    note = [f"- ({start:,} earlier steps are in the diary only)"] if start else []
    return note + lines[start:]


def diary(messages, describe, plain):
    """The conversation as Markdown, for the model and its forks to search: what was said, and each tool call with
    its output as `plain(content)` gives it, the middle of a long one left out."""
    parts = []
    for kind, text, result in _steps(messages, describe):
        if kind == "step":
            output = str(plain(result))
            if len(output) > 4 * _LONG_OUTPUT:
                output = _cut(output, 3 * _LONG_OUTPUT, _LONG_OUTPUT)
            parts.append(f"### {text}\n\n{output}")
        elif kind == "said":
            parts.append(f"**Reflect:** {text}")
        else:
            parts.append(f"## To Reflect\n\n{text}")
    return "\n\n".join(parts)


def shorten_point(length, kept=KEPT_RECENT):
    """The index before which a conversation of `length` messages is shortened, keeping the latest `kept`."""
    return max(1, length - kept)
