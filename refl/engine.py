import asyncio
import json
import re
import time
from pathlib import PurePosixPath

from .challenge import ANSWER_PROMPT, CHALLENGE_PROMPT, CRITICS, EDIT_TOOLS
from .challenge import REQUESTS as CHALLENGE_REQUESTS
from .challenge import SIMPLIFIER, SIMPLIFY_ANSWER_PROMPT, SIMPLIFY_PROMPT
from .challenge import answer_schema, format_objection, format_simplification, objection_of, simplification_of
from .challenge import SMALL_EDIT_CHARS, SMALL_EDIT_LINES, simplification_claim, simplify_schema, small_edit
from .client import THINKING_BUDGET_MESSAGE, ContextLimitError, ServerError, TokenLimitError
from . import lessons
from .context import CHARS_PER_TOKEN, COMPACT_SHARE, FORK_HISTORY, KEPT_SHARE, SUMMARY_HEADER
from .context import characters, diary, latest, shorten, shorten_point, step_lines, tail_start, without_old_thinking
from .reflection import BREVITY_RULE, FACTS_RULE, GOAL_RULE, HONESTY_RULE, MANUAL, MAX_FACTS, REFLECTION_PROMPT
from .reflection import BOOKWORM, MENTOR, MENTOR_FOCUS, MENTOR_REQUESTS, Role, StallDetector
from .web import FETCH_TOOL, fetch_page, saved_sources
from .githistory import HISTORY_NAMES, HISTORY_TOOLS, History
from .reflection import WISE_GUY, WISE_GUY_FOCUS
from .moderator import CHECK_PROMPT, CHECK_SCHEMA, CHOICE_PROMPT, MODERATOR_PROMPT, RULING_PROMPT
from .moderator import case, choice_schema, ruling_schema, rulings_of
from .reflection import REQUESTS as REFLECTION_REQUESTS
from .style import CHAT_MARK
from .tools import TOOLS
from .tree import ensure_git_ignored



def _short(text, limit=60):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


# Hidden folders that hold project configuration rather than scratch files.
_PROJECT_FOLDERS = {".github", ".gitlab", ".circleci", ".devcontainer", ".vscode", ".husky", ".config", ".cargo"}


def _scratch(path):
    """Whether `path` lies in a hidden folder that holds scratch files or Reflect's own notes, such as .refl/.

    In a real session, a test harness in .tmpcheck/ got a full plan check, and nothing held up.
    """
    parts = PurePosixPath(path.replace("\\", "/")).parts
    return len(parts) > 1 and parts[0].startswith(".") and parts[0] not in _PROJECT_FOLDERS


def _without_images(messages, main):
    """Leave out the images of the main branch's view_image results, of the messages where `main` is true.

    A fork judges the plan or a claim and does not need the pixels. In a real session, every critic and verifier
    request carried a 600 KB screenshot. The fork can look at the image itself with view_image.
    """
    stripped = []
    for message, on_main in zip(messages, main):
        if on_main and message["role"] == "tool" and tool_image(message.get("content")):
            result = json.loads(message["content"])
            result.pop("image")
            result["output"] = (f"{result.get('output', '')}\n[The image went to the main branch. Use view_image to "
                                f"look at it yourself.]").strip()
            message = {**message, "content": json.dumps(result, ensure_ascii=False)}
        stripped.append(message)
    return stripped


def _elapsed(start):
    seconds = round(time.monotonic() - start)
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60} s"


# Where the answer that ended the latest turn is kept, in the session folder, which Git ignores.
_LAST_REPORT = "last-report.md"

_PROMPT_START = (
    "You are Reflect, a coding agent working in the current workspace. "
    "Use the provided tools to carry out the user's request. Use workspace-relative paths. "
    "Talk to the user while you work: before each group of tool calls, tell the user in one or two short "
    "sentences what you are about to do and why, and say briefly what you found when a result matters. "
    "Read a file before editing it and check the result of each tool call. "
    "If a tool returns an error or a nonzero exit code, use that information to recover. "
)
_VERIFICATION_INSTRUCTION = (
    "On the main branch, before acting on an unchecked assumption about a file, API, or config key, "
    "emit <verify>specific claim</verify> and wait for the verification verdict. "
)
_PROMPT_END = (
    "Prefer existing tools for mechanical work. "
    "On the main branch, after confirming a reusable command or workflow, write or update a short Markdown "
    "skill under .refl/skills/ with when to use it and the command that worked. "
    "When the task is complete, give a brief final answer."
)
SYSTEM_PROMPT = _PROMPT_START + _VERIFICATION_INSTRUCTION + _PROMPT_END
_NO_VERIFY_PROMPT = _PROMPT_START + _PROMPT_END

_VERIFY_TAG = re.compile(r"<verify>(.*?)</verify>", re.DOTALL | re.IGNORECASE)
_READ_ONLY_NAMES = {"read_file", "grep_search", "view_image"}
_READ_ONLY_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] in _READ_ONLY_NAMES]
_MENTOR_ROLE = Role(MENTOR, "mentor", MENTOR_FOCUS, tools=True, brief=False)
_WISE_GUY_ROLE = Role(WISE_GUY, "mentor", WISE_GUY_FOCUS, tools=True, brief=False)
_WISE_GUY_PROMPT = (
    "You are a read-only mentor helping a coding task that stalled. Find how the project, or its sibling, solved "
    "a problem like this before: start with a search_history call, and open the most promising commit with "
    "show_commit. Give one concrete next action that the past solution supports, the commits behind it, and a "
    "check the main branch can run to see progress. " + GOAL_RULE + " " + HONESTY_RULE
)
_MENTOR_PROMPT = (
    "You are a read-only mentor helping a coding task that stalled. Find the outside knowledge the stalled step "
    "lacks: start with a fetch_url call for the page most likely to hold it, and read further in the saved copy "
    "with read_file if you need to. Give one concrete next action that the knowledge supports, the quotes "
    "behind it, and a check the main branch can run to see progress. " + FACTS_RULE + " " + GOAL_RULE + " "
    + HONESTY_RULE
)
# The mentors' extra tools and evidence prompt. A mentor gets two evidence requests instead of one, so it can read
# further in what it found.
_OUTSIDE = {MENTOR: ([FETCH_TOOL], _MENTOR_PROMPT), WISE_GUY: (HISTORY_TOOLS, _WISE_GUY_PROMPT)}
_BASH_TOOLS =[tool for tool in TOOLS if tool["function"]["name"] == "bash"]
# Requests of the turn that a reflection needs: the decision, one step on it, and a final check. The reviewers
# and their verifiers have a budget of their own.
_ACT_ON_REFLECTION = 3
_ENGINE_PROMPTS = ("Verification results", "Reflection results", "Plan challenge", "Not followed yet",
                   "For the user", "Run the smoke check now.", "Carry out the moderator's plan now", "Carry out the revised plan now", "Your last reply reached the limit",
                   "This is the final request", "The request limit of this turn is reached", "Budget:",
                   SUMMARY_HEADER)
# The main branch's tool for what the user teaches it, which later sessions get with their prompts.
_REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember",
        "description": ("Keep one lesson for later sessions in this workspace. Use it when the user corrects an "
                        "assumption of yours, points out a mistake or an issue you missed, or says how they want "
                        "things done. Write it as a short general instruction with its reason, not as a report of "
                        "this task."),
        "parameters": {"type": "object", "properties": {"lesson": {"type": "string"}}, "required": ["lesson"],
                       "additionalProperties": False},
    },
}
_REMEMBER_RULE = (
    "When the user corrects an assumption of yours, points out a mistake or an issue you missed, or says how they "
    "want things done, call remember with the lesson before you go on."
)
# Asks the model to sum up the older steps, which the summary then stands for.
_COMPACT_PROMPT = (
    "Reflect is about to compact this conversation to save context: the steps before the latest ones will be "
    "replaced by what you write now, so write it for yourself. Do not call tools. Under these headings, briefly "
    "and concretely: Goal; Corrections and wishes of the user; Done, with the paths of the files you changed; "
    "Learned, the facts you checked, with file and line; Failed, what did not work and why; Next. Keep the exact "
    "names, paths, commands, and error messages that you will need, and stay under 600 words."
)
# The thinking tokens for a summary, the characters that the latest steps keep when the context size is unknown,
# the least that is worth summing up, the lines that stand for it without a summary, and the longest request
# that a summary quotes whole.
_COMPACT_THINKING = 2048
_KEPT_CHARS = 24_000
_WORTH_COMPACTING = 2000
_FALLBACK_CHARS = 8000
_QUOTED_REQUEST = 4000
# A note to the main branch when few requests of the turn remain. In a history benchmark run, the model passed the
# tests at request 24 of 40, then documented, reread files, and started on a similar problem nobody had asked
# about, and the turn ended at the limit without an answer. The model never saw how many requests it had left.
_BUDGET_NOTE_AT = 5
_BUDGET_NOTE = (
    "Budget: {left} requests are left in this turn, including the one for your answer. Finish what the user's "
    "request asks for, skip anything it does not ask for, combine edits where you can, and end with your answer. "
    "Do not start new investigations."
)
# One request beyond the limit, so that a turn that ran out of requests still says where the task stands.
_LIMIT_REPORT_PROMPT = (
    "The request limit of this turn is reached, and no tools remain. Report where the task stands: what is done, "
    "what you found, what is still open, and the next step. The user can continue the task from your report."
)
# The last request after a reflection in a task that changed no file, such as a question.
_FINAL_ANSWER_PROMPT = (
    "This is the final request, and no tools remain. Answer the task now from what you found so far, and say "
    "what is still open."
)
# Sent once per task when a main-branch reply is cut off at --max-tokens. The cut-off reply is discarded.
_CUT_OFF_PROMPT = (
    "Your last reply reached the limit of {limit:,} output tokens before it was complete, so it was discarded. "
    "Think more briefly before you act, and split a large file into several smaller writes."
)
_PROJECT_WRITE_RULE = (
    "Preserve existing AGENTS.md, AGENTS.override.md, CLAUDE.md, CLAUDE.local.md, .mcp.json, and configuration "
    "under .agents/, .claude/, .codex/, and .pi/ when using tools, including Bash. Project skill files can be "
    "updated when relevant."
)
# Every role gets this rule, so that no reviewer or critic proposes what the main branch may not do.
_DEPENDENCY_RULE = (
    "Solve the task with the tools and libraries that are already available in the workspace and on this system. "
    "Do not install packages or add dependencies. If the task needs a publicly trusted tool or library that is "
    "missing, stop and ask the user for it in your answer before trying it."
)
_VERDICT_LABELS = {"supported": "VERIFIED", "contradicted": "FALSE ASSUMPTION", "insufficient": "UNVERIFIED"}
_VERDICT_SCHEMA = {
    "type": "json_object",
    "schema": {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "status": {"type": "string", "enum": list(_VERDICT_LABELS)},
        },
        "required": ["reason", "status"],
        "additionalProperties": False,
    },
}
_VERIFY_PROMPT = (
    "You are Reflect's read-only verifier. Earlier messages provide context. Check only the latest claim. "
    "Start with a tool call to read_file for a named file or grep_search for a narrow search. "
    "Your tool results will be used to decide the verdict."
)
_EVIDENCE_PROMPT = (
    "Compare the exact claim with the supplied workspace evidence. In reason, say in one or two sentences what "
    "the source shows and whether it agrees with the claim, citing the file and line if available. Set status to "
    "supported if the evidence confirms the claim, contradicted if it disproves the claim, or insufficient if it "
    "does neither."
)
# Facts of a reviewer's idea are judged one by one. In one session, a verifier judged three facts as one claim and
# rejected an idea that named the real bug, because another fact gave a wrong line for one statement.
_FACTS_EVIDENCE_PROMPT = (
    "Compare each numbered fact with the supplied workspace evidence, on its own and in order. For each, in "
    "reason, say in one sentence what the source shows, citing the file and line. Set status to supported if the "
    "evidence confirms that fact, contradicted if it disproves it, or insufficient if it does neither. Answer as "
    '{"verdicts": [{"reason": "...", "status": "supported"}, ...]} with one entry per fact, in order.'
)


def _fact_verdicts(content, count):
    """The (status, reason) of each fact in a verifier's answer, in order.

    Basalt does not enforce the response schema, and in a benchmark run every answer came in a shape of the
    model's own: {"facts": [{"fact": 1, ...}]}, {"facts": [{"id": 1, ...}]}, or {"1": {...}, "2": {...}}. Each
    was read as invalid, so no reflection idea could pass. These shapes are read now, and others raise ValueError.
    """
    data = json.loads(content or "")
    items = data if isinstance(data, list) else None
    if isinstance(data, dict):
        listed = next((data[key] for key in ("verdicts", "facts", "results") if isinstance(data.get(key), list)), None)
        numbered = {key: value for key, value in data.items() if str(key).strip().isdigit() and isinstance(value, dict)}
        if listed is not None:
            items = listed
        elif numbered:
            items = [numbered[key] for key in sorted(numbered, key=lambda key: int(str(key).strip()))]
        elif "status" in data and count == 1:
            items = [data]
    if not isinstance(items, list) or len(items) != count or not all(isinstance(item, dict) for item in items):
        raise ValueError("one verdict per fact")
    numbers = [next((item[key] for key in ("fact", "id", "number") if key in item), None) for item in items]
    if sorted(map(str, numbers)) == [str(number) for number in range(1, count + 1)]:
        items = [items[[str(number) for number in numbers].index(str(index))] for index in range(1, count + 1)]
    verdicts = []
    for item in items:
        status, reason = item.get("status"), item.get("reason")
        if status not in _VERDICT_LABELS or not isinstance(reason, str):
            raise ValueError("a verdict without a known status and a reason")
        verdicts.append((status, reason))
    return verdicts


def _facts_verdict_schema(count):
    return {
        "type": "json_object",
        "schema": {
            "type": "object",
            "properties": {"verdicts": {"type": "array", "items": _VERDICT_SCHEMA["schema"],
                                        "minItems": count, "maxItems": count}},
            "required": ["verdicts"],
            "additionalProperties": False,
        },
    }
_PROPOSAL_PROMPT = (
    "You are a read-only reviewer helping a coding task that stalled. Answer in your role. In proposal, give "
    "one concrete next action that does not contradict the task's stated requirements, or leave it empty if the "
    "evidence supports none. In facts, list up to three facts in the workspace as it is now that the proposal "
    "rests on, most important first, each one line with file and line. A verifier checks each on its own. In basis, give the reasoning, known technique, or analogy that connects those "
    "facts to the proposal. In cost, say what trying it takes. In fails_if, give the result that would show it "
    "did not work. " + BREVITY_RULE + " " + FACTS_RULE + " " + GOAL_RULE + " " + HONESTY_RULE
)
_FIELD_LABELS = {"abstraction": "Abstract form", "facts": "Facts", "basis": "Basis", "cost": "Cost",
                 "fails_if": "Fails if"}
_AFTER_REFLECTION = (
    "A verifier confirmed the facts behind each idea in this workspace. Start with the idea that explains the "
    "most of what you observed, run its check, and act on what it shows. Do not go back to the edits or "
    "commands you repeated before this reflection. For a localized fix, read only the lines you need "
    "and make a targeted edit. Preserve unrelated code and keep the final request for rerunning the check that "
    "showed the problem."
)
# Without a proven idea, the note must not claim one. In one session, it said a verifier had confirmed the facts
# behind each idea right after saying that no idea had any.
_NOTHING_PROVEN = (
    "Take the observed stall itself as the finding. Run a check that shows its cause before you change more, and "
    "do not go back to the edits or commands you repeated before this reflection."
)
_CARRY_OUT = "Carry out the moderator's plan now, starting with its first step."
_FOLLOW_REQUEST = (
    "Revise your plan so that it follows each of these findings and still serves the user's request. Then give "
    "the first step of the revised plan. Do not call tools in this reply."
)
_NOT_FOLLOWED_REQUEST = (
    "The moderator found that your revised plan does not follow its rulings yet: {reason} Revise the plan so "
    "that it does and still serves the user's request. Then give the first step. Do not call tools in this reply."
)
# When a confirmed fact conflicts with the request as stated, or the plan cannot follow the rulings, the user
# decides how the request is meant.
_ASK_USER_REQUEST = (
    "Do not make the change. Write a short message to the user instead. Say what you were about to do and the "
    "confirmed fact that stands against it. Then ask one or two precise questions about how the user wants the "
    "request specified, with the options you see. Do not call tools in this reply."
)
_AFTER_CHALLENGE = "Carry out the revised plan now. Reissue the deferred calls that are still needed."


def _proposal_schema(fields):
    properties = {field: {"type": "string"} for field in fields}
    if "facts" in properties:
        properties["facts"] = {"type": "array", "items": {"type": "string"}, "maxItems": MAX_FACTS}
    return {
        "type": "json_object",
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(fields),
            "additionalProperties": False,
        },
    }


def _facts_of(answer):
    """The facts of a reviewer's answer as a list of at most MAX_FACTS lines. A single string is one fact."""
    facts = answer.get("facts") if isinstance(answer, dict) else None
    facts = facts if isinstance(facts, list) else [facts]
    lines = [" ".join(str(fact or "").split()) for fact in facts]
    return [line[:300] for line in lines
            if line.strip(" .").lower() not in ("", "none", "unverified", "unknown")][:MAX_FACTS]


def _format_proposal(answer):
    """Turn a structured reviewer answer into one line for the main branch."""
    parts = [" ".join(answer["proposal"].split())]
    for field, label in _FIELD_LABELS.items():
        value = answer.get(field, "")
        value = " ".join(("; ".join(map(str, value)) if isinstance(value, list) else str(value)).split())
        if value:
            parts.append(f"{label}: {value}")
    return " ".join(part if part.endswith((".", "?", "!")) else part + "." for part in parts)


# auto leaves thinking to the chat template, off disables it for every request, and main keeps it
# only for main-branch requests.
THINKING_MODES = ("auto", "off", "main")
# The default thinking budget of a fork request. Critics and verifiers averaged about 1,000 tokens of thinking.
FORK_THINKING_BUDGET = 4096


def default_thinking_budget(max_tokens):
    """Give half of the output limit to thinking, so the answer keeps the other half.

    An answer can be long: writing a 5 KB SVG file took a 27B model about 2,600 tokens.
    """
    return max_tokens // 2


class TurnLimitError(RuntimeError):
    """The turn used all of its allotted model requests. `report` holds the model's account of where the task
    stands, from one more request without tools, when that request succeeded."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def _call_summary(function):
    """Describe a tool call for the terminal and the strategy log, such as `bash pytest -x`."""
    name = function["name"]
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        args = None
    parts = [name]
    if isinstance(args, dict):
        if name == "grep_search":
            parts += [json.dumps(args.get("pattern", ""), ensure_ascii=False), str(args.get("path", ""))]
        else:
            parts.append(str(args.get("command") or args.get("path") or args.get("url") or args.get("lesson")
                             or ""))
    text = " ".join(" ".join(parts).split())
    return text if len(text) <= 200 else text[:197] + "..."


def _excerpt(value, limit):
    # Keep quotes and backslashes as they are, so a model that copies the text gets the file's characters.
    text = str(value or "").replace("\r", "\\r").replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _action(function):
    """Describe a main-branch call for a reviewer summary, including what a write or edit changed."""
    summary = _call_summary(function)
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        return summary
    if not isinstance(args, dict):
        return summary
    if function["name"] == "write_file":
        return f"{summary} (content: {_excerpt(args.get('content'), 300)})"
    if function["name"] == "edit_file":
        return (f"{summary} (replaced \"{_excerpt(args.get('old_text'), 120)}\" "
                f"with \"{_excerpt(args.get('new_text'), 180)}\")")
    return summary


def _tool_calls(message):
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise ServerError("Invalid tool_calls in the assistant message")
    ids = set()
    for call in calls:
        try:
            call_id = call["id"]
            function = call["function"]
            valid = (call["type"] == "function" and isinstance(call_id, str) and call_id
                     and isinstance(function["name"], str) and isinstance(function["arguments"], str))
        except (KeyError, TypeError) as error:
            raise ServerError("Invalid function call in the assistant message") from error
        if not valid or call_id in ids:
            raise ServerError("Invalid or duplicate function call in the assistant message")
        ids.add(call_id)
    return calls


def tool_text(content):
    """Show a stored JSON tool result to the model as plain text.

    Sessions keep tool results as JSON. In a JSON string, file contents appear with escapes such as \\" and \\n,
    and models copy those escapes into edits that then do not match the file.
    """
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(result, dict) or not result or not set(result) <= {"output", "error", "exit_code", "changed",
                                                                          "image"}:
        return content
    lines = []
    if "error" in result:
        lines.append(f"Error: {result['error']}")
    if "exit_code" in result:
        lines.append(f"Exit code: {result['exit_code']}")
    if "output" in result:
        lines.append(str(result["output"]))
    return "\n".join(lines)


def tool_image(content):
    """Return the data URL of the image in a stored view_image result, or None."""
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        return None
    image = result.get("image") if isinstance(result, dict) else None
    return image if isinstance(image, str) and image.startswith("data:image/") else None


def attach_images(messages, vision):
    """Show each tool result as text, and the images from view_image in a user message after the results.

    Every chat template with image input accepts images in a user message, while not every one renders them in
    a tool result. Without image input, a note replaces the images.
    """
    converted, images = [], []

    def flush():
        if not images:
            return
        if not vision:
            converted.append({"role": "user", "content": "The server has no image input, so the images from "
                                                          "view_image are not shown."})
        else:
            caption = ("The image from the view_image call above." if len(images) == 1 else
                       f"The {len(images)} images from the view_image calls above, in order.")
            converted.append({"role": "user", "content": [
                {"type": "text", "text": caption},
                *({"type": "image_url", "image_url": {"url": image}} for image in images),
            ]})
        images.clear()

    for message in messages:
        if message["role"] == "tool":
            content = message.get("content")
            converted.append({**message, "content": tool_text(content)})
            if image := tool_image(content):
                images.append(image)
            continue
        flush()
        converted.append(message)
    flush()
    return converted


def split_text_and_calls(messages):
    """Send an assistant's text and its tool calls as two consecutive assistant messages."""
    split = []
    for message in messages:
        if message["role"] == "assistant" and message.get("tool_calls") and str(message.get("content") or "").strip():
            split.append({key: value for key, value in message.items() if key != "tool_calls"})
            split.append({"role": "assistant", "content": None, "tool_calls": message["tool_calls"]})
        else:
            split.append(message)
    return split


# Some chat templates, such as Gemma 4's, render an assistant's text after the results of its tool calls and then
# close the turn. The model then sees its plan after the result and repeats the call. Rendering this probe through
# /apply-template shows whether the server's template does that.
_PROBE_TEXT = "reflect-probe-text"
_PROBE_RESULT = "reflect-probe-result"
_TEMPLATE_PROBE = [
    {"role": "user", "content": "Read probe.txt."},
    {"role": "assistant", "content": _PROBE_TEXT, "tool_calls": [{
        "id": "probe", "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "probe.txt"})},
    }]},
    {"role": "tool", "tool_call_id": "probe", "content": _PROBE_RESULT},
]


# Shares of the server's context at which the main conversation triggers a warning.
_CONTEXT_WARNINGS = (0.75, 0.9)
# The smallest reply that a request gets before older messages are shortened, unless --max-tokens is smaller,
# and the tokens left free when a reply is fitted to the context.
_MIN_REPLY = 4096
_CONTEXT_MARGIN = 16


def _is_request(message):
    """Whether `message` is a request of the user's, rather than one that Reflect added."""
    content = message.get("content")
    return message["role"] == "user" and isinstance(content, str) and not content.startswith(_ENGINE_PROMPTS)


def _requests(messages, heading="The user asked, in order:"):
    """The user's requests among `messages`, in their own words, as a part of a summary, or ""."""
    quoted = []
    for number, message in enumerate((message for message in messages if _is_request(message)), 1):
        text = message["content"]
        if len(text) > _QUOTED_REQUEST:
            text = f"{text[:_QUOTED_REQUEST]}\n[The rest of this request is cut. The diary has all of it.]"
        quoted.append(f"{number}. {text}")
    return "\n".join([heading, *quoted]) if quoted else ""


def _changed_files(messages):
    """The paths that write_file and edit_file changed in `messages`."""
    calls, paths = {}, []
    for message in messages:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]
        function = calls.get(message.get("tool_call_id")) if message["role"] == "tool" else None
        if function and function["name"] in EDIT_TOOLS:
            try:
                if json.loads(message["content"]).get("changed"):
                    paths.append(str(json.loads(function["arguments"])["path"]))
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
    return list(dict.fromkeys(paths))


def _both(first, second):
    """One on_text for those of two listeners that exist, or None without any."""
    if not (first and second):
        return first or second

    def on_text(kind, text):
        first(kind, text)
        second(kind, text)

    return on_text


class Engine:
    def __init__(self, server, model, workspace, tree, max_turns, max_tokens, on_tool, *, forks=True,
                 verification=True, thinking="auto", thinking_budget=None, fork_effort=None, context_size=None,
                 vision=False, challenge=False, on_progress=None, fork_thinking_budget=None, mentor=False,
                 fetcher=None, wise_guy=False, sibling=None, fork_model=None, fork_vision=None, max_requests=80, watch=None,
                 compact=True, fork_history=FORK_HISTORY, fork_context_size=None, learn=True):
        self.server = server
        self.model = model
        # The model of critics, verifiers, reviewers, and the moderator, and whether it takes image input. A second
        # model can see what the main one misses, and on a router, the main model keeps its cached conversation.
        self.fork_model = fork_model or model
        self.fork_vision = vision if fork_vision is None else fork_vision
        self.workspace = workspace
        self.tree = tree
        self.stalls = StallDetector(tree.reflection)
        self.max_turns = max_turns
        self.requests_left = None
        self.max_requests = max_requests
        self.total_requests_left = None
        self.max_tokens = max_tokens
        self.on_tool = on_tool
        self.forks = forks
        self.verification = forks and verification
        # Whether critics challenge the plan before the first file change of a task, and whether they did.
        self.challenge = forks and challenge
        # Whether a mentor joins each reflection, and how it fetches a page: fetcher(root, url) returns a result.
        self.mentor = forks and mentor
        self.fetcher = fetcher or fetch_page
        # Whether the Wise guy joins each reflection, and the histories it and its verifier search.
        self.wise_guy = forks and (wise_guy or sibling is not None)
        self.history = History(workspace.root, sibling)
        self.challenged = False
        # Requests left in the running plan challenge or reflection batch, which has a budget of its own, and
        # its name for the message when the budget runs out. None outside one.
        self.batch_left = None
        self.batch_name = None
        if thinking not in THINKING_MODES:
            raise ValueError(f"Unknown thinking mode {thinking!r}")
        self.thinking = thinking
        # Thinking tokens per request before the server ends the thinking block. -1 sets no limit.
        if thinking_budget is None:
            thinking_budget = default_thinking_budget(max_tokens)
        self.thinking_budget = thinking_budget if thinking_budget >= 0 else None
        # Thinking tokens per fork request: critics, verifiers, reviewers, and the moderator answer one narrow
        # question. In one session, a verdict on a single claim thought about 9,000 tokens. -1 sets no limit.
        if fork_thinking_budget is None:
            fork_thinking_budget = FORK_THINKING_BUDGET if thinking_budget < 0 else min(FORK_THINKING_BUDGET,
                                                                                         thinking_budget)
        self.fork_thinking_budget = fork_thinking_budget if fork_thinking_budget >= 0 else None
        # Reasoning effort for verifier and reviewer requests that think, such as "low". None keeps the
        # template's default.
        self.fork_effort = fork_effort
        self.strategy_sections = []
        self.track_strategy = False
        self.strategy_path = f".refl/strategies/{tree.path.stem}.md"
        # Verdicts from the current task, reused until a main-branch command or write can change the evidence.
        self.verdicts = {}
        # Whether a main-branch tool changed a file in the current task. A task without changes, such as a
        # question, uses its last request after a reflection for the answer instead of a smoke check.
        self.wrote_files = False
        # Whether each model's chat template moves an assistant's text after its tool results, by model ID.
        # Checked on the model's first request.
        self.split_text = {}
        # Tokens of context per server slot, if the server reports it, and how many warnings were shown.
        self.context_size = context_size
        self.context_warnings = 0
        # Main-branch messages before this index are sent shortened, and the reply limit of the latest main
        # request, which is lower than --max-tokens when the conversation fills the context.
        self.shortened = 1
        self.reply_limit = max_tokens
        # Whether the main branch is compacted near the end of its context, and the context tokens of its latest
        # request.
        self.compaction = compact
        self.main_tokens = None
        # The tokens of older conversation that a fork gets whole, None for all of it, and the fork model's context.
        self.fork_history = fork_history
        self.fork_context_size = fork_context_size or (context_size if self.fork_model == model else None)
        # The whole main conversation as text, for the model and its forks to search.
        self.diary_path = f".refl/diary/{tree.path.stem}.md"
        # Whether the main branch records lessons from the user, and the lessons in its prompt. The prompt keeps
        # those of the start, because a changed one makes the server process the conversation again; a compaction,
        # which does that anyway, takes the new ones.
        self.learn = learn
        self.main_lessons = lessons.prompt(workspace.root) if learn else ""
        self.tools = [*TOOLS, _REMEMBER_TOOL] if learn else TOOLS
        # Whether the server takes image input. Without it the model does not get the view_image tool.
        self.vision = vision
        # Called with the phase and its counts, such as critics=(4, 6), for a status line. Counts per phase.
        self.on_progress = on_progress
        self.counts = {}
        # Takes every model request with the pieces of its reply, such as the web view: watch.request(actor,
        # model, fork, branch) returns an object with piece(kind, text) and end(message, error).
        self.watch = watch

    def _progress(self, **fields):
        """Report the phase, which resets its counts, or parts of it, such as moderator="ruling"."""
        if "phase" in fields:
            self.counts = {}
        for name, value in fields.items():
            if isinstance(value, tuple):
                self.counts[name] = list(value)
        if self.on_progress is not None:
            self.on_progress(**fields)

    def _actor(self, name, doing, tone):
        """Report what one reflector, the moderator, or the main branch does now, for a status panel.

        The tone is wait, work, good, bad, or quiet, such as work for "reading SPEC.md" and good for "proven".
        """
        self._progress(actor=(name, doing, tone))

    def _result(self, kind, name, result, detail=""):
        """Report to the web view how a reviewer's idea, a critic's finding, a claim, or a ruling ended."""
        if self.watch is not None:
            self.watch.result(kind, name, result, " ".join(str(detail).split())[:300])

    def _stream_to_panel(self, actor):
        """Return on_text for a streamed request of `actor` that reports its progress, or None without a panel."""
        if self.on_progress is None or not actor:
            return None
        state = {"tokens": 0, "start": None, "kind": "waiting", "tail": ""}

        def on_text(kind, text):
            now = time.monotonic()
            if kind == "done":
                state["kind"] = "done"
            else:
                state["start"] = state["start"] or now
                if kind != state["kind"]:
                    state["kind"], state["tail"] = kind, ""
                # A streamed piece is about one token: 73 pieces carried 76 tokens on Basalt.
                state["tokens"] += 1
                state["tail"] = (state["tail"] + text)[-200:]
            elapsed = now - state["start"] if state["start"] else 0
            rate = (state["tokens"] - 1) / elapsed if elapsed > 0 else 0.0
            self._progress(stream=(actor, state["kind"], state["tokens"], rate, state["tail"]))

        self._progress(stream=(actor, "waiting", 0, 0.0, ""))
        return on_text

    def _tick(self, name, done=1, total=0):
        """Count one more finished, or with total=1 one more started, reflector of a kind."""
        count = self.counts.setdefault(name, [0, 0])
        count[0] += done
        count[1] += total
        self._progress(**{name: tuple(count)})

    def _earlier_work_note(self):
        """Where notes on earlier work in this workspace are, for the main branch's system prompt, or "".

        Only existing notes are named. A prompt that always named them sent the model looking through the .refl/
        folder of an empty workspace, and in one run on into the log of its own session.
        """
        notes = []
        if (self.tree.path.parent / _LAST_REPORT).is_file():
            notes.append(f"The answer that ended the latest turn in this workspace, possibly in an earlier session, "
                         f"is in .refl/sessions/{_LAST_REPORT}. Read it first when the user asks to resume or "
                         f"continue.")
        # This session's own strategy notes stay out. Its conversation holds that work, and naming them in the
        # middle of a turn would change the system prompt, so the server would process the conversation again.
        if any(path != self.strategy_path for path in self.workspace.strategy_paths()):
            notes.append("To recall earlier work in this workspace, read the notes under .refl/strategies/.")
        if notes:
            notes.append("The session logs under .refl/sessions/ are large raw JSON.")
        return "\n\n" + " ".join(notes) if notes else ""

    def _messages(self, leaf, *, system_prompt=None):
        entries = self.tree.view(leaf, note=self._diary_note())
        messages = [message for message, _ in entries]
        if system_prompt is not None:
            # A fork: the images that the main branch viewed stay with the main branch.
            main = [branch == "main" for _, branch in entries]
            messages = self._condensed(_without_images(messages, main), main)
        skills = self.workspace.skill_paths()
        # Build the main prompt for each request so resumed sessions, --linear, and --no-verify use the
        # current instructions.
        system = system_prompt or (SYSTEM_PROMPT if self.verification else _NO_VERIFY_PROMPT)
        system += "\n\n" + _PROJECT_WRITE_RULE + "\n\n" + _DEPENDENCY_RULE
        if system_prompt is None:
            if self.learn:
                system += "\n\n" + _REMEMBER_RULE
            system += self._earlier_work_note()
        guidance = self.workspace.project_guidance()
        if guidance:
            system += "\n\n" + guidance
        learned = self.main_lessons if system_prompt is None else self._fork_lessons()
        if learned:
            system += "\n\n" + learned
        if skills:
            system += "\n\nRead relevant project skills before investigating: " + json.dumps(skills, ensure_ascii=False)
        messages[0] = {**messages[0], "content": system}
        return messages

    def _brief_messages(self, leaf, start, system):
        """Messages for a role that sees only its own branch from `start`, without the main conversation."""
        system += "\n\n" + _DEPENDENCY_RULE
        for part in (self.workspace.project_guidance(), self._fork_lessons()):
            if part:
                system += "\n\n" + part
        return [{"role": "system", "content": system}, *self.tree.messages(leaf, start=start)]

    def _fork_lessons(self):
        """The lessons for a fork's prompt, the latest ones included: a fork has no cached prompt to keep."""
        return lessons.prompt(self.workspace.root) if self.learn else ""

    def remember(self, lesson):
        """Keep a lesson from the user for this and later sessions, and say so."""
        lesson = lessons.one_line(lesson)
        if not lesson:
            return {"error": "remember needs a lesson"}
        try:
            added = lessons.add(self.workspace.root, lesson)
        except OSError as error:
            self.on_tool(f"Lesson not saved: {error}")
            return {"error": f"The lesson could not be saved: {error}"}
        self.on_tool(f"Lesson {'learned' if added else 'already known'}: {lesson}")
        return {"output": f"Kept in {lessons.LESSONS_PATH}." if added else "Already kept."}

    def _diary_note(self):
        return (f"Every step with its result is in {self.diary_path}. Search it with grep_search or read it with "
                f"read_file when you need a detail, and read a project file again before you edit it.")

    def _write_diary(self):
        """Write the whole main conversation to the diary, which summaries of older steps point to."""
        try:
            ensure_git_ignored(self.workspace.root / ".refl" / "diary")
            text = diary(self.tree.messages(self.tree.head)[1:], _call_summary, tool_text)
            (self.workspace.root / self.diary_path).write_text(
                f"# Diary\n\nSession: {self.tree.path.stem}\n\n{text}\n", encoding="utf-8")
        except OSError as error:
            self.on_tool(f"Diary unavailable: {error}")

    def _condensed(self, messages, main):
        """A fork's messages, with one line per step for the older part of a long main conversation. The latest
        steps before the fork stay as they are, and so do the fork's own messages after it.
        """
        if self.fork_history is None:
            return messages
        budget = self.fork_history * CHARS_PER_TOKEN
        if self.fork_context_size:
            budget = min(budget, self.fork_context_size * CHARS_PER_TOKEN // 3)
        end = main.index(False) if False in main else len(messages)
        if sum(characters(message) for message in messages[1:end]) <= budget:
            return messages
        start = tail_start(messages[:end], budget // 2)
        if start is None or start <= 1:
            return messages
        older = messages[1:start]
        first = older[0].get("content")
        compacted = isinstance(first, str) and first.startswith(SUMMARY_HEADER)
        if compacted:
            # The summary of a compaction stays whole.
            summary, older = first.replace(self._diary_note(), "").strip(), older[1:]
        else:
            summary = f"{SUMMARY_HEADER} (the older steps, to save context)"
        lines = latest(step_lines([message for message in older if not _is_request(message)], _call_summary),
                       budget // 4)
        steps = "Earlier steps, one line each:\n" + "\n".join(lines) if lines else ""
        self._write_diary()
        asked = _requests(older, "After that the user asked:" if compacted else "The user asked, in order:")
        text = "\n\n".join(part for part in (summary, asked, steps, self._diary_note()) if part)
        kept = messages[start:]
        if kept[0]["role"] == "user" and isinstance(kept[0].get("content"), str):
            kept = [{**kept[0], "content": f"{text}\n\n{kept[0]['content']}"}, *kept[1:]]
        else:
            kept = [{"role": "user", "content": text}, *kept]
        return [messages[0], *kept]

    async def compact(self):
        """/compact: sum up everything but the latest step."""
        if self.tree.head == 0:
            raise ValueError("Start a task before using /compact.")
        self._close_unfinished_round()
        self.tree.save()
        self.total_requests_left = self.max_requests
        try:
            if not await self._compact(manual=True, keep=0):
                self.on_tool("Context: there is nothing to compact yet.")
        finally:
            self.total_requests_left = None

    async def _compact(self, *, manual=False, keep=None):
        """Sum up the older steps of the main conversation, so that its requests, and the forks', hold the summary
        in their place. The latest steps within `keep` characters stay. The session file and the diary keep every
        step. Returns whether there was something to sum up.
        """
        if not (self.compaction or manual):
            return False
        path, messages = self.tree.path_ids(self.tree.head), self.tree.messages(self.tree.head)
        if keep is None:
            room = self._room()
            keep = int(room * KEPT_SHARE) * CHARS_PER_TOKEN if room else _KEPT_CHARS
        start = tail_start(messages, keep)
        previous = self.tree.compaction(self.tree.head)
        done = path.index(previous["keep"]) if previous else 1
        if start is None or sum(characters(message) for message in messages[done:start]) < _WORTH_COMPACTING:
            return False
        self.on_tool("Context: compacting. The model sums up its older steps.")
        view = self._messages(self.tree.head)
        before = sum(characters(message) for message in view[1:])
        # A request that has just arrived stays as it is, and the model must not start on it here.
        if _is_request(view[-1]):
            view = view[:-1]
        if view[-1]["role"] == "user" and isinstance(view[-1].get("content"), str):
            view[-1] = {**view[-1], "content": f"{view[-1]['content']}\n\n{_COMPACT_PROMPT}"}
        else:
            view.append({"role": "user", "content": _COMPACT_PROMPT})
        self._progress(phase="Compacting")
        # The summary has a budget of its own, so it takes none of the turn's requests.
        batch = self.batch_left, self.batch_name
        self.batch_left, self.batch_name = 1, "summary"
        try:
            reply = await self._complete(view, self.tools, actor="Summary", thinking_limit=_COMPACT_THINKING)
            summary = reply.get("content")
        except (ServerError, TurnLimitError) as error:
            self.on_tool(f"Context: no summary from the model: {error}")
            summary = None
        finally:
            self.batch_left, self.batch_name = batch
        if not isinstance(summary, str) or not summary.strip():
            lines = latest(step_lines([message for message in messages[done:start] if not _is_request(message)],
                                      _call_summary), _FALLBACK_CHARS)
            earlier = previous["summary"] if previous else ""
            summary = "\n".join([earlier, "Earlier steps, one line each:", *lines]).strip()
        files = _changed_files(messages[1:start])
        parts = [f"{SUMMARY_HEADER} (Reflect compacted the conversation to save context)",
                 _requests(messages[1:start]), summary.strip(),
                 "Files written or edited: " + ", ".join(files) if files else ""]
        self.tree.compact(path[start], "\n\n".join(part for part in parts if part))
        self.shortened, self.main_tokens, self.context_warnings = 1, None, 0
        if self.learn:
            self.main_lessons = lessons.prompt(self.workspace.root)
        self._write_diary()
        self.tree.save()
        after = sum(characters(message) for message in self._messages(self.tree.head)[1:])
        self.on_tool(f"Context: compacted {start - done:,} messages into a summary, about "
                     f"{before // CHARS_PER_TOKEN:,} to {after // CHARS_PER_TOKEN:,} tokens. Every step is in "
                     f"{self.diary_path}.")
        return True

    def _user_request(self, anchor):
        """The user's latest request on the path to `anchor`, without the messages that Reflect adds."""
        return next((message["content"] for message in reversed(self.tree.messages(anchor))
                     if message["role"] == "user" and isinstance(message.get("content"), str)
                     and not message["content"].startswith(_ENGINE_PROMPTS)), "")

    def _brief(self, anchor, reason):
        """Summarize the task, the reason for reflecting, and the latest main-branch actions."""
        messages = self.tree.messages(anchor)
        task = self._user_request(anchor)
        functions, actions = {}, []
        for message in messages:
            if message["role"] == "assistant":
                for call in message.get("tool_calls") or []:
                    functions[call["id"]] = call["function"]
            elif message["role"] == "tool" and message.get("tool_call_id") in functions:
                result = " ".join(str(tool_text(message.get("content", ""))).split())
                actions.append(f"- {_action(functions[message['tool_call_id']])}\n  {result[:300]}")
        parts = [f"Task: {task[:1500]}", f"Reflection reason: {reason}"]
        if actions:
            parts.append("Latest actions and results:\n" + "\n".join(actions[-6:]))
        entries = self.workspace.top_level_entries()
        if entries:
            parts.append("Workspace top level: " + ", ".join(entries))
        return "\n\n".join(parts)

    async def _complete(self, messages, tools, *, fork=False, response_format=None, temperature=0.0,
                        tool_choice=None, branch=None, actor=None, thinking_limit=None):
        """Request a completion. `branch` names a fork by the ID of its first node, so it gets its own session.

        `actor` names who asks, such as a critic, for the status panel and the web view. While one of them
        listens, the reply streams: the panel reports each actor's tokens, speed, and latest text, and the web
        view shows the whole reply.
        """
        if self.batch_left is not None:
            if self.batch_left <= 0:
                raise TurnLimitError(f"The {self.batch_name} used all of its requests.")
            self.batch_left -= 1
        elif self.requests_left is not None:
            if self.requests_left <= (1 if fork else 0):
                raise TurnLimitError("No model requests remain for this step.")
            self.requests_left -= 1
        thinking = self.thinking == "auto" or (self.thinking == "main" and not fork)
        budget = self.fork_thinking_budget if fork else self.thinking_budget
        if thinking_limit is not None:
            budget = min(budget or thinking_limit, thinking_limit)
        if not fork and self.batch_name is None:
            self._progress(phase="Next step, thinking" if thinking else "Next step")
        model, vision = (self.fork_model, self.fork_vision) if fork else (self.model, self.vision)
        if model not in self.split_text:
            self.split_text[model] = await self._template_moves_text(model)
        if not vision:
            tools = [tool for tool in tools if tool["function"]["name"] != "view_image"]
        # A request that does not fit gets a smaller reply, down to a quarter of --max-tokens, if the server counts
        # the reply against the context or cut it off where the context ends. Below that, the older messages are
        # shortened, once for the main branch, whose later requests keep that shortening so the server's cache holds.
        raw, reply = without_old_thinking(messages), self.max_tokens
        shortened = min(self.shortened, shorten_point(len(raw)))
        floor = min(self.max_tokens, max(_MIN_REPLY, self.max_tokens // 4))
        while True:
            sent = attach_images(shorten(raw, shortened), vision)
            if self.split_text[model]:
                sent = split_text_and_calls(sent)
            limit = budget if reply == self.max_tokens else min(budget or reply, reply // 2)
            if not fork:
                self.reply_limit = reply
            try:
                # All branches share this hard cap. Count each actual attempt, including context retries.
                # Forks and batch steps leave the last request for the main branch.
                if self.total_requests_left is not None:
                    if self.total_requests_left <= (1 if fork or self.batch_left is not None else 0):
                        raise TurnLimitError(f"Reached the {self.max_requests}-request total inference budget. "
                                             "Send a follow-up to continue, or raise --max-requests.")
                    self.total_requests_left -= 1
                name = actor or (None if fork else "Main branch")
                stream = self._stream_to_panel(name)
                watched = self.watch.request(name or "Fork", model, fork, branch) if self.watch else None
                on_text = _both(stream, watched.piece if watched else None)
                listeners = {"on_text": on_text} if on_text else {}
                if watched:
                    listeners["on_usage"] = watched.usage
                try:
                    message, tokens = await self.server.complete(model, sent, tools, reply,
                                                                 response_format=response_format,
                                                                 temperature=temperature, thinking=thinking,
                                                                 tool_choice=tool_choice,
                                                                 thinking_budget=limit if thinking else budget,
                                                                 reasoning_effort=self.fork_effort if fork else None,
                                                                 session=self._session(branch),
                                                                 **listeners)
                except BaseException as error:
                    if watched:
                        watched.end(error=error)
                    raise
                finally:
                    if stream:
                        stream("done", "")
                if watched:
                    watched.end(message)
                break
            except ContextLimitError as error:
                room = error.n_ctx - error.tokens - _CONTEXT_MARGIN if error.reply_tokens is not None else None
                point = shorten_point(len(raw))
                if room is not None and floor <= room < reply:
                    reply = room
                elif point > shortened:
                    shortened, reply = point, self.max_tokens
                else:
                    raise ContextLimitError(error.tokens, error.n_ctx, self._context_advice(),
                                            reply_tokens=error.reply_tokens) from None
            except TokenLimitError as error:
                # llama-server accepts a prompt that fits and cuts the reply off where the context ends, which looks
                # like a reply at its token limit. The token counts tell them apart.
                size = self.fork_context_size if fork else self.context_size
                used, written = error.prompt_tokens, error.reply_tokens
                filled = (size is not None and used is not None and written is not None and written < reply
                          and used + written >= size - _CONTEXT_MARGIN)
                if not filled and reply == self.max_tokens:
                    raise
                room = size - used - _CONTEXT_MARGIN if filled else None
                point = shorten_point(len(raw))
                if room is not None and floor <= room < reply:
                    reply = room
                    if not fork:
                        self.on_tool(f"Context: the reply reached the end of the context. Asking again with room "
                                     f"for {room:,} tokens.")
                elif point > shortened and shorten(raw, point) != shorten(raw, shortened):
                    shortened, reply = point, self.max_tokens
                elif filled:
                    raise ContextLimitError(used, size, self._context_advice(), filled=True) from None
                else:
                    raise TokenLimitError(f"The reply did not fit in the {reply:,} tokens that the server's context "
                                          f"left for it. {self._context_advice()}",
                                          prompt_tokens=used, reply_tokens=written) from None
        if not fork and shortened > self.shortened:
            self.shortened = shortened
            self.on_tool(f"Context: shortened the {shortened - 1:,} older messages to fit the server's context: "
                         f"long tool output and file contents are cut, and images are left out.")
        budget = limit
        reasoning = message.get("reasoning_content")
        summing = self.batch_name == "summary"
        if not fork and not summing and isinstance(reasoning, str) and reasoning.strip():
            # The main branch's thinking, shown when its reply arrives. Requests do not stream, so not sooner.
            self.on_tool("Thinking\n" + reasoning.strip())
        if thinking and isinstance(reasoning, str) and reasoning.rstrip().endswith(THINKING_BUDGET_MESSAGE):
            self.on_tool(f"Thinking stopped at its budget of {budget:,} tokens")
        if not fork and not summing and tokens:
            self.main_tokens = tokens
            if self.context_size:
                self._check_context(tokens)
        return message

    def _session(self, branch):
        """The x-session-id of the main branch or of the fork that starts at node `branch`."""
        session = self.tree.path.stem
        return session if branch is None else f"{session}-{branch}"

    def _context_advice(self):
        return (f"Reflect already left out older thinking and shortened older messages. For more room, give the "
                f"server more context per slot, such as a larger -c or a smaller -np for llama-server, and continue "
                f"with --resume {self.tree.path.stem}.")

    def _room(self):
        """The tokens that the conversation may take: the context less one reply, unless that leaves less than half."""
        if not self.context_size:
            return None
        return self.context_size - self.max_tokens if self.max_tokens * 2 <= self.context_size else self.context_size

    def _check_context(self, tokens):
        """Warn once as the main conversation passes each share of the room it has in the server's context.

        A reply of up to --max-tokens needs room in the same context, and Basalt rejects a request whose prompt
        and max_tokens together exceed it. So the room for the conversation is the context less one reply,
        unless that would leave less than half. With 32,768 of 131,072 tokens, requests fail at 98,304, where a
        warning at 75% of the whole context would only just appear.
        """
        room = self._room()
        share = tokens / room
        reached = sum(share >= limit for limit in _CONTEXT_WARNINGS)
        if reached > self.context_warnings:
            self.context_warnings = reached
            reserve = (f", keeping {self.max_tokens:,} of the {self.context_size:,} for a reply"
                       if room < self.context_size else "")
            then = (f"At {COMPACT_SHARE:.0%} Reflect compacts the conversation." if self.compaction else
                    "When it is full, Reflect gives replies less room and then shortens older messages.")
            self.on_tool(f"Context: {tokens:,} of {room:,} tokens in use ({share:.0%}){reserve}. {then}")

    async def _template_moves_text(self, model):
        """Check whether the model's chat template renders an assistant's text after its tool results."""
        try:
            # A router renders with the template of the model the request names.
            prompt = await self.server.apply_template(_TEMPLATE_PROBE, TOOLS, model=model)
        except ServerError:
            return False
        result = prompt.find(_PROBE_RESULT)
        return 0 <= result < prompt.find(_PROBE_TEXT)

    def _strategy_event(self, text):
        self.strategy_sections.append(text)
        try:
            ensure_git_ignored(self.workspace.root / ".refl" / "strategies")
            self.workspace.write_file(self.strategy_path, "# Strategy\n\n" + "\n\n".join(self.strategy_sections) + "\n")
        except (OSError, RuntimeError, ValueError) as error:
            self.on_tool(f"Strategy log unavailable: {error}")

    async def _observe(self, leaf, calls, *, branch_type="main", defer=None, stalls=None):
        """Run the calls, or answer each with a note to reissue it after reviewing `defer`, if given."""
        read_only = branch_type != "main"
        prefix = {"verification": "verify ", "reflection": "reflect ", "challenge": "challenge "}.get(branch_type, "")
        evidence = []
        for call in calls:
            function = call["function"]
            name = function["name"]
            if name == "remember":
                # It changes no project file, so it is never deferred.
                try:
                    lesson = json.loads(function["arguments"])["lesson"]
                except (KeyError, TypeError, ValueError):
                    lesson = ""
                result = (self.remember(lesson) if self.learn and not read_only
                          else {"error": "remember is available only on the main branch."})
            elif defer and name not in _READ_ONLY_NAMES:
                # Reads change nothing, so they run now. In one session a grep held back with an edit had to be
                # reissued after the plan check.
                result = {"error": f"Tool call deferred. Reissue it after reviewing {defer}."}
            elif name in HISTORY_NAMES:
                if self.wise_guy and branch_type in ("reflection", "verification"):
                    self.on_tool(prefix + _call_summary(function))
                    result = await asyncio.to_thread(self.history.execute, function)
                    if branch_type == "verification" and "output" in result:
                        evidence.append(f"{name} {function['arguments']}\n{result['output']}")
                else:
                    result = {"error": f"{name} is available only to the Wise guy and its verifier."}
            elif name == "fetch_url":
                if self.mentor and branch_type == "reflection":
                    self.on_tool(prefix + _call_summary(function))
                    try:
                        url = json.loads(function["arguments"])["url"]
                        result = await asyncio.to_thread(self.fetcher, self.workspace.root, str(url))
                    except (KeyError, TypeError, ValueError):
                        result = {"error": "fetch_url needs a url"}
                else:
                    result = {"error": "fetch_url is available only to the mentor."}
            elif read_only and name not in _READ_ONLY_NAMES:
                result = {"error": f"{name} is unavailable in a read-only {branch_type} fork."}
            else:
                summary = _call_summary(function)
                tracking = not read_only and self.track_strategy
                if tracking:
                    self._strategy_event(f"### Attempt\n\n    {summary}")
                self.on_tool(prefix + summary)
                if not read_only:
                    self._progress(phase=f"Running {summary if len(summary) <= 60 else summary[:57] + '...'}")
                result = await asyncio.to_thread(self.workspace.execute, function)
                if not read_only and (name == "bash" or result.get("changed") is True):
                    self.verdicts.clear()
                if not read_only and result.get("changed") is True:
                    self.wrote_files = True
                if tracking:
                    observation = json.dumps(result, ensure_ascii=False) if "output" in result or "error" in result else str(result)
                    self._strategy_event(f"Result\n\n    {observation[:600]}")
                if "output" in result and (name == "read_file" or result.get("changed") is True):
                    skill = self.workspace.skill_path(json.loads(function["arguments"])["path"])
                    if skill:
                        self.on_tool(f"Skills\n{'Read' if name == 'read_file' else 'Saved'} {skill}")
                if stalls is not None:
                    stalls.record(function, result)
                if branch_type == "verification" and "output" in result and "error" not in result:
                    evidence.append(f"{name} {function['arguments']}\n{result['output']}")
            leaf = self.tree.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            }, parent_id=leaf, branch_type=branch_type)
        return leaf, evidence

    async def _verify(self, anchor, claim, actor="Verifier", *, facts=None):
        """Check a claim in a read-only fork and return its verdict, such as "[VERIFIED] reason".

        With `facts`, a list, the claim is that each fact holds, and the result is a list with a verdict per fact.
        """
        if facts:
            claim = "These facts hold in the workspace:\n" + "\n".join(
                f"{number}. {fact}" for number, fact in enumerate(facts, 1))
        self.on_tool(f"Verifying {claim}")
        leaf = self.tree.append({
            "role": "user",
            "content": (
                "Use read_file or grep_search to check this claim. Call the tool now so you can see its output.\n"
                f"Claim to check: {claim}"
            ),
        }, parent_id=anchor, branch_type="verification")
        start = leaf
        reason = "Verification reached its three-request limit."
        try:
            for attempt in range(3):
                message = await self._complete(
                    self._messages(leaf, system_prompt=_VERIFY_PROMPT),
                    [*_READ_ONLY_TOOLS, *(HISTORY_TOOLS if self.wise_guy else [])], fork=True, branch=start,
                    actor=actor,
                )
                calls = _tool_calls(message)
                leaf = self.tree.append(message, parent_id=leaf, branch_type="verification")
                if not calls:
                    if attempt < 2:
                        leaf = self.tree.append({
                            "role": "user",
                            "content": "Call read_file or grep_search to get workspace evidence before giving a verdict.",
                        }, parent_id=leaf, branch_type="verification")
                    continue

                leaf, evidence = await self._observe(leaf, calls, branch_type="verification")
                if not evidence or attempt == 2:
                    continue
                messages = [
                    {"role": "system", "content": _FACTS_EVIDENCE_PROMPT if facts else _EVIDENCE_PROMPT},
                    {"role": "user", "content": f"Claim: {claim}\n\nCurrent evidence:\n" + "\n\n".join(evidence)},
                ]
                message = await self._complete(
                    messages, [], fork=True, branch=start, actor=actor,
                    response_format=_facts_verdict_schema(len(facts)) if facts else _VERDICT_SCHEMA,
                )
                leaf = self.tree.append(message, parent_id=leaf, branch_type="verification")
                try:
                    if facts:
                        results = [f"[{_VERDICT_LABELS[status]}] {' '.join(reason.split())[:300]}"
                                   for status, reason in _fact_verdicts(message.get("content"), len(facts))]
                        self.tree.finish_fork(leaf, anchor, "merged")
                        return results
                    verdict = json.loads(message.get("content") or "")
                    label = _VERDICT_LABELS[verdict["status"]]
                    detail = " ".join(verdict["reason"].split())
                    if detail:
                        self.tree.finish_fork(leaf, anchor, "merged")
                        return f"[{label}] {detail[:500]}"
                except (KeyError, AttributeError, TypeError, ValueError):
                    pass
                reason = "The verifier returned an invalid verdict."
                break
        except (ServerError, TurnLimitError) as error:
            reason = str(error)

        self.tree.finish_fork(leaf, anchor, "pruned")
        return [f"[UNVERIFIED] {reason}"] * len(facts) if facts else f"[UNVERIFIED] {reason}"

    async def _review(self, anchor, stall, role, brief, history):
        """Run one reviewer in a read-only fork and return its structured answer, or None without an idea."""
        self.on_tool(f"Reviewing as {role.name}: {role.focus}")
        self._actor(role.name, "looking at the stall", "work")
        request = (f"User's request: {self._user_request(anchor)[:1500]}\nReflection role: {role.name}\n"
                   f"Review reason: {stall}\n\n{role.focus}")
        if role.brief:
            request = f"{brief}\n\n{request}"
        skill = None
        if role.name == BOOKWORM:
            documents = self.workspace.document_paths()
            if documents:
                request += "\n\nProject documents\n" + "\n".join(documents)
            sources = saved_sources(self.workspace.root)
            if sources:
                request += "\n\nPages that a mentor saved earlier\n" + "\n".join(sources)
            if history:
                request += "\n\nRecent project commits\n" + history
            paths = self.workspace.skill_paths()
            user_messages = (message.get("content", "") for message in reversed(self.tree.messages(anchor))
                             if message["role"] == "user")
            skill = next((path for content in user_messages if isinstance(content, str) for path in paths
                          if path in content), None)
            if skill is None and len(paths) == 1:
                skill = paths[0]
        start = leaf = self.tree.append({"role": "user", "content": request}, parent_id=anchor,
                                        branch_type="reflection")
        if skill:
            call = {
                "type": "function",
                "id": f"s{leaf:08x}",
                "function": {"name": "read_file", "arguments": json.dumps({"path": skill})},
            }
            leaf = self.tree.append({"role": "assistant", "content": None, "tool_calls": [call]},
                                    parent_id=leaf, branch_type="reflection")
            leaf, _ = await self._observe(leaf, [call], branch_type="reflection")

        def context(leaf, prompt):
            system = f"{prompt}\n\nYour role: {role.name}. {role.focus}"
            return self._brief_messages(leaf, start, system) if role.brief else self._messages(leaf, system_prompt=system)

        reason = "The reviewer returned no proposal."
        try:
            if role.tools:
                # One request to gather evidence. Requiring a call keeps a small model from proposing a check
                # instead of running it. A reply in text still leads to the structured answer, which needs facts.
                # The mentor gets a second one, to read further in a page it saved.
                extra, prompt = _OUTSIDE.get(role.name, ([], REFLECTION_PROMPT))
                tools = [*_READ_ONLY_TOOLS, *extra]
                for attempt in range(2 if extra else 1):
                    message = await self._complete(context(leaf, prompt),
                                                   tools, fork=True, temperature=role.temperature,
                                                   tool_choice="required" if attempt == 0 else None, branch=start,
                                                   actor=role.name)
                    calls = _tool_calls(message)
                    leaf = self.tree.append(message, parent_id=leaf, branch_type="reflection")
                    if not calls:
                        break
                    self._actor(role.name, f"checking {_short(_call_summary(calls[0]['function']))}", "work")
                    leaf, _ = await self._observe(leaf, calls, branch_type="reflection")
                self._actor(role.name, "writing its idea", "work")
                leaf = self.tree.append({
                    "role": "user",
                    "content": "Give your answer now using the evidence already in the conversation.",
                }, parent_id=leaf, branch_type="reflection")
            message = await self._complete(
                context(leaf, _PROPOSAL_PROMPT), [], fork=True,
                response_format=_proposal_schema(role.fields), temperature=role.temperature, branch=start,
                actor=role.name,
            )
            if _tool_calls(message):
                raise ServerError("The reviewer called a tool on its final request.")
            leaf = self.tree.append(message, parent_id=leaf, branch_type="reflection")
            try:
                answer = json.loads(message.get("content") or "")
                proposal = " ".join(str(answer["proposal"]).split())
            except (AttributeError, KeyError, TypeError, ValueError):
                answer, proposal = None, ""
            if proposal.strip(" ."):
                self.tree.finish_fork(leaf, anchor, "merged")
                self._actor(role.name, f"idea: {_short(proposal)}", "work")
                return answer
        except (ServerError, TurnLimitError) as error:
            reason = str(error)

        self.tree.finish_fork(leaf, anchor, "pruned")
        self.on_tool(f"Reflection {role.name}: {reason}")
        self._actor(role.name, "no idea", "quiet")
        self._result("idea", role.name, "no result", reason)
        return None

    async def _proven_idea(self, anchor, stall, role, brief, history):
        """Return a reviewer's idea for the main branch if a verifier confirms the facts it rests on."""
        answer = await self._review(anchor, stall, role, brief, history)
        self._tick("reviewers")
        if answer is None:
            return None
        facts = _facts_of(answer)
        if not facts:
            self.on_tool(f"Reflection {role.name}: dropped, the idea names no facts.")
            self._actor(role.name, "dropped, no facts named", "quiet")
            self._result("idea", role.name, "dropped", f"No facts named: {answer.get('proposal', '')}")
            return None
        self._actor(role.name, "verifier checks its facts", "work")
        self._tick("verifiers", done=0, total=1)
        verdicts = await self._verify(anchor, None, actor=role.name, facts=facts)
        self._tick("verifiers")
        confirmed = [fact for fact, verdict in zip(facts, verdicts) if verdict.startswith("[VERIFIED]")]
        refuted = [fact for fact, verdict in zip(facts, verdicts) if verdict.startswith("[FALSE ASSUMPTION]")]
        # Only confirmed facts argue for the idea. A refuted one stays in view, so the moderator can weigh it.
        if not confirmed:
            why = "refuted" if refuted else "not proven"
            what = "its fact is not" if len(facts) == 1 else f"none of its {len(facts)} facts is"
            self.on_tool(f"Reflection {role.name}: dropped, {what} confirmed. {verdicts[0].partition('] ')[2]}")
            self._actor(role.name, f"dropped, facts {why}", "bad" if refuted else "quiet")
            self._result("idea", role.name, "dropped", f"Facts {why}: {answer.get('proposal', '')}")
            return None
        self._actor(role.name, f"proven: {_short(answer.get('proposal', ''))}", "good")
        self._result("idea", role.name, "proven", answer.get("proposal", ""))
        idea = _format_proposal({**answer, "facts": confirmed})[:800]
        if len(confirmed) < len(facts):
            idea += f" ({len(confirmed)} of {len(facts)} facts confirmed.)"
        if refuted:
            idea += " Refuted: " + "; ".join(refuted)[:300]
        return idea

    async def _reflect(self, reason, *, manual=False):
        anchor = self.tree.head
        heading = "Request" if manual else "Observed stall"
        history = await asyncio.to_thread(self.workspace.recent_commits)
        records = history or self.workspace.skill_paths() or self.workspace.document_paths(limit=1)
        unavailable = set() if records else {BOOKWORM}
        level, roles = self.stalls.plan(MANUAL if manual else self.stalls.kind, unavailable=unavailable,
                                        manual=manual)
        mentors = [role for role, on in ((_MENTOR_ROLE, self.mentor), (_WISE_GUY_ROLE, self.wise_guy)) if on]
        roles = [*roles, *mentors]
        names = ", ".join(role.name for role in roles)
        self._strategy_event(
            f"## Reflection\n\n{heading}\n\n    {' '.join(reason.split())}\n\nTemperature {level}: {names}")
        self.on_tool(f"Strategy\nReflecting: {reason}\nTemperature {level}: {names}\nTracking: {self.strategy_path}")
        brief = self._brief(anchor, reason)
        start = time.monotonic()
        self._progress(phase="Reflection", reviewers=(0, len(roles)), **({} if manual else {"moderator": "waiting"}))
        for role in roles:
            self._actor(role.name, "waiting for a slot", "wait")
        if not manual:
            self._actor("Moderator", "waiting for proven ideas", "wait")
        # The reviewers, the verifiers of their facts, and the moderator have a budget of their own, as for the
        # plan challenge.
        self.batch_left = REFLECTION_REQUESTS + MENTOR_REQUESTS * len(mentors)
        self.batch_name = "reflection"
        try:
            ideas = await asyncio.gather(*(self._proven_idea(anchor, reason, role, brief, history)
                                           for role in roles))
            found = [(role, idea) for role, idea in zip(roles, ideas) if idea]
            # Grounded roles come first, since their ideas start from the stall's own evidence.
            found.sort(key=lambda item: item[0].group != "grounded")
            choice = None
            if found and not manual:
                choice = await self._moderate(anchor, CHOICE_PROMPT,
                                              case(self._user_request(anchor), "",
                                                   [f"{role.name}: {idea}" for role, idea in found]),
                                              choice_schema([role.name for role, _ in found]))
        finally:
            self.batch_left = self.batch_name = None
        summary = ("Proven ideas\n" + "\n".join(f"- {role.name}: {idea}" for role, idea in found) if found
                   else "No reviewer idea rested on facts that a verifier could confirm.")
        self.on_tool(f"Strategy\nReflection proposals\n{summary}")
        self._strategy_event("### Proposals\n\n" + summary)
        self.track_strategy = True
        chosen = choice.get("role") if isinstance(choice, dict) else None
        ideas = dict((role.name, idea) for role, idea in found)
        if chosen in ideas:
            why = " ".join(str(choice.get("reason", "")).split())
            step = " ".join(str(choice.get("first_step", "")).split())
            plan = f"The moderator chose the {chosen} idea. Reason: {why} First step: {step}"
            self.on_tool(f"Moderator\n{plan}")
            self._strategy_event(f"### Plan\n\n{plan}")
            outcome = f"the moderator chose {chosen}: {step}"
            self._result("choice", chosen, "chosen", step)
            content = (f"Reflection results\n{heading}: {reason}\n\nChosen idea\n- {chosen}: {ideas[chosen]}\n\n"
                       f"{plan}\n\n{_AFTER_REFLECTION}\n\n{_CARRY_OUT}")
        elif chosen == "none":
            outcome = "the moderator found that none serves your request"
            self._result("choice", "Moderator", "none chosen", "No proven idea serves the request.")
            self.on_tool("Moderator\nNo proven idea serves the user's request.")
            content = (f"Reflection results\n{heading}: {reason}\n\nThe moderator found that no proven idea serves "
                       f"the user's request. Do not go back to the edits or commands you repeated before this "
                       f"reflection.")
        else:
            # A manual reflection, no proven idea, or no usable choice: the main branch sees what was proven.
            outcome = "the main branch sees them all" if found else "nothing to try"
            content = (f"Reflection results\n{heading}: {reason}\n\n{summary}\n\n"
                       f"{_AFTER_REFLECTION if found else _NOTHING_PROVEN}")
        self.tree.append({"role": "user", "content": content})
        self.on_tool(f"Reflection: {len(found)} of {len(roles)} ideas proven; {outcome} ({_elapsed(start)})")

    def _close_unfinished_round(self):
        messages = self.tree.messages(self.tree.head)
        index = len(messages) - 1
        observed = set()
        while messages[index]["role"] == "tool":
            observed.add(messages[index].get("tool_call_id"))
            index -= 1
        if messages[index]["role"] == "assistant":
            for call in _tool_calls(messages[index]):
                if call["id"] not in observed:
                    self.tree.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps({"error": "The conversation was resumed before this result. Reissue the call if needed."}),
                    })
        if self.tree.nodes[self.tree.head].message["role"] in {"user", "tool"}:
            self.tree.append({"role": "assistant", "content": "[The previous turn ended before a final answer.]"})

    def _first_change(self, calls):
        """Whether the calls make the task's first change to a project file, which starts a challenge."""
        if not self.challenge or self.challenged:
            return False
        small = []
        for call in calls:
            name = call["function"]["name"]
            if name not in EDIT_TOOLS:
                continue
            try:
                args = json.loads(call["function"]["arguments"])
                path = args["path"]
            except (KeyError, TypeError, ValueError):
                continue
            # Skills and strategy notes under .refl/, and scratch files in other hidden folders, record or support
            # the work rather than change the project.
            if not isinstance(path, str) or not path.strip() or _scratch(path):
                continue
            if not small_edit(name, args, self._replaced_text(path) if name == "write_file" else None):
                return True
            small.append(_call_summary(call["function"]))
        # A small edit does not use up the challenge, so the task's first larger change still gets one.
        if small:
            self.on_tool(f"Challenge\nSkipped for a small edit: {'; '.join(small)}")
        return False

    def _replaced_text(self, path):
        """The text that write_file would overwrite at `path`, or None for a new file.

        A large, irregular, or unreadable file gives a text that never counts as small.
        """
        try:
            target = self.workspace._path(path)
            if not target.exists():
                return None
            if target.is_file() and target.stat().st_size <= SMALL_EDIT_CHARS * 4:
                return target.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass
        # Too large, not a regular file, or unreadable: never small.
        return "\n" * (SMALL_EDIT_LINES + 1)

    async def _challenge(self, calls):
        """Have critics argue why the plan fails, prove their objections, and make the main branch answer them.

        The requests come from a budget of their own, so the task keeps all of its --max-turns.
        """
        self.challenged = True
        self.batch_left, self.batch_name = CHALLENGE_REQUESTS, "plan challenge"
        self.challenge_outcome = "stopped early"
        start = time.monotonic()
        self._progress(phase="Plan check", critics=(0, len(self._critics()) + 1), moderator="waiting")
        for critic in (*self._critics(), SIMPLIFIER):
            self._actor(critic.name, "waiting for a slot", "wait")
        self._actor("Moderator", "waiting for proven findings", "wait")
        try:
            return await self._run_challenge(calls)
        finally:
            self.batch_left = self.batch_name = None
            self.on_tool(f"Plan check: {self.challenge_outcome} ({_elapsed(start)})")

    async def _run_challenge(self, calls):
        anchor = self.tree.head
        pending = "; ".join(_call_summary(call["function"]) for call in calls
                            if call["function"]["name"] in EDIT_TOOLS)
        self.on_tool(f"Challenge\nLooking for reasons the plan fails, and for a simpler one, before its first "
                     f"change: {pending}")
        # Each finding goes to a verifier as soon as it is ready. The simplifier runs alongside the critics.
        critics = self._critics()
        *results, simpler = await asyncio.gather(*(self._object(anchor, critic, pending) for critic in critics),
                                                 self._simplify(anchor, pending))
        # A proven finding is (critic, the point it makes, its line with its confirmed facts).
        proven = []
        for critic, result in zip(critics, results):
            if result is None:
                continue
            answer, verdict = result
            line = f"{critic.name}: {format_objection(answer)[:800]}"
            label, _, detail = verdict.partition("] ")
            self._result("finding", critic.name,
                         {"[VERIFIED": "proven", "[FALSE ASSUMPTION": "refuted"}.get(label, "not proven"),
                         objection_of(answer))
            if label == "[VERIFIED":
                proven.append((critic, objection_of(answer), f"{line} Verifier: {detail}"))
            else:
                # Only proven facts may argue against the plan, so an unproven objection is dropped too.
                why = "refuted" if label == "[FALSE ASSUMPTION" else "not proven"
                self.on_tool(f"Challenge\nDropped the {critic.name} objection, {why}: {detail}")
        findings = proven + ([simpler] if simpler is not None else [])
        if not findings:
            self.challenge_outcome = "no objection or simpler strategy held up"
            self.on_tool("Challenge\nNo objection or simpler strategy held up.")
            self.tree.append({"role": "user", "content": (
                f"Plan challenge\nNo objection to the plan held up in the workspace, and no simpler strategy was "
                f"proven. {_AFTER_CHALLENGE}")})
            return None

        # The moderator rules on each finding from its confirmed facts and the user's request alone.
        request = self._user_request(anchor)
        answer = await self._moderate(anchor, RULING_PROMPT, case(request, pending, [line for *_, line in findings]),
                                      ruling_schema(len(findings)))
        rulings = rulings_of(answer, len(findings))
        if rulings is None:
            self.on_tool("Moderator\nNo usable rulings, so every proven finding stands.")
            rulings = [("follow", "")] * len(findings)
        ruled = [(ruling, f"- {line}" + (f" Moderator: {reason}" if reason else ""))
                 for (*_, line), (ruling, reason) in zip(findings, rulings)]
        self.on_tool("Moderator\n" + "\n".join(f"{ruling}: {line[2:]}" for ruling, line in ruled))
        for (critic, *_), (ruling, reason) in zip(findings, rulings):
            words = {"follow": "to follow", "dismiss": "dismissed", "ask_user": "your decision"}
            self._result("ruling", critic.name, words.get(ruling, ruling), reason)
        tally = [f"{sum(ruling == kind for ruling, _ in ruled)} {kind}" for kind in ("follow", "dismiss", "ask_user")]
        self._actor("Moderator", " · ".join(count for count in tally if not count.startswith("0 ")), "good")
        ask = [line for ruling, line in ruled if ruling == "ask_user"]
        follow = [line for ruling, line in ruled if ruling == "follow"]
        counted = f"{len(findings)} proven, {len(follow)} to follow, {len(findings) - len(follow) - len(ask)} dismissed"
        if ask:
            self.challenge_outcome = f"{len(findings)} proven; the moderator leaves the decision to you"
            return await self._ask_user("\n".join(ask))
        self.challenge_outcome = counted
        if not follow:
            self.on_tool("Moderator\nNo proven finding calls for a change of plan.")
            self.tree.append({"role": "user", "content": (
                f"Plan challenge\nThe moderator ruled that no proven finding calls for a change of your plan. "
                f"{_AFTER_CHALLENGE}")})
            return None
        followed = "\n".join(follow)
        self.tree.append({"role": "user", "content": (
            f"Plan challenge\nBefore your first change ({pending}), critics looked for reasons that your plan fails "
            f"and for a simpler strategy at the level of the goal. A verifier confirmed their facts, and the "
            f"moderator ruled on them against the user's request.\n\nFollow these findings\n{followed}\n\n"
            f"{_FOLLOW_REQUEST}")})
        await self._answer_objections()

        # The moderator checks the revised plan against its rulings, and the main branch gets one more try.
        for attempt in range(2):
            revised = self.tree.nodes[self.tree.head].message.get("content") or ""
            check = await self._moderate(
                self.tree.head, CHECK_PROMPT,
                f"{case(request, pending, [line[2:] for line in follow])}\n\nThe main branch's revised plan\n{revised}",
                CHECK_SCHEMA)
            status = check.get("status") if isinstance(check, dict) else None
            reason = " ".join(str(check.get("reason", "")).split()) if isinstance(check, dict) else ""
            if status != "not_complied":
                self.on_tool(f"Moderator\nThe revised plan follows the rulings. {reason}".rstrip())
                self.challenge_outcome = f"{counted}; the revised plan follows them"
                self._actor("Moderator", "the revised plan follows the rulings", "good")
                break
            self.on_tool(f"Moderator\nThe revised plan does not follow the rulings yet. {reason}".rstrip())
            if attempt:
                self.challenge_outcome = f"{counted}; the plan missed them twice, so you decide"
                return await self._ask_user(f"{followed}\nThe moderator: the revised plan still does not follow "
                                            f"these. {reason}")
            self.tree.append({"role": "user", "content": (
                f"Not followed yet\n{_NOT_FOLLOWED_REQUEST.format(reason=reason or 'no reason given.')}")})
            await self._answer_objections()
        self.tree.append({"role": "user", "content": _AFTER_CHALLENGE})
        return None

    async def _ask_user(self, standing):
        """Return a question for the user about the findings that only the user can settle, instead of the change."""
        self.on_tool(f"Moderator\nOnly you can settle this, so Reflect asks you to specify the request.\n{standing}")
        self.tree.append({"role": "user", "content": (
            f"For the user\nThe moderator ruled that only the user can settle these confirmed findings.\n\n"
            f"{standing}\n\n{_ASK_USER_REQUEST}")})
        self._progress(main="writing a question for you")
        self._actor("Main branch", "writing a question for you", "work")
        try:
            message = await self._complete(self._messages(self.tree.head), [])
            question = message.get("content")
            if _tool_calls(message) or not isinstance(question, str) or not question.strip():
                raise ServerError("Expected a question for the user.")
            question = question.strip()
        except (ServerError, TurnLimitError):
            question = (f"I have not made the change yet, because these confirmed findings need your decision:\n"
                        f"{standing}\n\nHow do you want the request specified?")
        self.tree.append({"role": "assistant", "content": question})
        return question

    async def _moderate(self, anchor, task, content, schema):
        """Ask the moderator one question in a fork that sees only `content`, and return its parsed answer."""
        start = leaf = self.tree.append({"role": "user", "content": content}, parent_id=anchor,
                                        branch_type="moderator")
        system = "\n\n".join(part for part in (MODERATOR_PROMPT, task, self._fork_lessons()) if part)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        doing = {RULING_PROMPT: "ruling", CHECK_PROMPT: "checking the revised plan", CHOICE_PROMPT: "choosing"}
        self._progress(moderator=doing.get(task, "deciding"))
        self._actor("Moderator", doing.get(task, "deciding"), "work")
        try:
            message = await self._complete(messages, [], fork=True, response_format=schema, branch=start,
                                           actor="Moderator")
            leaf = self.tree.append(message, parent_id=leaf, branch_type="moderator")
            answer = json.loads(message.get("content") or "")
        except (ServerError, TurnLimitError, TypeError, ValueError) as error:
            self.tree.finish_fork(leaf, anchor, "pruned")
            self.on_tool(f"Moderator\nNo answer: {error}")
            self._progress(moderator="no answer")
            self._actor("Moderator", "no answer", "bad")
            return None
        self.tree.finish_fork(leaf, anchor, "merged")
        self._progress(moderator="done")
        self._actor("Moderator", "decided", "good")
        return answer

    async def _answer_objections(self):
        """Have the main branch answer the findings in the last message, without tools."""
        self._progress(main="revising its plan")
        self._actor("Main branch", "revising its plan", "work")
        try:
            message = await self._complete(self._messages(self.tree.head), [])
            answer = message.get("content")
            if _tool_calls(message) or not isinstance(answer, str) or not answer.strip():
                raise ServerError("Expected a text answer to the objections.")
        except (ServerError, TurnLimitError) as error:
            self.on_tool(f"Challenge\nNo answer to the objections: {error}")
            answer = "I will take the objections into account."
        else:
            answer = answer.strip()
            self.on_tool(f"Challenge\nAnswer\n{answer}")
        self._progress(main=None)
        self._actor("Main branch", "plan revised", "good")
        self.tree.append({"role": "assistant", "content": answer})

    async def _object(self, anchor, critic, pending):
        """Return a critic's answer and the verifier's verdict on its objection, or None without one."""
        answer = await self._critique(anchor, critic, pending)
        self._tick("critics")
        if answer is None:
            return None
        self._tick("verifiers", done=0, total=1)
        verdict = await self._verify(anchor, f"The planned change ({pending}) fails: {objection_of(answer)}",
                                     actor=critic.name)
        self._tick("verifiers")
        label = verdict[1:].partition("]")[0]
        self._actor(critic.name, {"VERIFIED": "objection proven", "FALSE ASSUMPTION": "objection refuted"}.get(
            label, "objection not proven"), {"VERIFIED": "good", "FALSE ASSUMPTION": "bad"}.get(label, "quiet"))
        return answer, verdict

    async def _simplify(self, anchor, pending):
        """Return the simplifier's finding if a verifier proves that its strategy keeps the requirements."""
        answer = await self._critique(anchor, SIMPLIFIER, pending, prompt=SIMPLIFY_PROMPT,
                                      answer_prompt=SIMPLIFY_ANSWER_PROMPT, schema=simplify_schema(),
                                      found=simplification_of, nothing="The current plan is already about as simple.")
        self._tick("critics")
        if answer is None:
            return None
        strategy = simplification_of(answer)
        self._tick("verifiers", done=0, total=1)
        verdict = await self._verify(anchor, simplification_claim(answer), actor=SIMPLIFIER.name)
        self._tick("verifiers")
        label, _, detail = verdict.partition("] ")
        if label != "[VERIFIED":
            self.on_tool(f"Challenge\nDropped the simpler strategy: {detail}")
            self._actor(SIMPLIFIER.name, "strategy not proven", "bad" if label == "[FALSE ASSUMPTION" else "quiet")
            self._result("finding", SIMPLIFIER.name,
                         "refuted" if label == "[FALSE ASSUMPTION" else "not proven", strategy)
            return None
        self._actor(SIMPLIFIER.name, "simpler strategy proven", "good")
        self._result("finding", SIMPLIFIER.name, "proven", strategy)
        line = f"{SIMPLIFIER.name}: {format_simplification(answer)[:800]} Verifier: {detail}"
        return SIMPLIFIER, strategy, line

    def _documents_note(self, critic):
        """The project's documents for the Bookworm's request, or ""."""
        documents = self.workspace.document_paths() if critic.name == BOOKWORM else []
        return "\n\nProject documents\n" + "\n".join(documents) if documents else ""

    def _critics(self):
        """The critics for this workspace. The Bookworm needs documents to read."""
        if self.workspace.document_paths(limit=1):
            return list(CRITICS)
        return [critic for critic in CRITICS if critic.name != BOOKWORM]

    async def _critique(self, anchor, critic, pending, *, prompt=CHALLENGE_PROMPT, answer_prompt=ANSWER_PROMPT,
                        schema=None, found=objection_of, nothing="The critic returned no objection."):
        """Run one critic in a read-only fork and return its structured answer, or None if `found` sees nothing."""
        self.on_tool(f"Challenging as {critic.name}")
        self._actor(critic.name, "looking at the plan", "work")
        start = leaf = self.tree.append({
            "role": "user",
            "content": (f"User's request: {self._user_request(anchor)[:1500]}\nCritic role: {critic.name}\n"
                        f"Planned first change: {pending}\n\n{critic.focus}" + self._documents_note(critic)),
        }, parent_id=anchor, branch_type="challenge")
        role = f"Your role: {critic.name}. {critic.focus}"
        reason = nothing
        try:
            # One request to gather evidence, then the answer without tools, as for a reflection reviewer.
            message = await self._complete(self._messages(leaf, system_prompt=f"{prompt}\n\n{role}"),
                                           _READ_ONLY_TOOLS, fork=True, temperature=critic.temperature,
                                           tool_choice="required", branch=start, actor=critic.name)
            calls = _tool_calls(message)
            leaf = self.tree.append(message, parent_id=leaf, branch_type="challenge")
            if calls:
                self._actor(critic.name, f"checking {_short(_call_summary(calls[0]['function']))}", "work")
                leaf, _ = await self._observe(leaf, calls, branch_type="challenge")
            self._actor(critic.name, "writing its finding", "work")
            leaf = self.tree.append({
                "role": "user",
                "content": "Give your answer now using the evidence already in the conversation.",
            }, parent_id=leaf, branch_type="challenge")
            message = await self._complete(
                self._messages(leaf, system_prompt=f"{prompt} {answer_prompt}\n\n{role}"), [], fork=True,
                response_format=schema or answer_schema(), temperature=critic.temperature, branch=start,
                actor=critic.name,
            )
            if _tool_calls(message):
                raise ServerError("The critic called a tool on its final request.")
            leaf = self.tree.append(message, parent_id=leaf, branch_type="challenge")
            try:
                answer = json.loads(message.get("content") or "")
            except (TypeError, ValueError):
                answer = None
            if found(answer):
                self.tree.finish_fork(leaf, anchor, "merged")
                self._actor(critic.name, f"{_short(found(answer))}; verifier checks it", "work")
                return answer
        except (ServerError, TurnLimitError) as error:
            reason = str(error)

        self.tree.finish_fork(leaf, anchor, "pruned")
        self.on_tool(f"Challenge {critic.name}: {reason}")
        self._actor(critic.name, "nothing found" if reason == nothing else _short(reason), "quiet")
        self._result("finding", critic.name, "no result", reason)
        return None

    async def reflect(self):
        if not self.forks:
            raise ValueError("Run refl without --linear to use /reflect.")
        if self.tree.head == 0:
            raise ValueError("Start a task before using /reflect.")
        self._close_unfinished_round()
        self.tree.save()
        self.total_requests_left = self.max_requests
        try:
            await self._reflect("Review the current conversation and propose the next action.", manual=True)
        finally:
            self.total_requests_left = None
        self.tree.append({"role": "assistant", "content": "Reflection complete. The findings are ready for the next task."})
        self.tree.save()

    async def respond(self, prompt):
        self.stalls.start_turn()
        self.verdicts = {}
        self.challenged = False
        self.wrote_files = False
        self._close_unfinished_round()
        self.tree.append({"role": "user", "content": prompt})
        self.tree.save()
        # A resumed session's summary points to its own diary.
        self._write_diary()
        self.requests_left = self.max_turns
        self.total_requests_left = self.max_requests
        try:
            answer = await self._respond()
            self._keep_report(prompt, answer)
            return answer
        except (ServerError, TurnLimitError) as error:
            note = f"[Turn stopped] {error}"
            # The report and the note form one reply, so the conversation keeps alternating between roles.
            report = getattr(error, "report", None)
            self._keep_report(prompt, f"{report}\n\n{note}" if report else note)
            self.tree.append({"role": "assistant", "content": f"{report}\n\n{note}" if report else note})
            self.tree.save()
            raise
        finally:
            self.track_strategy = False
            self.requests_left = None
            self.total_requests_left = None
            self._write_diary()

    def _keep_report(self, prompt, answer):
        """Keep the turn's answer in .refl/sessions/last-report.md, so that a later session can pick up from it.

        A model asked to "resume" in a new session spent eight requests reading raw session logs instead.
        """
        path = self.tree.path.parent / _LAST_REPORT
        try:
            path.write_text(f"# Last report\n\nSession: {self.tree.path.stem}\n\nRequest: {prompt}\n\n{answer}\n",
                            encoding="utf-8")
        except OSError as error:
            self.on_tool(f"Last report unavailable: {error}")

    async def _final_answer(self):
        """Ask for the answer on the last request of a task that changed no file, where a smoke check has nothing to
        check and would replace the answer to a question with a command's output."""
        self.tree.append({"role": "user", "content": _FINAL_ANSWER_PROMPT})
        message = await self._complete(self._messages(self.tree.head), [])
        answer = message.get("content")
        if _tool_calls(message) or not isinstance(answer, str) or not answer.strip():
            raise ServerError("Expected a text answer on the final request.")
        self.tree.append(message)
        self.tree.save()
        return answer.strip()

    async def _smoke_check(self):
        self.tree.append({
            "role": "user",
            "content": (
                "Run the smoke check now. Use one bash call with the command that reproduced the failure "
                "or the applicable check from the reflection findings. Run only the check: change no files, "
                "and put no other command after it, so that the call's exit code is the check's. This is the "
                "final request. If there is no applicable smoke check, say so."
            ),
        })
        message = await self._complete(self._messages(self.tree.head), _BASH_TOOLS)
        calls = _tool_calls(message)
        if calls and (len(calls) != 1 or calls[0]["function"]["name"] != "bash"):
            raise ServerError("Expected one Bash smoke check on the final request.")
        leaf = self.tree.append(message)
        if not calls:
            self.tree.save()
            answer = message.get("content")
            if isinstance(answer, str) and answer.strip():
                return answer.strip()
            return "No smoke check was run."
        leaf, _ = await self._observe(leaf, calls, stalls=self.stalls)
        result = json.loads(self.tree.nodes[leaf].message["content"])
        if "error" in result:
            summary = f"Smoke check could not run. {result['error']}"
        else:
            summary = f"Smoke check exited with code {result['exit_code']}.\n{result['output']}".rstrip()
        self.tree.append({"role": "assistant", "content": summary})
        self.tree.save()
        # The smoke check took the last request, so without a report the user saw only its exit code. The report
        # comes on top of the limit, as when a turn runs out of requests.
        report = await self._limit_report()
        if report is None:
            return summary
        self.tree.append({"role": "assistant", "content": report})
        self.tree.save()
        return f"{report}\n\n{summary}"

    async def _respond(self):
        reflected = False
        cut_off = False
        # The note comes once per turn, and only if the turn has more requests than it allows for.
        note_at = min(_BUDGET_NOTE_AT, self.max_turns // 2)
        while self.requests_left and self.total_requests_left:
            left = min(self.requests_left, self.total_requests_left)
            if note_at >= 2 and left <= note_at:
                note_at = left
                self.on_tool(f"Budget: {note_at} requests left in this turn")
                self.tree.append({"role": "user", "content": _BUDGET_NOTE.format(left=note_at)})
                self.tree.save()
                note_at = 0
            room = self._room()
            if room and self.main_tokens and self.main_tokens >= COMPACT_SHARE * room:
                self.main_tokens = None
                await self._compact()
            if reflected and left == 1:
                return await (self._smoke_check() if self.wrote_files else self._final_answer())
            try:
                message = await self._complete(self._messages(self.tree.head), self.tools)
            except ContextLimitError:
                # Shortening was not enough. Sum up the older steps, if any are left to sum up.
                if await self._compact(keep=0):
                    continue
                raise
            except TokenLimitError:
                if self.reply_limit < self.max_tokens and await self._compact(keep=0):
                    continue
                # A reply cut off mid-way, often while writing a large file, is lost. Ask once for a shorter one.
                if cut_off:
                    raise
                cut_off = True
                self.on_tool(f"The reply reached the {self.reply_limit:,}-token limit. Asking for a shorter one.")
                self.tree.append({"role": "user", "content": _CUT_OFF_PROMPT.format(limit=self.reply_limit)})
                self.tree.save()
                continue
            calls = _tool_calls(message)
            answer = message.get("content")
            if answer is not None and not isinstance(answer, str):
                raise ServerError("Expected text in the assistant message")
            answer = answer or ""
            claims = list(dict.fromkeys(
                " ".join(claim.split()) for claim in _VERIFY_TAG.findall(answer) if claim.strip()
            )) if self.verification else []
            # A claim already checked in this task keeps its verdict, so restating it can end the turn.
            claims = [claim for claim in claims if claim not in self.verdicts]
            if not calls and not answer.strip():
                raise ServerError("Model returned neither an answer nor a tool call")
            if calls and answer.strip():
                # The words to the user read as the conversation, with later lines under the first.
                words = _VERIFY_TAG.sub(lambda match: match[1], answer).strip()
                self.on_tool(CHAT_MARK + words.replace("\n", "\n" + " " * len(CHAT_MARK)))

            # The challenge has its own requests, but the plan needs at least one more of the turn's.
            challenge = (not claims and self.requests_left >= 1 and self.total_requests_left >= 2
                         and self._first_change(calls))
            leaf = self.tree.append(message)
            defer = "the verification verdict" if claims else "the plan challenge" if challenge else None
            await self._observe(leaf, calls, defer=defer, stalls=self.stalls if self.forks else None)
            if challenge:
                self.tree.save()
                question = await self._challenge(calls)
                self.tree.save()
                if question:
                    # The deferred change stays unmade until the user has specified the request.
                    return question
                continue
            if claims:
                anchor = self.tree.head
                self._progress(phase="Checking claims", verifiers=(0, len(claims)))

                async def checked(number, claim):
                    name = f"Verifier {number}"
                    self._actor(name, f"checking: {_short(claim)}", "work")
                    verdict = await self._verify(anchor, claim, actor=name)
                    self._tick("verifiers")
                    label = verdict[1:].partition("]")[0]
                    self._actor(name, f"{label.lower()}: {_short(claim)}",
                                {"VERIFIED": "good", "FALSE ASSUMPTION": "bad"}.get(label, "quiet"))
                    words = {"VERIFIED": "verified", "FALSE ASSUMPTION": "false"}
                    self._result("claim", name, words.get(label, "unverified"), claim)
                    return verdict

                verdicts = await asyncio.gather(*(checked(number, claim) for number, claim in enumerate(claims, 1)))
                self.verdicts.update(zip(claims, verdicts))
                findings = [f"{claim}\n{verdict}" for claim, verdict in zip(claims, verdicts)]
                for claim, verdict in zip(claims, verdicts):
                    self.on_tool(verdict)
                    self.on_tool(f"Check: {verdict[1:].partition(']')[0].lower()}: {claim}")
                self.tree.append({
                    "role": "user",
                    "content": "Verification results\n\n" + "\n\n".join(findings) + (
                        "\n\nContinue the original task using these findings. Reuse the verdicts for these "
                        "claims. Call the tools for any remaining work, or answer if the task is complete. "
                        "Reissue any deferred calls that are still needed."
                    ),
                })
            elif (self.forks and min(self.requests_left, self.total_requests_left) >= _ACT_ON_REFLECTION
                  # A final answer while a rerun check still fails is a stall too: the model gave up.
                  and (stall := self.stalls.stall() if calls else self.stalls.stopped())):
                self.tree.save()
                await self._reflect(stall)
                reflected = True
                if not calls:
                    self.tree.save()
                    continue
            self.tree.save()
            if not claims and not calls:
                return answer.strip()

        if self.total_requests_left == 0:
            raise TurnLimitError(f"Reached the {self.max_requests}-request total inference budget. "
                                 "Send a follow-up to continue, or raise --max-requests.")
        raise TurnLimitError(f"Reached the {self.max_turns}-request limit before a final answer. Send a follow-up "
                             "such as \"continue\" to go on, or raise --max-turns.", report=await self._limit_report())

    async def _limit_report(self):
        """Ask once more, without tools, where the task stands. The request comes on top of the limit, so the work
        keeps all of its requests. Without a usable reply the turn stops without a report."""
        if self.total_requests_left == 0:
            return None
        self.tree.append({"role": "user", "content": _LIMIT_REPORT_PROMPT})
        self.tree.save()
        self.requests_left = 1
        try:
            message = await self._complete(self._messages(self.tree.head), [])
        except (ServerError, TurnLimitError):
            return None
        finally:
            self.requests_left = 0
        answer = message.get("content")
        if _tool_calls(message) or not isinstance(answer, str) or not answer.strip():
            return None
        return answer.strip()
