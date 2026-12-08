import argparse
import asyncio
import os
import re
import sys
from pathlib import Path


from . import style
from .statusbar import StatusBar, wanted
from .client import LlamaClient, ServerError, ServerProperties
from .transport import HttpClient
from .context import FORK_HISTORY
from .engine import THINKING_MODES, Engine, SYSTEM_PROMPT, TurnLimitError
from .tools import WorkspaceTools
from .tree import ConversationTree
from .webview import DEFAULT_PORT, WebView


# The live status panel of the running task, if the terminal has room for one.
_PANEL = None
# The web page of the run, with --web.
_WEB = None
_TREE_COMMANDS = {"/tree", "/checkout"}
_COMMANDS = _TREE_COMMANDS | {"/reflect", "/compact", "/remember", "/exit"}
_SLASH_WORD = re.compile(r"/[A-Za-z][\w-]*")
# MSYS2 rewrites a leading-slash argument such as /tree into C:/Program Files/Git/tree.
_MSYS_COMMAND = re.compile(r"[A-Za-z]:[\\/](?:[^\n]*[\\/])?(tree|checkout|reflect|compact|remember|exit)(?:\s+[^\n]*)?")
# A model whose template has no thinking switch may start a new thinking block each time the server ends one. With
# Inkling-2-Mini, budgets of 0, 1, and 16 tokens made a short question loop until --max-tokens, while 64 answered.
_MIN_SWITCHLESS_BUDGET = 64


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _thinking_budget(value):
    number = int(value)
    if number < -1:
        raise argparse.ArgumentTypeError("expected -1 or a token count of 0 or more")
    return number


def _port(value):
    number = int(value)
    if not 0 <= number <= 65535:
        raise argparse.ArgumentTypeError("expected a port from 0 to 65535")
    return number


def _status(message):
    if _WEB is not None:
        _WEB.message(message)
    if not style.show_details and style.is_detail(message):
        return
    text = style.err.event(message if style.show_details else style.brief(message))
    if _PANEL is not None:
        _PANEL.write(text)
    else:
        print(text, file=sys.stderr, flush=True)


def _event(message):
    """Print one of the engine's messages. While the web view shows them all, the terminal keeps only those for
    the user, unless --verbose asks for the rest."""
    if _WEB is None or style.show_details or style.is_for_user(message):
        _status(message)
    else:
        _WEB.message(message)


async def _slot_stats(server, *models):
    groups = await asyncio.gather(*(server.slot_stats(model) for model in dict.fromkeys(models)))
    return [slot for group in groups for slot in group]


async def _with_panel(engine, work):
    """Run `work` with the live status panel, which polls the server's /slots for the model's pace."""
    if _PANEL is None:
        return await work
    _PANEL.start()
    poller = asyncio.create_task(_PANEL.poll(
        lambda: _slot_stats(engine.server, engine.model, engine.fork_model)))
    try:
        return await work
    finally:
        poller.cancel()
        try:
            await poller
        except asyncio.CancelledError:
            pass
        _PANEL.stop()


def _sibling(path):
    """A --sibling path: an existing Git repository with at least one commit."""
    from .githistory import is_repository
    resolved = Path(path).expanduser().resolve()
    if not is_repository(resolved):
        raise argparse.ArgumentTypeError(f"{path} is not a Git repository with commits")
    return resolved


def _check_fork_effort(effort, properties, template="chat template"):
    """Stop on a level the chat template rejects, and warn about one that is not among its levels."""
    if effort is None or properties.effort_levels is None:
        return
    levels = ", ".join(properties.effort_levels)
    if effort in (properties.rejected_efforts or []):
        raise ValueError(f"The {template} rejects --fork-effort {effort}. Its levels are {levels}.")
    if not properties.effort_levels:
        _status(f"The {template} has no reasoning effort levels, so --fork-effort {effort} has no effect.")
    elif effort not in properties.effort_levels:
        _status(f"--fork-effort {effort} is not one of the {template}'s levels ({levels}), so the template "
                f"treats it like one of them or like its default.")


async def _check_thinking(server, model, args, fork_model=None):
    """Warn about thinking settings that cannot work because a chat template has no thinking switch."""
    def small(flag, value, used):
        return f"{flag} {value}" if used and value is not None and 0 <= value < _MIN_SWITCHLESS_BUDGET else None

    main_budget = small("--thinking-budget", args.thinking_budget, args.thinking != "off")
    fork_budget = small("--fork-thinking-budget", args.fork_thinking_budget, args.thinking == "auto")
    if fork_model in (None, model):
        # --thinking off asks every request to skip thinking, and --thinking main only the forks.
        checks = [(model, "chat template", args.thinking != "auto",
                   "the model" if args.thinking == "off" else "the forks", [main_budget, fork_budget])]
    else:
        checks = [(model, "main model's chat template", args.thinking == "off", "the main branch", [main_budget]),
                  (fork_model, "fork model's chat template", args.thinking != "auto", "the forks", [fork_budget])]
    for name, template, mode, who, budgets in checks:
        budgets = " and ".join(budget for budget in budgets if budget)
        # With the default settings, there is nothing to warn about and no need to ask the server.
        if not (mode or budgets) or await server.has_thinking_switch(name) is not False:
            continue
        if mode:
            _status(f"The {template} has no thinking switch, so --thinking {args.thinking} has no effect: {who} "
                    f"may think anyway, and without a thinking budget.")
        if budgets:
            _status(f"The {template} has no thinking switch, so with {budgets} the model may loop until "
                    f"--max-tokens. Use at least {_MIN_SWITCHLESS_BUDGET} tokens, or the default.")


async def _fork_setup(server, model, args, properties):
    """Return the forks' model ID and its properties: --fork-model if it names another model, else the main one."""
    fork_model = args.fork_model
    if fork_model is None or fork_model == model:
        return model, properties
    # A single llama-server answers every request with its one model, whatever the request names. So a fork model
    # it does not list would silently be the main model.
    try:
        listed = await server.models()
    except ServerError as error:
        _status(f"Model list unavailable ({error}), so --fork-model {fork_model} is used unchecked")
    else:
        if fork_model not in listed:
            names = ", ".join(str(name) for name in listed) or "none"
            raise ValueError(f"The server does not list --fork-model {fork_model}. Its models: {names}. Two models "
                             f"need a server that serves both, such as llama-server in router mode.")
    _status(f"Fork model: {fork_model}")
    try:
        fork_properties = await server.properties(fork_model)
    except ServerError as error:
        _status(f"Fork model properties unavailable ({error})")
        return fork_model, ServerProperties()
    size, main_size = fork_properties.context_size, properties.context_size
    if size:
        _status(f"Fork model context: {size:,} tokens per slot")
    if size and main_size and size < main_size:
        _status(f"The fork model holds fewer tokens of context than the main model's {main_size:,}, so reviewers that "
                f"see the whole conversation get older messages shortened sooner.")
    if properties.vision and not fork_properties.vision:
        _status("The fork model has no image input, so the forks get a note in place of images.")
    return fork_model, fork_properties


def _tolerant_output(stream):
    """Escape characters the console encoding cannot represent instead of failing."""
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")


def _check_command(command, argument):
    if not argument and command not in _COMMANDS and _SLASH_WORD.fullmatch(command):
        raise ValueError(f"Unknown command {command}. Use /reflect, /compact, /remember <lesson>, /tree, "
                         f"/checkout <node_id>, or /exit.")


def _open_tree(root, resume, *, persist=True):
    folder = root / ".refl" / "sessions"
    earlier = sorted(folder.glob("*.json")) if resume is None and folder.is_dir() else []
    tree = ConversationTree(folder, SYSTEM_PROMPT, resume=resume, persist=persist)
    if persist:
        _status(f"Session: {tree.path.stem}")
        # Session names start with their time, so the last one by name is the latest. Without this hint, a model
        # asked "So?" in a new session spent seven requests reading raw session logs to find the earlier work.
        if earlier:
            _status(f"Latest earlier session: {earlier[-1].stem}. Continue it with --resume {earlier[-1].stem}")
    return tree


def _split_prompt(prompt):
    parts = prompt.split(maxsplit=1)
    return parts[0], parts[1] if len(parts) == 2 else ""


def _tree_command(tree, command, argument):
    if command == "/tree":
        if argument:
            raise ValueError("Usage: /tree")
        print(tree.render(), flush=True)
        return

    try:
        node_id = int(argument)
    except ValueError as error:
        raise ValueError("Usage: /checkout <node_id>") from error
    tree.checkout(node_id)
    _status(f"Conversation switched to node {node_id}. The next task uses the current workspace files.")


async def _task(engine, prompt, work):
    """Run one task with the status panel, and mark where it starts and ends on the web view."""
    if _WEB is not None:
        _WEB.task(prompt)
    try:
        result = await _with_panel(engine, work)
    except BaseException as error:
        if _WEB is not None:
            _WEB.finished(str(error) or "interrupted")
        raise
    if _WEB is not None:
        _WEB.finished()
    return result


async def _submit(engine, prompt):
    command, argument = _split_prompt(prompt)
    _check_command(command, argument)
    if command in _TREE_COMMANDS:
        _tree_command(engine.tree, command, argument)
        if command == "/checkout":
            engine.track_strategy = False
    elif command == "/reflect":
        if argument:
            raise ValueError("Usage: /reflect")
        await _task(engine, prompt, engine.reflect())
    elif command == "/compact":
        if argument:
            raise ValueError("Usage: /compact")
        await _task(engine, prompt, engine.compact())
    elif command == "/remember":
        if not argument:
            raise ValueError("Usage: /remember <lesson>")
        if "error" in (result := engine.remember(argument)):
            raise ValueError(result["error"])
    elif command == "/exit":
        raise ValueError("Usage: /exit")
    else:
        try:
            print(style.out.answer(await _task(engine, prompt, engine.respond(prompt))), flush=True)
        except TurnLimitError as error:
            if error.report:
                print(style.out.answer(error.report), flush=True)
            raise


async def _run(args):
    root = args.workspace.resolve()
    if not root.is_dir():
        raise ValueError(f"Workspace directory does not exist: {root}")
    if args.prompt is not None:
        command, argument = _split_prompt(args.prompt)
        _check_command(command, argument)
        if command == "/exit":
            if argument:
                raise ValueError("Usage: /exit")
            return
        if command in _TREE_COMMANDS:
            tree = _open_tree(root, args.resume, persist=False)
            _tree_command(tree, command, argument)
            if command == "/checkout":
                _status(f"Session: {tree.path.stem}")
            return
    workspace = WorkspaceTools(root, bash=args.bash)
    if args.bash and workspace.bash_executable is None:
        raise ValueError(f"Bash executable not found: {args.bash}")

    key = os.environ.get("LLAMA_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    server = LlamaClient(HttpClient(args.url, headers=headers, timeout=args.timeout))
    await server.check_health()
    model = args.model or await server.default_model()
    _status(f"Model: {model}\nWorkspace: {root}")
    try:
        properties = await server.properties(model)
    except ServerError as error:
        properties = ServerProperties()
        _status(f"Server properties unavailable ({error})")
    else:
        _status(f"Context: {properties.context_size:,} tokens per slot" if properties.context_size
                else "Context size unavailable")
    if properties.build:
        _status(f"Server build: {properties.build}")
    if properties.effort_levels:
        _status(f"Reasoning effort levels: {', '.join(properties.effort_levels)}")
    if properties.vision:
        _status("Image input: the model can look at images with view_image")
    fork_model, fork_properties = await _fork_setup(server, model, args, properties)
    try:
        slots = await _slot_stats(server, model, fork_model)
        busy = sum(slot.get("is_processing") is True for slot in slots)
        _status(f"Slots: {busy}/{len(slots)} busy")
    except ServerError as error:
        _status(f"Slot status unavailable ({error})")
    _check_fork_effort(args.fork_effort, fork_properties,
                       "chat template" if fork_model == model else "fork model's chat template")
    await _check_thinking(server, model, args, fork_model)

    global _PANEL, _WEB
    web = args.web or args.web_port is not None
    if not args.no_status and wanted(sys.stderr):
        _PANEL = StatusBar(sys.stderr, True, styled=style.err.enabled, brief=web and not args.verbose)
    if web:
        _WEB = WebView(args.web_port)
        _status(f"Web view: {_WEB.url}")
    try:
        await _converse(args, server, model, workspace, properties, fork_model, fork_properties)
    finally:
        if _WEB is not None:
            _WEB.close()
            _WEB = None


async def _converse(args, server, model, workspace, properties, fork_model, fork_properties):
    """Run the prompt, or the interactive loop, in a new or resumed session."""
    tree = _open_tree(workspace.root, args.resume)
    if _WEB is not None:
        context = {name: size for name, size in ((model, properties.context_size),
                                                  (fork_model, fork_properties.context_size)) if size}
        _WEB.describe(model=model, fork_model=fork_model, workspace=str(workspace.root), session=tree.path.stem,
                      context=context, max_turns=args.max_turns, max_requests=args.max_requests)
    progress = [report for report in (_PANEL and _PANEL.progress, _WEB and _WEB.progress) if report]

    def on_progress(**fields):
        for report in progress:
            report(**dict(fields))

    engine = Engine(server, model, workspace, tree, args.max_turns, args.max_tokens, _event,
                    max_requests=args.max_requests,
                    forks=not args.linear, verification=not args.no_verify, challenge=args.challenge,
                    mentor=args.mentor, wise_guy=args.wise_guy, sibling=args.sibling,
                    thinking=args.thinking,
                    thinking_budget=args.thinking_budget, fork_effort=args.fork_effort,
                    fork_thinking_budget=args.fork_thinking_budget,
                    context_size=properties.context_size, vision=properties.vision is True,
                    fork_model=fork_model, fork_vision=fork_properties.vision is True,
                    on_progress=on_progress if progress else None, watch=_WEB,
                    compact=not args.no_compact, fork_context_size=fork_properties.context_size,
                    fork_history=args.fork_history if args.fork_history >= 0 else None, learn=not args.no_lessons)
    if args.prompt is not None:
        await _submit(engine, args.prompt)
        return

    interactive = sys.stdin.isatty()
    if interactive:
        _status("Enter a task or use /reflect, /compact, /remember <lesson>, /tree, /checkout <node_id>, or /exit.")
    while True:
        try:
            prompt = input("refl> " if interactive else "").strip()
        except EOFError:
            return
        if prompt == "/exit":
            return
        if prompt:
            try:
                await _submit(engine, prompt)
            except (ServerError, TurnLimitError, ValueError) as error:
                if not interactive:
                    raise
                _status(f"refl: {error}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="refl", description="Local coding agent for llama-server")
    parser.add_argument("prompt", nargs="?", help="one task or slash command (omit for interactive mode)")
    parser.add_argument("--url", default=os.environ.get("LLAMA_BASE_URL", "http://localhost:8080"),
                        help="llama-server base URL (default: http://localhost:8080)")
    parser.add_argument("--model", default=os.environ.get("LLAMA_MODEL"),
                        help="model ID (default: LLAMA_MODEL or first ID from /v1/models)")
    parser.add_argument("--fork-model", metavar="ID",
                        help="model ID for critics, verifiers, reviewers, and the moderator, on a server that serves "
                             "several models, such as llama-server in router mode (default: --model)")
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="workspace root (default: current directory)")
    parser.add_argument("--resume", metavar="SESSION_ID", help="continue a saved conversation in a new session")
    parser.add_argument("--bash", help="Bash executable (default: detect Bash)")
    parser.add_argument("--linear", action="store_true", help="run the main tool loop with all kinds of forks disabled")
    parser.add_argument("--no-verify", action="store_true",
                        help="disable verification forks and keep strategic reflection")
    parser.add_argument("--challenge", action="store_true",
                        help="have critics challenge the plan before the first larger file change of a task, with a "
                             "moderator ruling on what they prove (default: off)")
    parser.add_argument("--mentor", action="store_true",
                        help="add a mentor to each reflection that fetches public documentation pages, saved under "
                             ".refl/sources/ (default: off)")
    parser.add_argument("--wise-guy", action="store_true",
                        help="add a Wise guy to each reflection that learns from the project's Git history how "
                             "similar problems were solved (default: off)")
    parser.add_argument("--sibling", metavar="PATH", type=_sibling,
                        help="a related Git repository whose history the Wise guy searches too; implies --wise-guy")
    parser.add_argument("--thinking", choices=THINKING_MODES, default="auto",
                        help="auto: the chat template decides, and Qwen3.8's thinks on every request; main: think on "
                             "the main branch only; off: ask the chat template to skip thinking (default: auto)")
    parser.add_argument("--fork-effort", metavar="LEVEL",
                        help="reasoning effort for verifier and reviewer requests, such as low; the chat template "
                             "lists its levels at startup (default: the template's default)")
    parser.add_argument("--max-turns", type=_positive_int, default=40,
                        help="model requests per prompt for the main branch and the checks of its claims; the plan "
                             "challenge and reflection have budgets of their own (default: 40)")
    parser.add_argument("--max-tokens", type=_positive_int, default=32768,
                        help="output tokens per completion, thinking included (default: 32768)")
    parser.add_argument("--max-requests", type=_positive_int, default=80,
                        help="total completion requests per prompt across all branches, including retries and "
                             "final reports (default: 80)")
    parser.add_argument("--thinking-budget", type=_thinking_budget, metavar="N",
                        help="thinking tokens per request before the server ends the thinking block; -1 sets no "
                             "limit (default: half of --max-tokens)")
    parser.add_argument("--fork-thinking-budget", type=_thinking_budget, metavar="N",
                        help="thinking tokens per request of a critic, verifier, reviewer, or the moderator; -1 sets "
                             "no limit (default: 4096, or the main budget if that is smaller)")
    parser.add_argument("--timeout", type=_positive_int, default=1200,
                        help="model request timeout in seconds (default: 1200)")
    parser.add_argument("--verbose", action="store_true",
                        help="show every step of the checks, the plan challenge, and reflection, not only their "
                             "summary lines")
    parser.add_argument("--no-compact", action="store_true",
                        help="never sum up the older steps as the context fills; only shorten them when a request "
                             "no longer fits")
    parser.add_argument("--fork-history", type=_thinking_budget, default=FORK_HISTORY, metavar="TOKENS",
                        help="older conversation that critics, verifiers, and reviewers get whole; beyond it they "
                             "get one line per older step and the diary (default: %(default)s; -1 for all of it)")
    parser.add_argument("--no-lessons", action="store_true",
                        help="neither record lessons from you in .refl/lessons/ nor give them to the model")
    parser.add_argument("--web", action="store_true",
                        help="show the main task and each fork's thinking on a web page on this computer while "
                             "refl runs, and keep the terminal to messages for you and one status line")
    parser.add_argument("--web-port", type=_port, metavar="PORT",
                        help=f"port of that page, which implies --web (default: {DEFAULT_PORT}, or a free port "
                             f"while that one is taken)")
    parser.add_argument("--no-status", action="store_true",
                        help="skip the live status panel at the bottom of the terminal while a task runs")
    parser.add_argument("--color", choices=style.COLOR_MODES, default="auto",
                        help="color the output: auto styles it for a terminal unless NO_COLOR is set (default: auto)")
    args = parser.parse_args(argv)
    if args.prompt is not None and not args.prompt.strip():
        parser.error("prompt must be nonempty")
    if args.fork_effort == "none":
        parser.error("use --thinking main to skip thinking in the forks")
    if args.fork_effort is not None and args.thinking != "auto":
        parser.error(f"--fork-effort needs --thinking auto, because the forks skip thinking with --thinking "
                     f"{args.thinking}")
    if args.prompt is not None and (mangled := _MSYS_COMMAND.fullmatch(args.prompt.strip())):
        parser.error(
            f"the prompt looks like /{mangled[1]} rewritten as a Windows path by MSYS2. Set "
            "MSYS2_ARG_CONV_EXCL='/tree;/checkout;/reflect;/compact;/remember' for one-shot slash commands, as "
            "described in the README."
        )
    for stream in (sys.stdout, sys.stderr):
        _tolerant_output(stream)
    style.configure(args.color, details=args.verbose)
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        _status(f"refl: {error}")
        return 1
    return 0
