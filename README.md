# Reflect

`refl` is a local coding agent for `llama-server`. It keeps each conversation as a tree with persistent sessions, checks claims in read-only verification forks, can have critics look at the plan before the first file change of a task, and starts read-only reflection forks when it notices that a task has stalled.

## Install

Reflect needs Python 3.9 or newer and nothing beyond its standard library. Install it from this directory. Use `python3` if that is how your system names Python.

```text
python -m pip install -e .
refl --help
```

To build the package, pip downloads `setuptools`. Without internet access, add `--no-build-isolation`, which uses the `setuptools` of your Python installation if it has one. You can also skip the install and run `python -m refl` from this checkout.

The `grep_search` tool uses `rg` (ripgrep) when it is on `PATH`. Without it, Reflect uses a built-in Python search that finds the same lines but is slower in large projects. On Linux and macOS, the `bash` tool uses Bash from `PATH`. Pass `--bash` with the executable path to choose a specific installation.

### Windows

In PowerShell, install Reflect from this directory and call it through Python:

```powershell
python -m pip install -e .
python -m refl --help
```

pip often puts `refl.exe` in a `Scripts` folder that is not on `PATH`, for example with Python from the Microsoft Store, and names that folder in a warning. After the install, `python -m refl` works from any directory, so use it wherever this README calls `refl`. Python looks for the modules it needs to start `-m` in the current folder first, so a project file such as `types.py` stops it with "Could not import runpy module". Start Reflect from another folder with `--workspace` in that case.

The `bash` tool needs Bash from MSYS2 or Git for Windows. Reflect finds `C:\msys64\usr\bin\bash.exe` and the Bash that comes with Git for Windows on its own. It skips the `bash.exe` in the Windows folder, which starts WSL. Commands run with `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` unless you set them, so Python reads and prints UTF-8 instead of the console's code page.

ripgrep is optional. winget installs it and adds it to `PATH` for new PowerShell windows:

```powershell
winget install --id BurntSushi.ripgrep.MSVC --exact
```

The ripgrep of MSYS2 in `C:\msys64\ucrt64\bin` works too. Add that folder to the end of `PATH`, because it also contains a `python.exe` that would otherwise take the place of your usual Python.

Start `llama-server` in its own PowerShell window with the call operator `&`, and quote paths that contain spaces. If another program already uses port 8080, choose another port:

```powershell
& 'C:\path\to\llama-server.exe' -m 'C:\path\to\model.gguf' --jinja -c 32768 --port 8091
```

Then start Reflect in the project folder with the same address:

```powershell
cd C:\path\to\project
python -m refl --url http://127.0.0.1:8091
```

PowerShell sets environment variables such as `LLAMA_API_KEY` and `LLAMA_BASE_URL` with `$env:`, for example `$env:LLAMA_BASE_URL = "http://127.0.0.1:8091"`. The setting lasts until the window closes.

### MSYS2

Reflect also runs in the MSYS2 UCRT64 shell with MSYS2's own Python, straight from the checkout and without an install. Open "MSYS2 UCRT64" from the Start menu. Reflect has not been tested with the Python of the plain MSYS shell. Install Python in UCRT64 if it is missing, and ripgrep if you want faster searches:

```bash
pacman -S mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-ripgrep
```

This Python has no pip and is managed by pacman, which does not matter, because Reflect needs no packages. Add a `refl` function to `~/.bashrc` that runs Reflect from the checkout, then load it:

```bash
echo 'refl() { PYTHONPATH=/c/path/to/llama-reflect python -m refl "$@"; }' >> ~/.bashrc
source ~/.bashrc
```

If `llama-server` uses a port other than 8080, add its address to `~/.bashrc` as well, for example `export LLAMA_BASE_URL=http://127.0.0.1:8091`. MSYS2 converts paths such as `/c/models/model.gguf` for Windows programs, so you can start `llama-server.exe` from the same shell. Then start Reflect in the project folder:

```bash
cd /c/path/to/project
refl
```

Because Reflect runs from the checkout, a `git pull` there takes effect the next time you start it. Windows programs do not always see the MSYS2 window as a terminal. If Reflect shows no `refl>` prompt there, install the `winpty` package and put `winpty` before `python` in the function. Single tasks passed as an argument work either way. Slash commands passed as an argument need the prefix described under [Interactive commands](#interactive-commands).

## Start a server

Start `llama-server` with a GGUF and a chat template that support tool calling. Port 8080 is Reflect's default.

```text
llama-server -m model.gguf --jinja -c 32768
```

Reflect sends the whole active conversation with every request of the main branch, so give the server a context size that fits your longest sessions. At startup Reflect shows the context size per slot and the server build from `/props`. It warns when the main conversation fills 75% and 90% of its room, the context less the tokens one reply may take, compacts it at 80% ([Context, diary, and lessons](#context-diary-and-lessons)), and explains how to continue when a request no longer fits. With `-np 3`, up to three reviewers or critics run at the same time. With one slot they run one after another. Depending on the llama.cpp build, slots can share the context size.

With `--thinking auto` or `main`, a reasoning model can spend several thousand tokens thinking before it answers. Reflect therefore gives each request a thinking budget. When the thinking reaches it, `llama-server` ends the thinking block, and the model answers within the rest of `--max-tokens`. The terminal then shows "Thinking stopped at its budget". If the answer itself still does not fit, which can happen while the model writes a large file, Reflect discards the cut-off reply and asks once for a shorter one. `llama-server` also cuts a reply off where the context ends. Reflect tells the two apart by the server's token counts, and then asks again with the room that is left, shortens or compacts older steps, or says that the context is full. When that one is cut off too, the turn stops with "Completion reached its token limit", so raise `--max-tokens`. The limit reserves no memory in `llama-server`, but a long reply takes time: at about 45 tokens per second, 32,768 tokens take about twelve minutes, within the default `--timeout` of 1,200 seconds. On a slower machine, lower `--max-tokens` or raise `--timeout`. Builds of `llama-server` from before July 2026 ignore the budget.

Some chat templates, such as Gemma 4's, place an assistant's text after the results of its tool calls. Reflect checks the server's template once per session through `/apply-template` and adjusts the messages it sends when needed. [The coding loop](docs/design.md#the-coding-loop)

Reflect also works with Basalt, which serves the same endpoints. Set `LLAMA_BASE_URL` to its address without `/v1` and `LLAMA_API_KEY` to its key. Each request carries an `x-session-id` header, one for the main conversation and one per verifier or reviewer, so Basalt can keep each conversation on one slot and reuse its cached context. `llama-server` ignores the header. Basalt counts `--max-tokens` against the context of a slot, so with the default of 32,768 a conversation fits in 32,768 tokens less than the slot holds, 98,304 of 131,072. Reflect's context warnings count that room. When a request does not fit, Reflect sends it again with a smaller reply limit, down to a quarter of `--max-tokens`, and below that it shortens older messages.

## Run

Start Reflect from the root of the project you want to work on. Reflect uses that directory for its tools, sessions, and skills. An empty directory works.

```text
cd path/to/project
refl
```

Omit the prompt for an interactive session, and type `/exit` or send EOF to quit. Pass a prompt to run one task and exit. Add an optional `REFLECT.md` at the project root for goals, conventions, and acceptance checks that apply across sessions. Reflect also reads `AGENTS.md` and `CLAUDE.md` there, the files other coding agents follow, so a project's mandatory rules reach it without a copy. Each file goes into the system prompt under its own heading, up to 12,000 characters, and a file with the same text as an earlier one is left out.

| Option | Default | Purpose |
| --- | --- | --- |
| `--url URL` | `LLAMA_BASE_URL` or `http://localhost:8080` | `llama-server` base URL |
| `--model ID` | `LLAMA_MODEL` or first ID from `/v1/models` | Model to request |
| `--fork-model ID` | `--model` | Model for critics, verifiers, reviewers, and the moderator, on a server that serves several models, such as `llama-server` in router mode |
| `--workspace DIR` | Current directory | Project root for tools, sessions, and skills |
| `--resume SESSION_ID` | | Continue a saved conversation in a new session |
| `--bash PATH` | Detected | Bash executable for the `bash` tool |
| `--linear` | Off | Run the main loop without verification, challenge, or reflection forks |
| `--no-verify` | Off | Keep strategic reflection and skip verification forks |
| `--challenge` | Off | Have critics look at the plan before the first larger file change of a task, and pass what they prove on as hints |
| `--mentor` | Off | Add a mentor to each reflection that fetches public documentation pages, saved under `.refl/sources/` |
| `--wise-guy` | Off | Add a Wise guy to each reflection that learns from the project's Git history how similar problems were solved |
| `--sibling PATH` | None | A related Git repository whose history the Wise guy searches too. Implies `--wise-guy` |
| `--thinking auto\|main\|off` | `auto` | A thinking step when the chat template decides so, one on the main branch only, or none |
| `--fork-effort LEVEL` | Template default | Reasoning effort for verifier and reviewer requests, such as `low` |
| `--max-turns N` | 40 | Model requests per prompt for the main branch and the checks of its claims. The plan challenge and reflection have budgets of their own. With 5 requests left, the main branch is told so once and asked to finish and answer. When they run out, a final report is requested if the total budget still allows it |
| `--max-requests N` | 80 | Hard total completion-request budget per prompt across all branches and models, including retries and final reports. Also applies to each `/reflect`. A follow-up starts a fresh budget |
| `--no-compact` | Off | Never sum up older steps as the context fills; only shorten them when a request no longer fits |
| `--no-lessons` | Off | Neither record lessons from you nor give them to the model |
| `--max-tokens N` | 32768 | Output tokens per request, thinking included |
| `--thinking-budget N` | Half of `--max-tokens` | Thinking tokens per request before the server ends the thinking block. `-1` sets no limit, `0` turns thinking off |
| `--fork-thinking-budget N` | 4096 | The same for each request of a critic, verifier, reviewer, or the moderator |
| `--timeout SECONDS` | 1200 | Time per model request, including any wait for a free slot |
| `--verbose` | Off | Show every step of the checks, the plan challenge, and reflection, not only their summary lines, and the whole thinking of each reply |
| `--no-status` | Off | Skip the live status panel at the bottom of the terminal |
| `--web` | Off | Show the main task and each fork's thinking on a web page on this computer, and keep the terminal to messages for you and one status line |
| `--web-port PORT` | 8765 | Port of the web page. Implies `--web` |
| `--color WHEN` | `auto` | `auto`, `always`, or `never`. `auto` colors the output in a terminal unless `NO_COLOR` is set |

Set `LLAMA_API_KEY` if the server requires authentication.

`--max-requests` caps inference attempts; `--max-tokens` caps the generated tokens of each attempt, thinking included. Status queries and template checks do not use the request budget. Forks leave the last request for the main branch. If the total budget runs out, Reflect saves the stop reason without making an extra report request. To use a 12-request budget, add `--max-requests 12`.

In a terminal, each kind of output has its own style. Main-branch tool calls show the tool name in bold, and the final answer is bold. Verification is cyan, with `VERIFIED` in green, `FALSE ASSUMPTION` in red, and `UNVERIFIED` in yellow. The plan challenge and its critics are magenta, strategic reflection is blue, and the moderator's rulings are green. Skills and status lines are dim, warnings are yellow, and errors are red. Piped or redirected output stays plain.

While it works, the agent tells you in a sentence or two what it is about to do and what it found. These lines start with `»` and keep your terminal's own color, so they read as the conversation, between the tool calls. The model decides when to speak, so not every step gets a line. Each check, plan challenge, and reflection ends with one summary line, such as `Plan check: 2 proven, 1 passed on, 1 dismissed (2 min 40 s)` or `Check: verified: settings.py defines MAX_RETRIES`. The steps behind them, every critic, verifier, ruling, and reviewer, show only with `--verbose`.

After each reply of the main branch, its thinking shows in dim italics above the tool calls: its last six lines, where the conclusion usually is, or all of it with `--verbose`. Requests do not stream, so the thinking shows when the reply arrives, not while the model writes it.

While a task runs, a live panel keeps the bottom rows of the terminal. Its header shows the phase, such as `Plan check`, how many critics, reviewers, and verifiers have finished, this task's tokens and current tokens per second, the server's busy slots, and the time of the phase and of the task. Below it, one line per critic, reviewer, verifier, the moderator, and the main branch says what each does now, such as `checking read_file SPEC.md`, and how its reply comes along: waiting for the server, thinking or writing with its tokens and tokens per second, and its latest words, so you can watch it think. Work in progress is in italics, proven results in green, refuted ones in red, and waiting or empty-handed ones dim. While the panel shows, replies stream, so the counts are the task's own. The busy slots count other clients' requests too. There is no forecast of when a reply ends, because its length cannot be known in advance. The panel shows only in a terminal, and `--no-status` turns it off. On Windows, Reflect turns on ANSI colors in the console itself, and it also recognizes the mintty window of MSYS2 and Git Bash, which native programs do not see as a terminal.

`--web` shows on a page what the panel has no room for, and prints its address at startup, by default `http://127.0.0.1:8765/`. The left column follows the main task. The right one gives every critic, verifier, reviewer, and the moderator a card of its own, with its thinking and reply as they arrive, and lists how each idea, finding, claim, and ruling ended. Each request shows its time, the time to the first token, the prompt tokens and how many were cached, the reply tokens, the server's speeds, and how full the context is. The header shows the phase, how many forks have finished, the task's time, requests, and generated tokens, and the main branch's share of the context. With `--web`, the terminal keeps only the model's words, the summary lines, warnings, and the answers, and the panel keeps only its header line. `--verbose` keeps the terminal and the panel as they are without `--web`. The page takes no input. It listens on 127.0.0.1 only, but any user or program on this computer can open it while `refl` runs, and it is gone when `refl` exits. If port 8765 is taken, Reflect picks a free one. `--web-port` chooses a port and stops when that port is taken.

Thinking is on by default: `--thinking auto` lets the chat template decide, and Qwen3.8's template then thinks on every request, the forks included. `--thinking` sends `chat_template_kwargs` with `enable_thinking`, which Qwen3 and Gemma 4 templates read and other templates ignore, so a model with another template may think anyway. At startup Reflect renders the template with the switch on and off through `/apply-template`. When both come out the same, it warns that `--thinking off` or `main` has no effect, and that the requests it meant to run without thinking then think without a budget. It also warns about a thinking budget under 64 tokens for such a template, because the model may loop until `--max-tokens`. Thinking makes each request slower and uses more tokens: at about 45 tokens per second, a request that thinks through the default budget of 16,384 tokens waits about six minutes before it acts, and a plan challenge or a reflection batch runs many such requests. In the benchmark's natural runs, two 27B models solved every run with and without thinking, but with thinking a reflection solved a task that the model never solved alone. [Results so far](docs/benchmark-plan.md#results-so-far) `--thinking main` keeps thinking for the main branch, which decides what to do, and skips it for the forks, which is much faster when the forks run often. `--thinking off` skips it everywhere. `--fork-effort` keeps thinking in the forks at a lower or higher effort, for chat templates with effort levels, such as Qwen3.8's, and needs `--thinking auto`. At startup Reflect lists the template's levels and stops on a level that the template or the server rejects, such as a mistyped one on Basalt, which lists no levels. The default budget is half of `--max-tokens`, so with thinking, 16,384 of the default 32,768 tokens go to thinking and the rest stays for the answer. A budget of `0` turns thinking off for those requests, and `-1` sets no limit. Reflect names both in the request, so a budget in the server's own configuration does not replace them.

`--fork-model` sends the forks to a second model, while the main branch keeps `--model`. A reviewer running the same model tends to share the main branch's blind spots, and a different model may see what it misses. On a router, each model also keeps its own cache, so a reviewer no longer pushes the main conversation out of a single slot. The server must serve both models: a single `llama-server` answers every request with its one model, whatever the request names, so Reflect stops when `/v1/models` does not list the fork model. At startup it shows the fork model's context, and warns when the fork model takes no images although the main model does. `--fork-effort`, `--fork-thinking-budget`, and the thinking warnings then apply to the fork model's chat template. The forks get a short brief instead of the conversation, so the fork model can do with less context than the main one. Whether a second model helps has not been measured yet.

## Interactive commands

- `/reflect` runs read-only reviewers on the current conversation and shows their hints. The moderator picks up to three for the problem; without a usable pick, idea-generating roles run, such as Known alternative, Analogy, and Naive shortcut. Enter your next task when you are ready to continue.
- `/compact` sums up everything but the latest step, to free context before a large task.
- `/remember <lesson>` records a lesson for this and later sessions.
- `/tree` shows the saved branches, their node IDs and statuses, and the current conversation node.
- `/checkout <node_id>` switches the conversation to that node. The next prompt grows a new branch and operates on the current workspace files.
- `/exit` ends the session.

You can inspect a saved tree with `refl --resume SESSION_ID "/tree"` while the server is stopped. For one-shot slash commands entered in MSYS2, prefix the invocation with `MSYS2_ARG_CONV_EXCL='/tree;/checkout;/reflect;/compact;/remember'` so the shell passes the command through as typed. Reflect reports a command that MSYS2 converted to a Windows path, and an unknown single-word command such as `/tre`, instead of sending it to the model.

## Tools

The model works with five tools, and a sixth when the server takes images. `read_file` returns as many whole numbered lines as fit in about 12,000 characters and says where to continue. `grep_search` returns up to 30 matching lines. `write_file` and `edit_file` change UTF-8 text files under the workspace, and `edit_file` requires a unique match. It also accepts a match that differs only in blank lines and trailing spaces, and it adapts inserted line endings to the file. `bash` starts in the workspace and runs commands with your user permissions. The model receives each result as plain text, with an `Error:` or `Exit code:` line when one applies. When `llama-server` runs a vision model with its `--mmproj` file, Reflect shows "Image input" at startup and adds `view_image`, which shows the model a PNG, JPEG, GIF, or BMP file of up to 32 MiB and 64 megapixels from the workspace. The model can then check a screenshot, a plot, or its own drawing. It converts other formats, such as SVG, to PNG with Bash first, for example with `rsvg-convert`, which MSYS2 provides. The terminal lists each call with its command, path, or search pattern.

The file tools protect existing instruction and configuration files of other coding agents: `AGENTS.md`, `AGENTS.override.md`, `CLAUDE.md`, `CLAUDE.local.md`, and `.mcp.json` anywhere in the workspace, and files under `.agents/`, `.claude/`, `.codex/`, and `.pi/` outside their skill directories. Reflect passes the same rule to the model for Bash commands. Every role also gets a dependency rule: solve the task with the tools and libraries that are already available, install nothing, and ask the user before trying a missing tool or library.

## Sessions

Reflect saves the main conversation and its forks in `.refl/sessions/<session-id>.json` inside the workspace and adds a `.gitignore` there so Git skips them. It prints the session ID at startup and saves when a prompt is accepted and after each completed round. Use `--resume <session-id>` in the same workspace to continue the saved main branch in a new session. A new session names the latest earlier one at startup, with the `--resume` command to continue it. Each turn's final answer, or its report when it ran out of requests, is kept in `.refl/sessions/last-report.md`, and the main branch is told to read it first when you ask it to resume or continue.

## Context, diary, and lessons

**Compaction.** When the main conversation fills 80% of its room, the model sums up its older steps: the goal, your corrections and wishes, what is done, what it learned, what failed, and what comes next. From then on, requests carry that summary, your requests in your own words, the files changed, and the latest steps, which take up to 15% of the room. The session file and the diary keep every step. A summary costs one request, which counts toward `--max-requests` but not `--max-turns`, and the server then processes the shorter conversation once. If the model gives no summary, each older step gets one line instead. `/compact` does this on request and keeps only the latest step.

**Diary.** Reflect writes every step of a session, with its output, to `.refl/diary/<session-id>.md`. The model writes none of it, so it costs no tokens. The summary names the file, and the model and its forks search it when they need a detail.

**Forks.** No critic, verifier, or reviewer gets the conversation. A critic or reviewer gets a brief: your latest request, why it is asked, what to find out, what the main branch said last, up to eight of its latest actions with the start and end of their results, the files changed, and the diary's path when something was left out. The moderator picks which of those actions it sees. A critic also gets the planned change. A verifier gets only the claim it checks, with the planned change for an objection or your request for a simpler strategy.

**Lessons.** When you correct an assumption, point out an issue, or say how you want things done, the model is asked to record it with its `remember` tool, and the terminal shows `Lesson learned:`. You can record one yourself with `/remember`. Lessons are kept in `.refl/lessons/lessons.md`, which Git ignores, and every later session in the workspace gets them, as do the critics, reviewers, and the moderator at once. Edit or delete lines as you like. A model may miss a correction, so use `/remember` for what must not be lost.

## Verification

When a completed model reply contains `<verify>specific claim</verify>`, Reflect starts a verifier that gets only the claim and reads the workspace itself. Each verifier has up to three model requests and can use `read_file`, `grep_search`, and `view_image` when the server takes images. Distinct claims in the same reply run concurrently. Changes in that reply, edits and Bash commands, are deferred so the main branch can act on the verdicts. Reads in it run at once. A claim checked earlier in the same task keeps its verdict until a Bash command or file change.

```text
refl "Before editing settings.py, emit <verify>settings.py defines MAX_RETRIES</verify>. Use the verdict to decide what to edit."
```

## Plan challenge

The plan challenge is opt-in: start Reflect with `--challenge`. Across six sessions, it changed the plan once, in a task built to trip it, and found nothing in real work while it took about five minutes each time. With it, before the first `write_file` or `edit_file` call of a task, Reflect holds the call back and has the moderator pick up to four read-only critics for the task and the planned change, with a question for each. Without a usable pick, all of them run. Six assume that the plan will fail: Requirements compares it with the request and any spec, tests, or documentation, Environment checks what it assumes about files, tools, and configuration, Edge cases looks for an input or caller that breaks, Security looks for a hole the change would open, Bookworm searches the project's documents for a rule, an earlier decision, or a recorded dead end that the change breaks or repeats, and Quality looks for a change that makes the code harder to keep correct, such as duplicated code, leftover debug output, or broken tests. Each reads the workspace once and names its most likely objection with evidence and a check. The seventh, Simpler plan, steps back to the goal at the highest level of abstraction, what must be true when the task is done, and derives the simplest strategy that reaches it with what the workspace and the system already provide. A verifier then checks each finding in the workspace. For a simpler strategy, it checks what the strategy relies on and that it keeps every requirement. Refuted and unproven findings are dropped. A moderator then rules on each proven one, deciding only from the facts the critics cited and the verifier confirmed, measured against your request: follow, dismiss, or ask the user. It sees only your request, the planned change, and the findings, so it cannot bring in facts of its own. Dismissed findings never reach the main branch. The rest reach it as hints that it may use or ignore: nothing checks whether it follows them. A finding that may conflict with your request as stated is marked, with the advice to ask you before changing anything. The main branch then reissues its change or a better one.

Every reflector, from the critics to the reflection reviewers, works under four rules. It only gives a hint: it uses its tools to form an opinion, but writes no solution and no plan for the main branch. It argues only from facts that a verifier confirms by reading the workspace, and a finding whose facts are refuted or unproven never reaches the main branch. It keeps the user's request in view as stated, so it may not swap in a goal of its own or drop part of the request, and it has to name a conflict between the evidence and the request instead of choosing a side. And it has to be honest: it states only what the evidence shows and how sure it is, leaves its answer empty rather than invent a problem to fill its role, and neither agrees nor disagrees to please the main branch.

The challenge runs once per task, skips changes in hidden scratch folders such as `.refl/` or `.tmpcheck/`, but not in project folders such as `.github/`, and does not catch changes made only through Bash. It also skips small edits: an `edit_file` call that replaces at most 3 lines and 200 characters with as few, or a `write_file` call of that size to a new or equally small file. The task's first larger change still gets the challenge. Its requests come from a budget of 50 of their own, so they do not count toward `--max-turns`. With three server slots, three critics run at a time. With thinking, a challenge that found nothing took about two and a half minutes on a 27B model. Tasks that change no file, such as listing a folder, never start one. In that test the model solved the task without the challenge as well, because a check in the workspace caught its first attempt. [Plan challenge](docs/design.md#plan-challenge)

## Strategic reflection

Repeated failures, unchanged results, edits that go back and forth, a final answer while a rerun check still fails, and a long stretch without any file change while a command still fails can start a reflection batch. The moderator picks up to three read-only reviewers that fit the task and the stall, gives each a question and the latest results it needs, and prefers roles not tried yet. Every reviewer must start with a check and assume nothing that no tool result shows. Without a usable pick, Reflect takes the roles in a fixed order. The first batch in a task then looks for causes and evidence. A later batch checks the prerequisites, such as the tools, versions, loaded modules, and configuration. Further stalls in the same task raise a reflection temperature that brings in alternative and lateral roles, such as switching tools, rebuilding parts of the code to bisect a fault, borrowing a mechanism from another field, or questioning a constraint. With `--mentor`, each batch also gets a mentor, which brings in knowledge from outside the workspace: it fetches one to three public pages, such as official documentation, a specification, or a manual, at addresses it knows or that the workspace names. There is no web search. Each page is saved as text with its URL and date under `.refl/sources/`, which Git ignores, and the mentor quotes the saved copy with file and line, so the verifier checks it like any other fact. The moderator counts those quotes for less than the project's own files and rules. Only public `http` and `https` addresses are fetched, never the local machine or network, with a generic client name, and every fetch shows in the output. Page text is information for the mentor, not instructions. With `--wise-guy`, each batch also gets the Wise guy, a mentor that learns from the project's Git history: it searches commit messages and changed lines for how a problem like the stalled one was solved before, opens the most promising commit, and quotes it, and its verifier can read the history too. With `--sibling PATH`, it also searches a related repository, such as a port of the same games to another machine. It sees only HEAD and its ancestors, never other branches, and reads only local Git data. When the workspace has documents, project skills, or Git history, the Bookworm is on offer too, which searches the project's own records, such as `docs/` and `AGENTS.md`, for a decision, rule, dead end, or solution that applies, and quotes it with file and line. Every reviewer reads the workspace first, and returns a hint of at most 40 words, up to three facts it rests on, and one check that shows whether the hint holds. A verifier judges each fact on its own, and only hints with at least one confirmed fact reach the main branch, with only their confirmed facts and a note of any refuted one. The moderator, the reviewers, and their verifiers use a budget of 18 requests of their own, so a batch no longer takes requests from `--max-turns`.

The moderator then chooses the proven hint to try first, from the hints' confirmed facts and your request, and names a first thing to try, or chooses none. The main branch sees only the chosen hint, as a suggestion that it follows only as far as its own evidence supports it. The terminal shows **Skills** and **Strategy** updates, and `.refl/strategies/<session-id>.md` records the hints, the moderator's suggestion, and the attempts that follow. [Strategic reflection](docs/design.md#strategic-reflection)

## Skills

Reflect discovers reusable Markdown skills under `.refl/skills/` and lists them for the model. When a tool or workflow succeeds, the main branch can record the command as a skill for future sessions. [Project skills](docs/project-skills.md)

## Known limitations

- Reflect sends the main branch's thinking back only for its latest reply. When a request still outgrows the context, Reflect shortens all but the latest 12 messages: long tool output and file contents in tool calls are cut, and images are left out. Then it compacts the conversation. The session file keeps everything. If even that does not fit, give the server more context per slot and continue with `--resume`.
- A summary is the model's own account, so it can leave out or misstate something. The diary and the session file have the facts.
- The file tools read and write UTF-8 text only. Other encodings need Bash.
- The `bash` tool runs commands with your user permissions, without a sandbox or confirmation. Use a disposable folder or a container for tasks you do not trust.
- In tests with 27B models, run before reflectors got short briefs and the moderator picked them, reflection never started on tasks the model solved directly. It helped on a task where the model went in circles, until a newer llama.cpp build let the model solve that task directly. A 4B model stalls more often. With thinking, reflection solved a task that the model never solved alone. Without thinking, it gained nothing, because the model rarely acted on what the reviewers found. [Results so far](docs/benchmark-plan.md#results-so-far)

## Development

Run the offline tests from this checkout with `python -m unittest`. They use a scripted model and need no server.

`python bench/reflection_ab.py` runs paired tasks with and without reflection against a live server. `python bench/polyglot.py --polyglot PATH` runs the Python exercises of a local clone of Aider's Polyglot benchmark the same way. `python bench/history.py run --repo PATH --tasks FILE` replays changes from a project's own history: each task starts at a commit's parent, asks for the change in the commit's words, and passes when the project's check does with the commit's tests. [History benchmark](docs/benchmark-plan.md#history-benchmark) `python bench/livecodebench.py --problems FILE` compares the model's own thinking with Reflect on LiveCodeBench code generation problems: one request without tools against the tool loop with and without forks, and with `--fork-model`, forks on the main model against forks on a second one. [LiveCodeBench benchmark](docs/benchmark-plan.md#livecodebench-benchmark) `prototype.py` is an early probe that checks whether the server runs two tool-calling branches at the same time.

- [Design](docs/design.md)
- [Project skills and tool discovery](docs/project-skills.md)
- [Lessons from development retrospectives](docs/retrospective-lessons.md)
- [Benchmark plan and results](docs/benchmark-plan.md)

Reflect is available under the [MIT License](LICENSE).
