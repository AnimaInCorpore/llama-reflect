"""Compare the model's own thinking with Reflect on LiveCodeBench code generation problems.

The problems come from a JSONL file of https://huggingface.co/datasets/livecodebench/code_generation_lite,
such as test6.jsonl, the 175 problems of release v6. Each problem runs under each configuration ("arm"):

  plain    one request with LiveCodeBench's own prompt: the model thinks and answers with the program
  linear   Reflect's tool loop without forks, like `refl --linear`
  reflect  the tool loop with strategic reflection, like `refl --no-verify`
  full     the tool loop with verification and reflection, like plain `refl`
  reflect-fork, full-fork
           `reflect` and `full` with the forks on --fork-model, like `refl --fork-model`

`plain` is what the model does alone. `linear` adds the tools, so the model can run its program against the
examples of the statement and repair it. `reflect` and `full` add Reflect's forks. Comparing `plain` with
`linear` shows what the tool loop adds, and `linear` with `full` what the forks add. Comparing `full` with
`full-fork` shows what a second model adds to the forks, on a server that serves both, such as a router.

All arms get the same statement, the same thinking budget per request, and the same grading: the public and
hidden tests of the problem, each within --test-timeout, compared as LiveCodeBench's grader compares them.
The Reflect arms start in an empty workspace and save the program as solution.py. The scores are not
comparable to LiveCodeBench's leaderboard, which grades with its own runner and sampling settings.

    python bench/livecodebench.py --problems test6.jsonl --list
    python bench/livecodebench.py --problems test6.jsonl --difficulty medium hard --sample 20 --seed 1
    python bench/livecodebench.py --problems test6.jsonl --ids abc387_f 3708 --arms plain full
    python bench/livecodebench.py --problems test6.jsonl --sample 20 --out RESULTS_DIR
    python bench/livecodebench.py --problems test6.jsonl --sample 10 --model inkling2 --fork-model qwen38 \
        --arms full full-fork

A run with --out continues an earlier one: it skips every problem and arm that RESULTS_DIR already holds.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
import time
import zlib
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reflection_ab import ARMS, THINKING_MODES, Task, api_headers, run_arm, task_env  # noqa: E402

from refl.client import LlamaClient, ServerError  # noqa: E402
from refl.engine import default_thinking_budget  # noqa: E402
from refl.transport import HttpClient  # noqa: E402

PLAIN = "plain"
# Arms that run another arm with the forks on --fork-model.
FORK_ARMS = {"reflect-fork": "reflect", "full-fork": "full"}
DIFFICULTIES = ("easy", "medium", "hard")
SOLUTION = "solution.py"

# LiveCodeBench's generic prompt, from lcb_runner/prompts/code_generation.py.
_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
           "generate a correct Python program that matches the specification and passes all tests.")
_WITH_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your "
                 "code within delimiters.")
_WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
                    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
                    "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")

# The imports that LiveCodeBench's grader puts in front of every program, from lcb_runner/evaluation/testing_util.py.
_MODULES = ("string re datetime collections heapq bisect copy math random statistics itertools functools operator "
            "io sys json").split()
_IMPORTS = ("".join(f"from {name} import *\n" for name in [*_MODULES, "builtins", "typing"])
            + "".join(f"import {name}\n" for name in _MODULES) + "sys.setrecursionlimit(50000)\n")

# Loads the graded program as a module, so a `__main__` block in it does not run, and calls the method once.
_CALLER = '''import importlib.util, json, sys
case = json.load(open(sys.argv[2], encoding="utf-8"))
spec = importlib.util.spec_from_file_location("tmp_sol", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result = getattr(module.Solution(), case["fn"])(*case["args"])
if isinstance(result, tuple):
    result = list(result)
print("\\nRESULT " + ("equal" if result == case["expected"] else "differs"))
'''


class _NoGlobals(pickle.Unpickler):
    """Reads the pickled string of a problem's hidden tests and refuses anything that would load code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"The hidden tests refer to {module}.{name}, which is not loaded.")


def _hidden_tests(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return json.loads(_NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(raw)))).load())


def load_problems(path):
    problems = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                row = json.loads(line)
                problems[row["question_id"]] = row
    return problems


def tests_of(problem):
    return json.loads(problem["public_test_cases"]) + _hidden_tests(problem["private_test_cases"])


def plain_prompt(problem):
    """LiveCodeBench's generic question template."""
    prompt = f"### Question:\n{problem['question_content']}\n\n"
    if problem["starter_code"]:
        prompt += f"### Format: {_WITH_STARTER}\n```python\n{problem['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {_WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def agent_prompt(problem):
    """The same statement for Reflect, which saves the program as a file instead of answering with it."""
    prompt = ("Solve this programming problem. Write a correct Python program that matches the specification and "
              f"passes all tests, and save it as `{SOLUTION}`.\n\n### Question:\n{problem['question_content']}\n\n")
    if problem["starter_code"]:
        return (prompt + f"### Format: Use the following starter code for `{SOLUTION}`. The tests call its "
                f"method.\n```python\n{problem['starter_code']}\n```\n")
    return (prompt + f"### Format: `{SOLUTION}` reads the inputs from stdin, runs the algorithm, and writes the "
            "answer to stdout.\n")


def extract_code(answer):
    """The last fenced block of an answer, as LiveCodeBench extracts it. Empty without one."""
    lines = answer.split("\n")
    fences = [index for index, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2] + 1:fences[-1]]) if len(fences) >= 2 else ""


def _same_output(actual, expected):
    """LiveCodeBench's comparison: equal stripped lines, or lines of equal numbers."""
    def stripped(text):
        text = text.strip()
        return [line.strip() for line in text.split("\n")] if text else []

    def numbers(line):
        try:
            return [Decimal(item) for item in line.split()]
        except InvalidOperation:
            return None

    actual, expected = stripped(actual), stripped(expected)
    if len(actual) != len(expected):
        return False
    for got, want in zip(actual, expected):
        if got != want and (numbers(got) is None or numbers(got) != numbers(want)):
            return False
    return True


def grade(code, problem, timeout=6):
    """Run the program on the problem's public and hidden tests. Return whether all pass and a short reason."""
    if not code.strip():
        return False, "no program"
    tests = tests_of(problem)
    fn = json.loads(problem["metadata"]).get("func_name")
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        program, caller, case = folder / "program.py", folder / "caller.py", folder / "case"
        program.write_text(_IMPORTS + "\n\n" + code, encoding="utf-8")
        caller.write_text(_CALLER, encoding="utf-8")
        for index, test in enumerate(tests, 1):
            where = f"test {index} of {len(tests)}"
            if test["testtype"] == "functional":
                case.write_text(json.dumps({"fn": fn, "args": [json.loads(line) for line in test["input"].split("\n")],
                                            "expected": json.loads(test["output"])}), encoding="utf-8")
                command, source = [sys.executable, str(caller), str(program), str(case)], None
            else:
                case.write_bytes(test["input"].encode("utf-8"))
                command, source = [sys.executable, str(program)], case
            try:
                with (open(source, "rb") if source else open(os.devnull, "rb")) as stdin:
                    # The extra second is for starting Python and its imports, which the time limit does not cover.
                    result = subprocess.run(command, cwd=folder, stdin=stdin, capture_output=True, env=environment,
                                            encoding="utf-8", errors="replace", timeout=timeout + 1)
            except subprocess.TimeoutExpired:
                return False, f"time limit exceeded in {where}"
            if result.returncode != 0:
                error = (result.stderr.strip().splitlines() or ["no message"])[-1]
                return False, f"runtime error in {where}: {error[:200]}"
            if test["testtype"] == "functional":
                right = result.stdout.rstrip().endswith("RESULT equal")
            else:
                right = _same_output(result.stdout, test["output"])
            if not right:
                return False, f"wrong answer in {where}"
    return True, f"all {len(tests)} tests pass"


def problem_task(problem, timeout):
    def check(workspace):
        path = workspace / SOLUTION
        if not path.is_file():
            return False, f"no {SOLUTION}"
        return grade(path.read_text(encoding="utf-8", errors="replace"), problem, timeout)

    return Task(
        name=problem["question_id"],
        trap="A LiveCodeBench code generation problem.",
        prompt=agent_prompt(problem),
        files={},
        check=check,
        reference=lambda workspace: None,
        env={"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
    )


async def run_plain(problem, workspace, args):
    """One request without tools: the model thinks within the same budget as a Reflect request and answers."""
    workspace.mkdir(parents=True, exist_ok=True)
    log, reply = [], {}

    def record(method, path, payload, response):
        if not path.endswith("/chat/completions"):
            return
        try:
            data = response.json()
        except ValueError:
            data = {}
        data = data if isinstance(data, dict) else {}
        usage, timings = data.get("usage") or {}, data.get("timings") or {}
        # Kept here, because the client raises an error for a reply that reached the token limit and drops its
        # text. LiveCodeBench grades such a reply too, if it holds a whole program.
        choice = (data.get("choices") or [{}])[0]
        reply.update(choice.get("message") or {}, finish=choice.get("finish_reason"))
        log.append({"branch": "main", "model": payload.get("model"), "status": response.status, "seconds": round(response.seconds, 2),
                    "prompt_tokens": usage.get("prompt_tokens"), "prompt_tokens_processed": timings.get("prompt_n"),
                    "completion_tokens": usage.get("completion_tokens")})

    server = LlamaClient(HttpClient(args.url, headers=api_headers(), timeout=args.timeout, on_response=record))
    model = args.model or await server.default_model()
    budget = args.thinking_budget if args.thinking_budget is not None else default_thinking_budget(args.max_tokens)
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": plain_prompt(problem)}]
    started = time.monotonic()
    outcome = "answered"
    try:
        await asyncio.wait_for(
            server.complete(model, messages, [], args.max_tokens, thinking=args.thinking != "off",
                            thinking_budget=budget if budget >= 0 else None), args.deadline)
    except asyncio.TimeoutError:
        outcome = "deadline"
    except ServerError as error:
        outcome = f"{type(error).__name__}: {error}"
    seconds = round(time.monotonic() - started, 1)
    answer, thinking = reply.get("content") or "", reply.get("reasoning_content") or ""
    code = extract_code(answer)
    (workspace / SOLUTION).write_text(code, encoding="utf-8")
    (workspace / "answer.md").write_text(answer, encoding="utf-8")
    (workspace / "thinking.md").write_text(thinking, encoding="utf-8")
    passed, detail = grade(code, problem, args.test_timeout)
    return {
        "task": problem["question_id"], "arm": PLAIN, "mode": "natural", "thinking": args.thinking,
        "thinking_budget": budget, "passed": passed, "check": detail, "outcome": outcome, "seconds": seconds,
        "finish": reply.get("finish"), "thinking_characters": len(thinking), "answer_characters": len(answer),
        "requests": {"main": len(log)},
        "prompt_tokens_processed": sum(entry["prompt_tokens_processed"] or 0 for entry in log),
        "completion_tokens": sum(entry["completion_tokens"] or 0 for entry in log),
        "trajectory": {"first_stall": None, "reflection_details": []}, "workspace": str(workspace),
        "request_log": log,
    }


async def check_fork_model(server, model, fork_model):
    """Stop unless the server serves the fork model as a model other than the main one.

    A single llama-server answers with its one model whatever a request names, so a fork arm would silently
    repeat its base arm.
    """
    listed = await server.models()
    model = model or (listed[0] if listed else None)
    if fork_model not in listed:
        names = ", ".join(str(name) for name in listed) or "none"
        raise SystemExit(f"The server does not list --fork-model {fork_model}. Its models: {names}.")
    if fork_model == model:
        raise SystemExit(f"--fork-model {fork_model} is the main model, so the fork arms would repeat their base "
                         f"arms. Pass --model to name the main model.")


def select(args, problems):
    if args.ids:
        unknown = sorted(set(args.ids) - set(problems))
        if unknown:
            raise SystemExit(f"Unknown problems: {', '.join(unknown)}")
        return [problems[name] for name in args.ids]
    pool = sorted(name for name, problem in problems.items() if problem["difficulty"] in args.difficulty)
    if args.sample:
        pool = sorted(random.Random(args.seed).sample(pool, min(args.sample, len(pool))))
    return [problems[name] for name in pool]


def summarize(results, arms, problems):
    """The runs, the solved counts per arm and difficulty, and each arm's paired result against the first arm."""
    lines = ["| Problem | Difficulty | Arm | Pass | Check | Requests main/fork | Reflections | Seconds | Completion tok |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run in results:
        requests = run["requests"]
        forks = sum(count for branch, count in requests.items() if branch not in {"main", "judge"})
        lines.append(
            f"| {run['task']} | {problems[run['task']]['difficulty']} | {run['arm']} "
            f"| {'yes' if run['passed'] else 'no'} | {run['check'][:60]} | {requests.get('main', 0)}/{forks} "
            f"| {len(run['trajectory']['reflection_details'])} | {run['seconds']} | {run['completion_tokens']} |")
    by_key = {(run["task"], run["arm"]): run for run in results}
    # Only problems that every arm has run count, so an interrupted run compares the same problems.
    complete = [task for task in dict.fromkeys(run["task"] for run in results)
                if all((task, arm) in by_key for arm in arms)]
    levels = [level for level in DIFFICULTIES if any(problems[task]["difficulty"] == level for task in complete)]
    lines += ["", f"Problems run by every arm: {len(complete)}", "",
              "| Arm | Solved | " + " | ".join(levels) + " | Seconds | Completion tok | Requests |",
              "| --- | --- | " + " | ".join("---" for _ in levels) + " | --- | --- | --- |"]
    for arm in arms:
        runs = [by_key[task, arm] for task in complete]
        solved = " | ".join(
            f"{sum(run['passed'] for run in runs if problems[run['task']]['difficulty'] == level)} of "
            f"{sum(problems[run['task']]['difficulty'] == level for run in runs)}" for level in levels)
        lines.append(
            f"| {arm} | {sum(run['passed'] for run in runs)} of {len(runs)} | {solved} "
            f"| {round(sum(run['seconds'] for run in runs))} | {sum(run['completion_tokens'] for run in runs)} "
            f"| {sum(sum(run['requests'].values()) for run in runs)} |")
    for index, base in enumerate(arms):
        for arm in arms[index + 1:]:
            pairs = [(by_key[task, base]["passed"], by_key[task, arm]["passed"]) for task in complete]
            lines += ["", f"{arm} against {base}: both solved {pairs.count((True, True))}, only {arm} "
                          f"{pairs.count((False, True))}, only {base} {pairs.count((True, False))}, neither "
                          f"{pairs.count((False, False))}."]
    return "\n".join(lines) + "\n"


async def run(args, selected, problems):
    out = Path(args.out) if args.out else Path(tempfile.gettempdir()) / "refl-livecodebench" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if args.fork_model:
        await check_fork_model(LlamaClient(HttpClient(args.url, headers=api_headers(), timeout=30)), args.model,
                               args.fork_model)
    out.mkdir(parents=True, exist_ok=True)
    store = out / "results.json"
    results = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else []
    done = {(run["task"], run["arm"]) for run in results}
    print(f"Results: {out}\nProblems: {', '.join(problem['question_id'] for problem in selected)}", flush=True)
    for index, problem in enumerate(selected):
        name = problem["question_id"]
        task = problem_task(problem, args.test_timeout)
        # Alternate the arm order so the server's prompt cache does not always favor the same arm.
        for arm in (args.arms if index % 2 == 0 else list(reversed(args.arms))):
            if (name, arm) in done:
                continue
            workspace = out / "workspaces" / f"{name}-{arm}"
            print(f"Running {name} ({problem['difficulty']}) with {arm}", flush=True)
            if arm == PLAIN:
                result = await run_plain(problem, workspace, args)
            else:
                with task_env(task):
                    result = await run_arm(task, FORK_ARMS.get(arm, arm), workspace, args,
                                           fork_model=args.fork_model if arm in FORK_ARMS else None)
                result["arm"] = arm
            result["repeat"] = 1
            results.append(result)
            print(f"  {'PASS' if result['passed'] else 'FAIL'} {result['check'][:80]} in {result['seconds']} s, "
                  f"requests {result['requests']}", flush=True)
            store.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            (out / "summary.md").write_text(summarize(results, args.arms, problems), encoding="utf-8")
    print("\n" + summarize(results, args.arms, problems), flush=True)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, help="a JSONL file of code_generation_lite, such as test6.jsonl")
    parser.add_argument("--url", default=os.environ.get("LLAMA_BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--model", help="model ID (default: first ID from /v1/models)")
    parser.add_argument("--fork-model", metavar="ID",
                        help="model ID for the forks of the reflect-fork and full-fork arms, on a server that serves "
                             "several models, such as llama-server in router mode")
    parser.add_argument("--ids", nargs="+", help="problem IDs (default: all of --difficulty, or --sample)")
    parser.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES, default=["medium", "hard"],
                        help="difficulties to draw from (default: medium hard)")
    parser.add_argument("--sample", type=int, help="run a fixed random sample of this many problems")
    parser.add_argument("--seed", type=int, default=1, help="seed for --sample (default: 1)")
    parser.add_argument("--arms", nargs="+", choices=[PLAIN, *ARMS, *FORK_ARMS], default=[PLAIN, "linear", "full"])
    parser.add_argument("--max-turns", type=int, default=40, help="request budget per Reflect run (default: 40)")
    parser.add_argument("--max-tokens", type=int, default=32768, help="output tokens per request (default: 32768)")
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per model request (default: 1200)")
    parser.add_argument("--deadline", type=int, default=1800, help="seconds per run (default: 1800)")
    parser.add_argument("--test-timeout", type=int, default=6, help="seconds per test when grading (default: 6)")
    parser.add_argument("--thinking", choices=THINKING_MODES, default="auto",
                        help="thinking mode as in refl --thinking (default: auto)")
    parser.add_argument("--thinking-budget", type=int, metavar="N",
                        help="thinking tokens per request in every arm (default: half of --max-tokens)")
    parser.add_argument("--fork-effort", metavar="LEVEL",
                        help="reasoning effort for the forks as in refl --fork-effort (default: the template's)")
    parser.add_argument("--out", help="results directory, continued if it holds results (default: a new folder "
                                      "under the system temp directory)")
    parser.add_argument("--list", action="store_true", help="list the selected problems only")
    args = parser.parse_args()
    fork_arms = [arm for arm in args.arms if arm in FORK_ARMS]
    if fork_arms and not args.fork_model:
        parser.error(f"the {' and '.join(fork_arms)} arm{'s need' if len(fork_arms) > 1 else ' needs'} --fork-model")
    if args.fork_model and not fork_arms:
        parser.error("--fork-model applies to the reflect-fork and full-fork arms only, so add one of them to --arms")
    # run_arm also serves the reflection benchmark's seeded mode, which this adapter does not use.
    args.seeded, args.heat, args.roles = False, 0, None
    problems = load_problems(args.problems)
    selected = select(args, problems)
    if args.list:
        for problem in selected:
            print(f"{problem['question_id']}\t{problem['difficulty']}\t{problem['platform']}\t"
                  f"{problem['question_title']}")
        return 0
    asyncio.run(run(args, selected, problems))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
