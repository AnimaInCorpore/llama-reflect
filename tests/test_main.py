import argparse
import asyncio
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from refl.client import ServerError, ServerProperties
from refl.engine import TurnLimitError
from refl.main import (_check_command, _check_fork_effort, _check_thinking, _fork_setup, _submit, _tolerant_output,
                       main)

# Nothing listens on the discard port, so a test that reaches the server fails.
_NO_SERVER = "http://127.0.0.1:9"


class MainTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.directory.cleanup()

    def run_main(self, prompt):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            try:
                code = main([prompt, "--workspace", self.directory.name, "--url", _NO_SERVER])
            except SystemExit as exit:
                code = exit.code
        return code, errors.getvalue()

    def test_a_new_session_names_the_latest_earlier_one(self):
        from refl.main import _open_tree
        sessions = Path(self.directory.name) / ".refl" / "sessions"
        sessions.mkdir(parents=True)
        for name in ("20261125T100000000000Z-old", "20261125T120000000000Z-newer"):
            (sessions / f"{name}.json").write_text("{}", encoding="utf-8")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            _open_tree(Path(self.directory.name), None)
        self.assertIn("Latest earlier session: 20261125T120000000000Z-newer. Continue it with --resume "
                      "20261125T120000000000Z-newer", errors.getvalue())

    def test_unencodable_output_is_escaped(self):
        buffer = io.BytesIO()
        stream = io.TextIOWrapper(buffer, encoding="cp1252")
        _tolerant_output(stream)
        print("Verdict \u2705", file=stream)
        stream.flush()
        self.assertEqual(buffer.getvalue().strip(), b"Verdict \\u2705")

    def test_unknown_command_is_rejected_before_connecting(self):
        code, errors = self.run_main("/tre")
        self.assertEqual(code, 1)
        self.assertIn("Unknown command /tre", errors)

    def test_exit_needs_no_server(self):
        self.assertEqual(self.run_main("/exit")[0], 0)

    def test_msys_mangled_command_is_explained(self):
        code, errors = self.run_main("C:/Program Files/Git/checkout 5")
        self.assertEqual(code, 2)
        self.assertIn("looks like /checkout", errors)

    def test_project_files_do_not_replace_standard_modules(self):
        # python -m refl starts in the project folder, which could hold a file named like a standard module that
        # Reflect imports. Modules that Python itself needs to run -m, such as types, stay out of reach.
        for name in ("dis", "inspect", "json", "socket"):
            Path(self.directory.name, f"{name}.py").write_text(f"raise SystemExit('{name}.py was imported')",
                                                               encoding="utf-8")
        environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
        result = subprocess.run([sys.executable, "-m", "refl", "--help"], cwd=self.directory.name, env=environment,
                                capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertTrue(result.stdout.startswith("usage: refl"))

    def test_tasks_that_start_with_a_path_still_run(self):
        _check_command("/tmp", "is full, clean it")
        _check_command("/usr/bin/env", "")


    def test_fork_effort_needs_thinking_in_the_forks(self):
        for argv in (["hi", "--fork-effort", "none"], ["hi", "--fork-effort", "low", "--thinking", "main"],
                     ["hi", "--fork-effort", "low", "--thinking", "off"]):
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
                main([*argv, "--workspace", self.directory.name, "--url", _NO_SERVER])
            self.assertIn("--thinking", errors.getvalue())
        self.assertIn("skip thinking with --thinking off", errors.getvalue())

    def test_the_report_is_shown_when_a_turn_runs_out(self):
        class Engine:
            async def respond(self, prompt):
                raise TurnLimitError("Reached the 20-request limit before a final answer.", report="Done: A. Open: B.")

        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(TurnLimitError):
            asyncio.run(_submit(Engine(), "Port it."))
        self.assertEqual(output.getvalue(), "Done: A. Open: B.\n")

    def test_the_plan_challenge_is_opt_in(self):
        seen = []

        async def run(args):
            seen.append(args.challenge)

        with mock.patch("refl.main._run", run):
            self.assertEqual(main(["hi"]), 0)
            self.assertEqual(main(["hi", "--challenge"]), 0)
        self.assertEqual(seen, [False, True])

    def test_the_mentor_is_opt_in(self):
        seen = []

        async def run(args):
            seen.append(args.mentor)

        with mock.patch("refl.main._run", run):
            self.assertEqual(main(["hi"]), 0)
            self.assertEqual(main(["hi", "--mentor"]), 0)
        self.assertEqual(seen, [False, True])

    def test_a_sibling_must_be_a_repository(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
            main(["hi", "--sibling", self.directory.name])
        self.assertIn("is not a Git repository with commits", errors.getvalue())
        seen = []

        async def run(args):
            seen.append((args.wise_guy, args.sibling))

        with mock.patch("refl.main._run", run):
            self.assertEqual(main(["hi", "--wise-guy"]), 0)
        self.assertEqual(seen, [(True, None)])

    def test_thinking_is_on_by_default(self):
        seen = []

        async def run(args):
            seen.append(args.thinking)

        with mock.patch("refl.main._run", run):
            self.assertEqual(main(["hi"]), 0)
            self.assertEqual(main(["hi", "--fork-effort", "low"]), 0)
            self.assertEqual(main(["hi", "--thinking", "off"]), 0)
        self.assertEqual(seen, ["auto", "auto", "off"])

    def test_fork_effort_is_checked_against_the_template(self):
        properties = ServerProperties(effort_levels=["low", "medium", "xhigh"], rejected_efforts=["minimal", "max"])
        with self.assertRaisesRegex(ValueError, "rejects --fork-effort max. Its levels are low, medium, xhigh"):
            _check_fork_effort("max", properties)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            _check_fork_effort("low", properties)
            _check_fork_effort("high", properties)
            _check_fork_effort("low", ServerProperties(effort_levels=[]))
            _check_fork_effort("low", ServerProperties())
        self.assertEqual(errors.getvalue().splitlines(), [
            "--fork-effort high is not one of the chat template's levels (low, medium, xhigh), so the template "
            "treats it like one of them or like its default.",
            "The chat template has no reasoning effort levels, so --fork-effort low has no effect.",
        ])

    def test_thinking_settings_are_checked_against_the_template(self):
        def warnings(switch, thinking="auto", budget=None, fork_budget=None):
            asked = []

            class Server:
                async def has_thinking_switch(self, model):
                    asked.append(model)
                    return switch

            args = argparse.Namespace(thinking=thinking, thinking_budget=budget, fork_thinking_budget=fork_budget)
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                asyncio.run(_check_thinking(Server(), "inkling", args))
            return errors.getvalue().splitlines(), asked

        # The default settings need no look at the template, and neither do budgets that cannot cause a loop.
        for settings in ({}, {"budget": 64}, {"budget": -1, "fork_budget": 4096}):
            self.assertEqual(warnings(False, **settings), ([], []))
        # A template with the switch, or one the server cannot render, gets no warning.
        for switch in (True, None):
            self.assertEqual(warnings(switch, "off"), ([], ["inkling"]))
            self.assertEqual(warnings(switch, budget=0), ([], ["inkling"]))
        self.assertEqual(warnings(False, "off", budget=0, fork_budget=0)[0], [
            "The chat template has no thinking switch, so --thinking off has no effect: the model may think anyway, "
            "and without a thinking budget."])
        self.assertEqual(warnings(False, "main", budget=16, fork_budget=0)[0], [
            "The chat template has no thinking switch, so --thinking main has no effect: the forks may think anyway, "
            "and without a thinking budget.",
            "The chat template has no thinking switch, so with --thinking-budget 16 the model may loop until "
            "--max-tokens. Use at least 64 tokens, or the default."])
        self.assertEqual(warnings(False, budget=0, fork_budget=63)[0], [
            "The chat template has no thinking switch, so with --thinking-budget 0 and --fork-thinking-budget 63 the "
            "model may loop until --max-tokens. Use at least 64 tokens, or the default."])

    def test_with_a_fork_model_each_template_is_checked_for_its_own_settings(self):
        asked = []

        class Server:
            async def has_thinking_switch(self, model):
                asked.append(model)
                return model == "inkling"

        args = argparse.Namespace(thinking="main", thinking_budget=16, fork_thinking_budget=None)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            asyncio.run(_check_thinking(Server(), "inkling", args, "qwen"))
        # The main model has the switch, so its small budget is fine. The fork model has none, so it may think.
        self.assertEqual(asked, ["inkling", "qwen"])
        self.assertEqual(errors.getvalue().splitlines(), [
            "The fork model's chat template has no thinking switch, so --thinking main has no effect: the forks may "
            "think anyway, and without a thinking budget."])

    def test_a_fork_model_must_be_served(self):
        class Server:
            def __init__(self, listed):
                self.listed = listed

            async def models(self):
                if self.listed is None:
                    raise ServerError("/v1/models returned HTTP 404: Not Found")
                return self.listed

            async def properties(self, model):
                return ServerProperties(context_size=32768, vision=False)

        main_properties = ServerProperties(context_size=65536, vision=True)

        def setup(listed, fork_model):
            args = argparse.Namespace(fork_model=fork_model)
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                result = asyncio.run(_fork_setup(Server(listed), "inkling2", args, main_properties))
            return result, errors.getvalue().splitlines()

        # Without --fork-model, or with the main model's ID, the forks use the main model.
        for fork_model in (None, "inkling2"):
            self.assertEqual(setup(["inkling2"], fork_model), (("inkling2", main_properties), []))
        # A single llama-server lists only its own model, and would answer for it under any name.
        with self.assertRaisesRegex(ValueError, "does not list --fork-model qwen38. Its models: inkling2. Two models"):
            setup(["inkling2"], "qwen38")
        (model, properties), lines = setup(["qwen38", "inkling2"], "qwen38")
        self.assertEqual((model, properties.context_size), ("qwen38", 32768))
        self.assertEqual(lines, [
            "Fork model: qwen38",
            "Fork model context: 32,768 tokens per slot",
            "The fork model holds fewer tokens of context than the main model's 65,536, so reviewers that see the "
            "whole conversation get older messages shortened sooner.",
            "The fork model has no image input, so the forks get a note in place of images."])
        self.assertEqual(setup(None, "qwen38")[1][0], "Model list unavailable (/v1/models returned HTTP 404: Not "
                                                      "Found), so --fork-model qwen38 is used unchecked")

if __name__ == "__main__":
    unittest.main()
