import base64
import json
import pickle
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import livecodebench  # noqa: E402


def problem(tests, *, starter="", hidden=None, name="p1", difficulty="medium"):
    """A problem as the dataset stores it: public tests as JSON, hidden tests as JSON or a compressed pickle."""
    return {
        "question_id": name, "question_title": "Sum", "question_content": "Add the two numbers.",
        "platform": "atcoder", "difficulty": difficulty, "starter_code": starter,
        "public_test_cases": json.dumps(tests),
        "private_test_cases": json.dumps([]) if hidden is None else hidden,
        "metadata": json.dumps({"func_name": "add"} if starter else {}),
    }


_STDIN = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"},
          {"input": "2 2\n", "output": "4\n", "testtype": "stdin"}]
_CALLS = [{"input": "1\n2", "output": "3", "testtype": "functional"},
          {"input": "[1, 2]\n[3]", "output": "[1, 2, 3]", "testtype": "functional"}]
_STARTER = "class Solution:\n    def add(self, a, b):\n        "


class LiveCodeBenchTest(unittest.TestCase):
    def test_a_program_is_graded_on_stdin_and_stdout(self):
        task = problem(_STDIN)
        right = "a, b = map(int, input().split())\nprint(a + b)\n"
        self.assertEqual(livecodebench.grade(right, task), (True, "all 2 tests pass"))
        # LiveCodeBench compares numbers by value, so 3.0 counts as 3.
        self.assertTrue(livecodebench.grade(right.replace("a + b", "float(a + b)"), task)[0])
        self.assertEqual(livecodebench.grade(right.replace("+ b", "* b + 1"), task),
                         (False, "wrong answer in test 2 of 2"))
        self.assertEqual(livecodebench.grade("raise KeyError('k')", task),
                         (False, "runtime error in test 1 of 2: KeyError: 'k'"))
        self.assertEqual(livecodebench.grade("import time\ntime.sleep(30)", task, timeout=1),
                         (False, "time limit exceeded in test 1 of 2"))
        self.assertEqual(livecodebench.grade(" \n", task), (False, "no program"))

    def test_a_method_is_called_with_the_parsed_arguments(self):
        task = problem(_CALLS, starter=_STARTER)
        # The grader supplies typing's names, and a block for running the file by hand does not run.
        right = ("class Solution:\n    def add(self, a: Any, b: Any) -> Any:\n        return a + b\n"
                 "if __name__ == '__main__':\n    raise SystemExit(input())\n")
        self.assertEqual(livecodebench.grade(right, task), (True, "all 2 tests pass"))
        self.assertEqual(livecodebench.grade(right.replace("a + b", "b + a"), task),
                         (False, "wrong answer in test 2 of 2"))
        # Printing the text that marks a right result does not pass a test.
        cheat = "class Solution:\n    def add(self, a, b):\n        print('RESULT equal')\n        return None\n"
        self.assertFalse(livecodebench.grade(cheat, task)[0])

    def test_hidden_tests_load_without_running_code(self):
        packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(_STDIN[1:])))).decode()
        task = problem(_STDIN[:1], hidden=packed)
        self.assertEqual(livecodebench.tests_of(task), _STDIN)

        class Run:
            def __reduce__(self):
                return (print, ("ran",))

        harmful = base64.b64encode(zlib.compress(pickle.dumps(Run()))).decode()
        with self.assertRaises(pickle.UnpicklingError):
            livecodebench.tests_of(problem(_STDIN[:1], hidden=harmful))

    def test_both_prompts_carry_the_statement(self):
        for task, plain, agent in (
            (problem(_STDIN), "Read the inputs from stdin", "`solution.py` reads the inputs from stdin"),
            (problem(_CALLS, starter=_STARTER), "You will use the following starter code",
             "Use the following starter code for `solution.py`"),
        ):
            self.assertIn("### Question:\nAdd the two numbers.", livecodebench.plain_prompt(task))
            self.assertIn(plain, livecodebench.plain_prompt(task))
            self.assertIn("### Question:\nAdd the two numbers.", livecodebench.agent_prompt(task))
            self.assertIn(agent, livecodebench.agent_prompt(task))
        self.assertIn(_STARTER, livecodebench.agent_prompt(problem(_CALLS, starter=_STARTER)))

    def test_the_last_fenced_block_is_the_program(self):
        answer = "First try:\n```python\na = 1\n```\nBetter:\n```python\nb = 2\nprint(b)\n```\nDone."
        self.assertEqual(livecodebench.extract_code(answer), "b = 2\nprint(b)")
        self.assertEqual(livecodebench.extract_code("No program."), "")

    def test_the_summary_compares_the_same_problems(self):
        problems = {"p1": problem(_STDIN), "p2": problem(_STDIN, name="p2", difficulty="hard")}

        def run(task, arm, passed, requests):
            return {"task": task, "arm": arm, "passed": passed, "check": "x", "requests": requests, "seconds": 10,
                    "completion_tokens": 100, "trajectory": {"reflection_details": []}}

        results = [run("p1", "plain", False, {"main": 1}), run("p1", "full", True, {"main": 5, "verification": 2}),
                   run("p2", "plain", True, {"main": 1})]
        summary = livecodebench.summarize(results, ["plain", "full"], problems)
        self.assertIn("| p1 | medium | full | yes | x | 5/2 | 0 | 10 | 100 |", summary)
        # p2 has no run of the full arm yet, so it stays out of the totals.
        self.assertIn("Problems run by every arm: 1", summary)
        self.assertIn("| plain | 0 of 1 | 0 of 1 | 10 | 100 | 1 |", summary)
        self.assertIn("| full | 1 of 1 | 1 of 1 | 10 | 100 | 7 |", summary)
        self.assertIn("full against plain: both solved 0, only full 1, only plain 0, neither 0.", summary)


if __name__ == "__main__":
    unittest.main()
