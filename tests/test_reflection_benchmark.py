import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import reflection_ab

from tests.fakes import make_engine, reflection_route, text


class ReflectionBenchmarkTest(unittest.TestCase):
    def test_seeded_runs_initialize_and_enforce_the_total_budget(self):
        for forks in (False, True):
            with self.subTest(forks=forks), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                task = reflection_ab.TASKS["shadowed-module"]
                reflection_ab.materialize(task, root)
                engine, server, _ = make_engine(root, [text("Still open.")], forks=forks,
                                                verification=False, max_requests=12, route=reflection_route())
                self.assertEqual(asyncio.run(reflection_ab.respond_after_stall(engine, task, 20)), "Still open.")
                self.assertLessEqual(len(server.requests), 12)
                self.assertGreater(len(server.requests), 0)
                self.assertIsNone(engine.total_requests_left)
                self.assertEqual(server.requests[-1]["model"], "model")

    def test_a_set_temperature_or_named_roles_replace_the_moderators_pick(self):
        for options, picks in (({}, 1), ({"heat": 2}, 0), ({"roles": ["Prerequisites"]}, 0)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                task = reflection_ab.TASKS["shadowed-module"]
                reflection_ab.materialize(task, root)
                engine, server, events = make_engine(root, [text("Still open.")], verification=False,
                                                     route=reflection_route())
                asyncio.run(reflection_ab.respond_after_stall(engine, task, 20, **options))
                self.assertEqual(len(server.picks), picks)
                if "roles" in options:
                    self.assertIn("Temperature 0: Prerequisites", next(e for e in events if "Reflecting" in e))

    def test_run_arm_passes_the_shared_budget_and_model_without_post_run_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = reflection_ab.TASKS["shadowed-module"]
            engine, _, _ = make_engine(root, [text("Done.")], forks=False)
            args = SimpleNamespace(url="http://127.0.0.1:9", timeout=1, model="inkling2", max_turns=20,
                                   max_tokens=8192, thinking="auto", thinking_budget=1024, fork_effort=None,
                                   fork_thinking_budget=512, max_requests=24, seeded=False, deadline=2)
            with mock.patch.object(reflection_ab, "Engine", return_value=engine) as constructor, \
                    mock.patch.object(reflection_ab, "distinct_ideas") as judge:
                result = asyncio.run(reflection_ab.run_arm(task, "linear", root, args, fork_model="qwen38"))
            self.assertEqual(constructor.call_args.kwargs["max_requests"], 24)
            self.assertEqual(constructor.call_args.kwargs["fork_model"], "qwen38")
            self.assertEqual(constructor.call_args.kwargs["fork_thinking_budget"], 512)
            judge.assert_not_called()
            self.assertEqual(result["outcome"], "answered")


if __name__ == "__main__":
    unittest.main()
