import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from refl.client import ContextLimitError, ServerError, TokenLimitError
from refl.context import (SUMMARY_HEADER, diary, latest, shorten, shorten_point, step_lines, tail_start,
                          without_old_thinking)
from refl.engine import _call_summary, tool_text
from refl.tree import ConversationTree

from .fakes import call, make_engine, reflection_route, text


def _result(output, **more):
    return json.dumps({"output": output, **more})


def _round(name, output, **arguments):
    """An assistant message with one call, and the result of that call."""
    message = call(name, **arguments)
    return [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": output}]


_CONVERSATION = [
    {"role": "system", "content": "system"},
    {"role": "user", "content": "Fix the build."},
    *_round("read_file", _result("1: a\n2: b"), path="a.txt"),
    *_round("bash", _result("compiling\nerror: boom", exit_code=1), command="make"),
]


def tool(content):
    return {"role": "tool", "tool_call_id": "a", "content": json.dumps(content)}


class ContextTest(unittest.TestCase):
    def test_only_the_latest_thinking_is_kept(self):
        messages = [{"role": "system", "content": "s"},
                    {"role": "assistant", "content": "a", "reasoning_content": "one"},
                    {"role": "assistant", "content": "b", "reasoning_content": "two"}]
        self.assertEqual([message.get("reasoning_content") for message in without_old_thinking(messages)],
                         [None, None, "two"])
        self.assertEqual(messages[1]["reasoning_content"], "one")  # the input stays as it is

    def test_shortening_cuts_long_output_and_arguments_and_leaves_out_images(self):
        write = {"role": "assistant", "content": "Writing.", "tool_calls": [{
            "id": "a", "type": "function",
            "function": {"name": "write_file", "arguments": json.dumps({"path": "a.js", "content": "x" * 5000})}}]}
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 5000}, write,
                    tool({"output": "y" * 5000}),
                    tool({"output": "Showing a.png. The image follows.", "image": "data:image/png;base64,AA"}),
                    tool({"output": "z" * 5000})]
        shortened = shorten(messages, 5)
        self.assertEqual(shortened[:2], messages[:2])
        arguments = json.loads(shortened[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(arguments["path"], "a.js")
        self.assertIn("4,600 more characters left out to save context. Read the file", arguments["content"])
        self.assertIn("4,300 characters left out to save context", json.loads(shortened[3]["content"])["output"])
        image = json.loads(shortened[4]["content"])
        self.assertNotIn("image", image)
        self.assertIn("The image is left out to save context.", image["output"])
        self.assertEqual(shortened[5], messages[5])

    def test_the_latest_messages_stay_whole(self):
        self.assertEqual(shorten_point(40), 28)
        self.assertEqual(shorten_point(5), 1)


class LedgerTest(unittest.TestCase):
    def test_the_latest_steps_start_where_a_call_does(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 50},
                    *_round("read_file", "x" * 500, path="a"), *_round("read_file", "y" * 20, path="b")]
        self.assertEqual(tail_start(messages, 10**6), 1)
        self.assertEqual(tail_start(messages, 200), 4)
        # The latest call keeps its result even when that is larger than asked for.
        self.assertEqual(tail_start(messages, 0), 4)
        self.assertIsNone(tail_start(messages[:1], 100))

    def test_each_step_is_one_line_and_the_diary_keeps_its_output(self):
        lines = step_lines(_CONVERSATION[1:], _call_summary)
        self.assertEqual(lines, ["- told to you: Fix the build.", "- read_file a.txt -> 2 lines",
                                 "- bash make -> exit 1: error: boom"])
        written = diary(_CONVERSATION[1:], _call_summary, tool_text)
        for part in ("## To Reflect\n\nFix the build.", "### read_file a.txt\n\n1: a\n2: b", "compiling\nerror: boom"):
            self.assertIn(part, written)
        self.assertEqual(latest(lines, 10**6), lines)
        self.assertEqual(latest(lines, 40), ["- (2 earlier steps are in the diary only)", lines[-1]])


class TreeTest(unittest.TestCase):
    def test_a_summary_stands_for_the_older_messages_and_is_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = ConversationTree(Path(directory), "system")
            for message in _CONVERSATION[1:]:
                tree.append(message)
            keep = tree.head - 1
            tree.compact(keep, "Summary: a.txt was read.")
            tree.save()
            expected = [_CONVERSATION[0], {"role": "user", "content": "Summary: a.txt was read."}, *_CONVERSATION[-2:]]
            self.assertEqual([message for message, _ in tree.view(tree.head)], expected)
            # The tree itself keeps every message.
            self.assertEqual(tree.messages(tree.head), _CONVERSATION)
            resumed = ConversationTree(Path(directory), "system", resume=tree.path.stem)
            self.assertEqual([message for message, _ in resumed.view(resumed.head)], expected)
            # A summary joins a user message that follows it.
            tree.compact(tree.append({"role": "user", "content": "Now test it."}), "Summary: the build fails.")
            self.assertEqual([message["content"] for message, _ in tree.view(tree.head)],
                             ["system", "Summary: the build fails.\n\nNow test it."])
            # Before the compaction, the conversation is whole again.
            tree.checkout(2)
            self.assertEqual([message for message, _ in tree.view(tree.head)], _CONVERSATION[:3])


class CompactionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "big.txt").write_text("x" * 3000 + "\n", encoding="utf-8")

    def engine(self, replies, **options):
        # Replies may take 256 tokens, so the conversation has 1,744 of the 2,000 and is compacted from 1,396.
        options.setdefault("context_size", 2000)
        return make_engine(self.root, replies, forks=False, compact=True, **options)

    def test_a_full_context_is_compacted_into_a_summary_the_model_writes(self):
        replies = [call("read_file", path="big.txt"), call("read_file", path="big.txt"),
                   text("Goal: read it. Learned: big.txt is all x."), text("Done."), text("Again.")]
        engine, server, events = self.engine(replies, tokens=[1000, 1500, 100, 100, 100], max_turns=3)
        # The summary takes none of the turn's three requests.
        self.assertEqual(asyncio.run(engine.respond("Read it.")), "Done.")
        asking = server.requests[2]
        self.assertIn("Reflect is about to compact this conversation", asking["messages"][-1]["content"])
        self.assertIn("read_file", asking["tools"])
        sent = server.requests[3]["messages"]
        self.assertEqual([message["role"] for message in sent], ["system", "user", "assistant", "tool"])
        summary = sent[1]["content"]
        self.assertTrue(summary.startswith(SUMMARY_HEADER))
        for part in ("1. Read it.", "Goal: read it. Learned: big.txt is all x.", engine.diary_path):
            self.assertIn(part, summary)
        self.assertIn("### read_file big.txt", (self.root / engine.diary_path).read_text(encoding="utf-8"))
        self.assertTrue(any(event.startswith("Context: compacted 3 messages into a summary") for event in events))
        self.assertTrue(any("At 80% Reflect compacts the conversation." in event for event in events))
        # Later turns keep the summary.
        self.assertEqual(asyncio.run(engine.respond("Once more.")), "Again.")
        self.assertTrue(server.requests[-1]["messages"][1]["content"].startswith(SUMMARY_HEADER))
        self.assertEqual(server.requests[-1]["messages"][-1]["content"], "Once more.")

    def test_without_a_summary_from_the_model_each_step_gets_a_line(self):
        replies = [call("read_file", path="big.txt"), call("read_file", path="big.txt"), ServerError("boom"),
                   text("Done.")]
        engine, server, events = self.engine(replies, tokens=[1000, 1500, None, 100])
        self.assertEqual(asyncio.run(engine.respond("Read it.")), "Done.")
        summary = server.requests[-1]["messages"][1]["content"]
        self.assertIn("Earlier steps, one line each:\n- read_file big.txt -> 1: x", summary)
        self.assertIn("Context: no summary from the model: boom", events)

    def test_step_lines_follow_the_lines_of_an_earlier_compaction(self):
        (self.root / "wide.txt").write_text("y" * 3000 + "\n", encoding="utf-8")
        replies = [call("read_file", path="big.txt"), text("First done."), ServerError("boom"),
                   call("read_file", path="wide.txt"), text("Second done."), ServerError("boom"), text("Done.")]
        engine, server, _ = self.engine(replies, context_size=None)
        for request in ("First task.", "Second task."):
            asyncio.run(engine.respond(request))
            asyncio.run(engine.compact())
        asyncio.run(engine.respond("Third task."))
        summary = server.requests[-1]["messages"][1]["content"]
        # The header, the requests, and the heading of the lines are written once, not once per compaction.
        for once in (SUMMARY_HEADER, "The user asked, in order:", "1. First task.", "Earlier steps, one line each:"):
            self.assertEqual(summary.count(once), 1, once)
        self.assertLess(summary.index("- read_file big.txt"), summary.index("- read_file wide.txt"))

    def test_without_compaction_the_conversation_stays_whole(self):
        replies = [call("read_file", path="big.txt"), call("read_file", path="big.txt"), text("Done.")]
        engine, server, _ = make_engine(self.root, replies, forks=False, context_size=2000, tokens=[1000, 1500, 1600])
        self.assertEqual(asyncio.run(engine.respond("Read it.")), "Done.")
        self.assertEqual(len(server.requests), 3)
        self.assertEqual(len(server.requests[-1]["messages"]), 6)

    def test_a_new_request_is_no_part_of_asking_for_the_summary(self):
        replies = [call("read_file", path="big.txt"), text("Read."), text("Goal: read it."), text("Done.")]
        engine, server, _ = self.engine(replies, tokens=[1000, 1500, 100, 100])
        asyncio.run(engine.respond("Read it."))
        asyncio.run(engine.respond("Now delete it."))
        asking = server.requests[2]["messages"]
        self.assertFalse(any("Now delete it." in str(message.get("content")) for message in asking))
        sent = server.requests[3]["messages"]
        self.assertTrue(sent[1]["content"].startswith(SUMMARY_HEADER))
        self.assertTrue(sent[-1]["content"].endswith("Now delete it."))

    def test_compact_on_request_keeps_only_the_latest_step(self):
        replies = [call("read_file", path="big.txt"), text("The file is all x."), text("Goal: done."), text("Yes.")]
        engine, server, events = self.engine(replies, context_size=None)
        asyncio.run(engine.respond("Read it."))
        asyncio.run(engine.compact())
        asyncio.run(engine.respond("Sure?"))
        sent = server.requests[-1]["messages"]
        self.assertEqual([message["role"] for message in sent], ["system", "user", "assistant", "user"])
        self.assertEqual(sent[2]["content"], "The file is all x.")
        # With nothing left worth summing up, no request goes out.
        asyncio.run(engine.compact())
        self.assertEqual(len(server.requests), 4)
        self.assertIn("Context: there is nothing to compact yet.", events)

    def test_a_reply_cut_off_at_the_end_of_the_context_is_asked_for_again_with_that_room(self):
        # llama-server accepts the prompt and stops the reply where the context ends.
        cut = TokenLimitError("cut", prompt_tokens=50000, reply_tokens=15535)
        engine, server, events = make_engine(self.root, [cut, text("Done.")], forks=False, context_size=65536,
                                             max_tokens=20000, thinking_budget=10000)
        self.assertEqual(asyncio.run(engine.respond("hi")), "Done.")
        self.assertEqual([request["max_tokens"] for request in server.requests], [20000, 15520])
        self.assertEqual([request["thinking_budget"] for request in server.requests], [10000, 7760])
        self.assertIn("Context: the reply reached the end of the context. Asking again with room for 15,520 tokens.",
                      events)
        self.assertFalse(any(event.startswith("The reply reached") for event in events))

    def test_a_cut_off_without_room_shortens_older_messages_or_says_why(self):
        cut = TokenLimitError("cut", prompt_tokens=64000, reply_tokens=1535)
        reads = [call("read_file", path="big.txt") for _ in range(7)]
        engine, _, events = make_engine(self.root, [*reads, cut, text("Done.")], forks=False, context_size=65536,
                                        max_tokens=20000)
        self.assertEqual(asyncio.run(engine.respond("Read it.")), "Done.")
        self.assertTrue(any(event.startswith("Context: shortened the 3 older messages") for event in events))
        engine, _, _ = make_engine(self.root, [cut], forks=False, context_size=65536, max_tokens=20000)
        with self.assertRaises(ContextLimitError) as raised:
            asyncio.run(engine.respond("hi"))
        self.assertTrue(str(raised.exception).startswith(
            "The conversation takes 64,000 of the 65,536 tokens of context per slot, which leaves too little"))

    def test_a_request_that_shortening_cannot_fit_is_compacted(self):
        replies = [call("read_file", path="big.txt"), ContextLimitError(3000, 2000), text("Goal: read it."),
                   text("Done.")]
        engine, server, _ = self.engine(replies)
        (self.root / "big.txt").write_text("x\n" * 1500, encoding="utf-8")
        self.assertEqual(asyncio.run(engine.respond("Read it. " + "Carefully. " * 300)), "Done.")
        self.assertTrue(server.requests[-1]["messages"][1]["content"].startswith(SUMMARY_HEADER))


class ReflectorViewTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "big.txt").write_text("x" * 3000 + "\n", encoding="utf-8")

    def test_a_verifier_sees_only_its_claim(self):
        replies = [call("read_file", path="big.txt"), call("read_file", path="big.txt"),
                   text("<verify>big.txt starts with x</verify>"), text("Done.")]
        engine, server, _ = make_engine(self.root, replies, route=reflection_route(), learn=True)
        engine.remember("Prefer tabs.")
        self.assertEqual(asyncio.run(engine.respond("Read it.")), "Done.")
        first = next(request for request in server.requests
                     if request["system"].startswith("You are Reflect's read-only verifier"))
        self.assertEqual([message["role"] for message in first["messages"]], ["system", "user"])
        self.assertIn("Claim to check: big.txt starts with x", first["messages"][1]["content"])
        sent = "".join(str(message["content"]) for message in first["messages"])
        for left_out in ("Read it.", "xxxx", "Prefer tabs."):
            self.assertNotIn(left_out, sent)


class LessonTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_a_correction_is_kept_for_later_sessions_and_their_forks(self):
        lesson = "Run the tests with python -m unittest, not pytest."
        replies = [call("remember", lesson=lesson), text("Noted.")]
        engine, server, events = make_engine(self.root, replies, forks=False, learn=True)
        asyncio.run(engine.respond("No, use unittest."))
        self.assertIn(f"Lesson learned: {lesson}", events)
        self.assertIn("remember", server.requests[0]["tools"])
        self.assertIn("call remember with the lesson", server.requests[0]["system"])
        # The prompt of this session keeps its start, so the server's cache holds.
        self.assertNotIn(lesson, server.requests[1]["system"])
        self.assertRegex((self.root / ".refl" / "lessons" / "lessons.md").read_text(encoding="utf-8"),
                         r"- \d{4}-\d\d-\d\d: Run the tests with python -m unittest, not pytest\.\n$")
        self.assertEqual((self.root / ".refl" / "lessons" / ".gitignore").read_text(encoding="utf-8"), "*\n")
        diary = (self.root / engine.diary_path).read_text(encoding="utf-8")
        self.assertIn(f"### remember {lesson}", diary)
        self.assertEqual(engine.remember(lesson), {"output": "Already kept."})
        self.assertIn(f"Lesson already known: {lesson}", events)

        (self.root / "status.txt").write_text("old_ready\n", encoding="utf-8")
        replies = [text("<verify>status.txt contains old_ready</verify>"), text("Done.")]
        engine, server, _ = make_engine(self.root, replies, route=reflection_route(), learn=True)
        asyncio.run(engine.respond("Check it."))
        for request in server.requests:
            # A verifier checks one claim against the files, so it gets nothing else.
            if not request["system"].startswith(("Compare the exact claim", "You are Reflect's read-only verifier")):
                self.assertIn(f"- {lesson}", request["system"])

    def test_a_lessons_file_in_another_encoding_still_takes_a_lesson(self):
        # An editor on Windows may save the file as cp1252, which is not valid UTF-8.
        path = self.root / ".refl" / "lessons" / "lessons.md"
        path.parent.mkdir(parents=True)
        kept = "# Lessons\n\n- 2026-12-01: Prüfe die Größe.\n".encode("cp1252")
        path.write_bytes(kept)
        engine, _, events = make_engine(self.root, [], forks=False, learn=True)
        self.assertEqual(engine.remember("Indent with tabs."), {"output": "Kept in .refl/lessons/lessons.md."})
        self.assertIn("Lesson learned: Indent with tabs.", events)
        # On Windows the file gets that system's line ends.
        written = path.read_bytes().replace(b"\r\n", b"\n")
        self.assertTrue(written.startswith(kept))
        self.assertTrue(written.endswith(b": Indent with tabs.\n"))

    def test_without_lessons_there_is_no_tool_and_no_file(self):
        engine, server, _ = make_engine(self.root, [text("Done.")], forks=False)
        asyncio.run(engine.respond("hi"))
        self.assertNotIn("remember", server.requests[0]["tools"])
        self.assertFalse((self.root / ".refl" / "lessons").exists())


if __name__ == "__main__":
    unittest.main()
