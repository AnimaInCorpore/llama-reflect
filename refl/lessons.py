"""Lessons the user taught Reflect in a workspace: corrections, issues they pointed out, and how they want things done.

They stay in .refl/lessons/lessons.md, which Git ignores, and every session puts them into its prompts. The user can
edit or delete the lines.
"""

from datetime import date

from .tree import ensure_git_ignored

LESSONS_PATH = ".refl/lessons/lessons.md"
# The longest single lesson, and the most that goes into a prompt, in characters.
LESSON_LIMIT = 600
_PROMPT_LIMIT = 6000
_HEADER = ("# Lessons\n\nWhat you taught Reflect in this workspace. Every session follows these lines. Edit or delete "
           "them as you like.\n\n")
_PROMPT = ("Lessons from the user in this workspace, from this or an earlier session. Follow them, and let them "
           "outweigh your own assumptions:")


def _lessons(root):
    """The lessons in the file, without the dates that precede them."""
    try:
        text = (root / LESSONS_PATH).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lessons = []
    for line in text.splitlines():
        if line.startswith("- "):
            day, separator, lesson = line[2:].partition(": ")
            dated = separator and len(day) == 10 and day[:4].isdigit()
            lessons.append((lesson if dated else line[2:]).strip())
    return [lesson for lesson in lessons if lesson]


def one_line(lesson):
    return " ".join(str(lesson).split())[:LESSON_LIMIT]


def add(root, lesson):
    """Keep `lesson` as one line. Returns False when it is already there, and raises OSError when it cannot be saved."""
    lesson = one_line(lesson)
    if lesson in _lessons(root):
        return False
    path = root / LESSONS_PATH
    ensure_git_ignored(path.parent)
    # The user edits this file, and an editor may save it in another encoding, such as cp1252 on Windows. Bytes
    # that are not UTF-8 are written back as they were, so that a new lesson neither fails nor changes old ones.
    try:
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
    except FileNotFoundError:
        text = _HEADER
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(f"{text}- {date.today().isoformat()}: {lesson}\n", encoding="utf-8", errors="surrogateescape")
    return True


def prompt(root):
    """The lessons as a part of a system prompt, or "" without any. Past the limit, the latest ones stay."""
    lines, size = [], 0
    for lesson in reversed(_lessons(root)):
        size += len(lesson) + 3
        if size > _PROMPT_LIMIT:
            break
        lines.append(f"- {lesson}")
    return "\n".join([_PROMPT, *reversed(lines)]) if lines else ""
