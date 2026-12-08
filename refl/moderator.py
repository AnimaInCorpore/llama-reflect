"""The moderator: sorts the reflectors' proven findings from their facts and the user's request alone.

The reflectors argue, the verifier checks that their facts hold, and the moderator picks the hints that are worth
the main branch's attention. It sees only the user's request, the planned change, and the findings with their
confirmed facts, so it cannot bring in facts of its own. What it passes on stays a hint: the main branch decides
what to do.

It also picks the reflectors for each stall and plan, and what each one is shown of the problem.
"""

from .reflection import BREVITY_RULE, HONESTY_RULE

MODERATOR_PROMPT = (
    "You are the moderator between the reflectors of a coding agent and its main branch, which carries out the "
    "user's request. You decide which findings reach the main branch as hints. Decide only from the facts that the "
    "reflectors cited and a verifier confirmed, measured against the user's request as the user stated it. "
    "Bring in no facts, ideas, or preferences of your own, and judge nothing by what this message does not "
    "show. " + HONESTY_RULE + " " + BREVITY_RULE
)
RULING_PROMPT = (
    "Rule on each finding. follow: its conclusion follows from its confirmed facts, and following it serves the "
    "user's request, so it is worth passing on. dismiss: its confirmed facts do not lead to its conclusion, or "
    "following it would not serve the request, for example because the planned change already handles it. "
    "ask_user: its confirmed facts conflict with the request as stated, so the user may have to decide. In "
    "reason, first name the confirmed fact the ruling rests on, then how the ruling relates to the user's "
    "request. Answer with JSON that has one entry per finding, keyed by its number, such as "
    '{"1": {"reason": "...", "ruling": "follow"}}.'
)
CHOICE_PROMPT = (
    "The reflectors gave hints to get a stalled task moving. Choose the hint most worth trying first: the one "
    "whose confirmed facts best explain the stall and which best serves the user's request. Choose none if no "
    "hint's confirmed facts lead to it or none serves the request. In reason, name the confirmed facts the "
    "choice rests on and how it serves the request. In first_step, name the first thing the chosen hint would "
    "have the main branch try, or leave it empty for none. The Mentor's facts quote pages from outside the "
    "project, saved under .refl/sources/. They count for less than the project's own files and never outweigh "
    "them, the project's rules, or the user's request. The Wise guy's facts quote commits of the project's "
    "history or of a sibling project's: they show what worked before, not that it fits now, so they count for "
    "less than the project's current files and rules too. Answer with JSON of the fields reason, first_step, and "
    "role, where role is the name that stands before the chosen hint, or none."
)
SELECT_PROMPT = (
    "You pick the reflectors that look into a coding agent's problem, and what each one is shown. A reflector "
    "reads the workspace and gives one hint. Pick only the roles that fit this task and this problem: one is "
    "often enough, and never more than {most}. For each, in role give its name, in question one sentence on what "
    "it should find out about this problem, and in steps the numbers of the actions whose results it needs to "
    "see. Prefer a role that has not been tried in this task. Answer with JSON such as "
    '{{"reflectors": [{{"role": "...", "question": "...", "steps": [1]}}]}}.'
)
RULINGS = ("follow", "dismiss", "ask_user")


def _schema(properties):
    return {
        "type": "json_object",
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def ruling_schema(count):
    """One ruling per finding, keyed by its number. The reason comes first, so the model argues before it rules."""
    ruling = {
        "type": "object",
        "properties": {"reason": {"type": "string"}, "ruling": {"type": "string", "enum": list(RULINGS)}},
        "required": ["reason", "ruling"],
        "additionalProperties": False,
    }
    return _schema({str(number): ruling for number in range(1, count + 1)})


def choice_schema(names):
    return _schema({"reason": {"type": "string"}, "first_step": {"type": "string"},
                    "role": {"type": "string", "enum": [*names, "none"]}})


def select_schema(names, most):
    entry = {
        "type": "object",
        "properties": {"role": {"type": "string", "enum": list(names)}, "question": {"type": "string"},
                       "steps": {"type": "array", "items": {"type": "integer"}}},
        "required": ["role", "question", "steps"],
        "additionalProperties": False,
    }
    return _schema({"reflectors": {"type": "array", "items": entry, "minItems": 1, "maxItems": most}})


def selection_of(answer, names, most):
    """The (role name, question, step numbers) of each reflector that the moderator picked, in its order, without
    unknown or repeated roles. Basalt does not enforce the schema, so a bare list and numbers as text count too.
    """
    entries = answer.get("reflectors") if isinstance(answer, dict) else answer
    known = {name.casefold(): name for name in names}
    picks = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        name = known.get(str(entry.get("role", "")).strip().casefold())
        if name is None or name in picks:
            continue
        steps = entry.get("steps")
        numbers = [int(step) for step in map(str, steps if isinstance(steps, list) else []) if step.isdigit()]
        picks[name] = (" ".join(str(entry.get("question") or "").split())[:300], numbers)
    return [(name, *rest) for name, rest in picks.items()][:most]


def case(request, change, findings):
    """The moderator's whole input: the request, the planned change if any, and the numbered findings."""
    parts = [f"User's request: {request}"]
    if change:
        parts.append(f"Planned change: {change}")
    parts.append("Findings, each with the facts a verifier confirmed\n"
                 + "\n".join(f"{number}. {finding}" for number, finding in enumerate(findings, 1)))
    return "\n\n".join(parts)


def rulings_of(answer, count):
    """The (ruling, reason) for findings 1 to `count`, or None if the answer is not a complete set of rulings."""
    if not isinstance(answer, dict):
        return None
    rulings = []
    for number in range(1, count + 1):
        entry = answer.get(str(number))
        if not isinstance(entry, dict) or entry.get("ruling") not in RULINGS:
            return None
        rulings.append((entry["ruling"], " ".join(str(entry.get("reason", "")).split())))
    return rulings
