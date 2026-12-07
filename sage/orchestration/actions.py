"""Decode the textual actions exchanged by the SAGE planner and worker."""

import json
import re

from sage.orchestration.conversation import visible_text


_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
# Planner training traces use lowercase tags around a JSON object. The worker
# protocol has its own envelope and accepts case-insensitive tags.
_DELEGATION = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def answer_text(text: str) -> str | None:
    match = _ANSWER.search(text)
    return match.group(1).strip() if match else None


def delegate_context(value) -> str:
    """A compact JSON string keeps structured handoffs inside one prompt field."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        return str(value).strip()


def planner_delegations(text: str) -> list[dict]:
    """Read the single delegation a planner turn can issue before seeing evidence."""
    envelopes = _DELEGATION.findall(text)
    if len(envelopes) != 1:
        return []
    payload = envelopes[0]
    try:
        call = json.loads(payload)
    except json.JSONDecodeError:
        # Some archived model replies escaped the JSON quotes inside the tag.
        try:
            call = json.loads(payload.replace('\\"', '"').replace("\\'", "'"))
        except json.JSONDecodeError:
            return []
    if call.get("tool_name") != "delegate_agent":
        return []
    args = call.get("arguments", {})
    if not isinstance(args, dict) or (call.get("skill") and not args.get("skill")):
        return []
    instruction = str(args.get("instruction", "")).strip()
    if not instruction:
        return []
    task = {"instruction": instruction}
    if args.get("context") is not None:
        task["context"] = delegate_context(args["context"])
    if args.get("skill"):
        task["skill"] = args["skill"]
    if args.get("model"):
        task["model"] = str(args["model"]).strip()
    if call.get("call_id"):
        task["call_id"] = call["call_id"]
    return [task]


def planner_action(text: str, example: str) -> tuple[str, str | dict]:
    """Return a final answer, one delegation or the exact repair prompt for the next turn.

    A fabricated observation or an unbalanced tag takes precedence over any
    apparent answer. This keeps an invalid turn from terminating the question.
    """
    answer = answer_text(text)
    tasks = planner_delegations(text)
    if re.search(r"</?tool_response\b", text, re.IGNORECASE):
        return "error", (
            "Invalid output format: do not generate <tool_response>. "
            "tool_response is provided only by the environment after a valid delegate_agent call. "
            f"Delegate with {example} or answer with <answer>...</answer>."
        )
    tags = text.lower()
    if tags.count("<tool_call>") != tags.count("</tool_call>"):
        return "error", (
            "Invalid tool call format: your response opened <tool_call> but did not close it correctly. "
            "Re-emit exactly one complete delegate_agent call, ending with </tool_call>. Copy this canonical example and keep valid JSON:\n"
            f"{example}\n"
            "Do not add analysis text or an answer in the same response."
        )
    if _TOOL.search(text) and not tasks:
        return "error", (
            "Invalid tool call format. Use exactly one canonical delegate_agent call with valid JSON:\n"
            f"{example}\n"
            "Use the exact fields shown in the canonical example. Add context only if prior SubAgent evidence is needed."
        )
    if tasks and answer:
        return "error", (
            "Invalid output format: use exactly one action per response. "
            f'Either delegate one subtask with {example} '
            'or answer with <answer>...</answer>, not both. For multiple-choice tasks, the answer must be one original option letter or option text.'
        )
    if answer:
        return "answer", answer
    if tasks:
        return "delegate", tasks[0]
    return "error", (
        "I couldn't parse your response. Please either copy the canonical delegate format exactly:\n"
        f'{example}\n'
        "Or provide the final answer as <answer>...</answer>. For multiple-choice tasks, answer with one original option letter or option text; do not output unrelated uncertainty text."
    )


def _python_action(payload: str) -> tuple[str, str | dict]:
    try:
        call = json.loads(payload.strip())
    except json.JSONDecodeError as exc:
        return "error", f"Invalid JSON in <tool_call>: {exc}"
    if not isinstance(call, dict):
        return "error", "<tool_call> payload must be a JSON object"
    if call.get("name") != "code_interpreter":
        return "error", "<tool_call> must use name='code_interpreter'"
    arguments = call.get("arguments")
    if not isinstance(arguments, dict):
        return "error", "<tool_call> arguments must be an object"
    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        return "error", "<tool_call> arguments.code must be a non-empty string"
    return "function_call", {"tool_name": "code_interpreter", "parameters": {"code": code}}


def worker_action(text: str, *, strict: bool = True) -> tuple[str, str | dict]:
    """Read one worker action. With thinking disabled the tag may occur inside prose.

    Count both kinds of tag before choosing an action. Error strings become
    feedback on the next turn and are part of the model-visible protocol.
    """
    text = visible_text(text)
    tools = list(_TOOL.finditer(text))
    answers = list(_ANSWER.finditer(text))
    if len(tools) + len(answers) > 1:
        return "error", "Expected exactly one <tool_call> or <answer> tag, got multiple tags"
    if tools:
        match = _TOOL.fullmatch(text) if strict else tools[0]
        if match:
            return _python_action(match.group(1))
    if answers:
        match = _ANSWER.fullmatch(text) if strict else answers[0]
        if match:
            return "answer", match.group(1).strip()
    if tools or answers:
        return "error", "Malformed or non-canonical SubAgent output"
    return "text", text
