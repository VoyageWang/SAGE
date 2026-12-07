"""Message history for one delegated subtask."""

import re
from dataclasses import dataclass, field

from PIL import Image


def visible_text(text: str) -> str:
    """Remove a leading reasoning block before interpreting the public action."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    match = re.fullmatch(r"<think>.*?</think>\s*(.*)", text, re.DOTALL)
    return match.group(1).strip() if match else text


def with_reasoning(text: str, reasoning: str, preserve: bool = True) -> str:
    text = text or ""
    return f"<think>{reasoning}</think>{text}" if preserve and reasoning else text


@dataclass
class SubtaskConversation:
    """A worker's model-visible messages, compact returned transcript and image handles.

    The model sees multimodal feedback and, when enabled, prior reasoning. The
    planner receives a compact report. Keeping the two histories separate also
    lets the saved trace reconstruct the exact input to each worker turn.
    """

    images: dict[str, Image.Image]
    messages: list[dict]
    transcript: list[dict]
    reasoning: dict[int, str] = field(default_factory=dict)
    turn: int = 0

    def record_reply(self, reply, preserve_reasoning: bool) -> tuple[str, list]:
        """Record the reply once and return the visible text and any native tool calls."""
        reasoning = ""
        native_calls = []
        if isinstance(reply, dict):
            text = reply.get("content") or ""
            reasoning = reply.get("reasoning") or reply.get("reasoning_content") or ""
            native_calls = reply.get("tool_calls") or []
        else:
            text = str(reply)

        message = {"role": "assistant", "content": with_reasoning(text, reasoning, preserve_reasoning)}
        if native_calls:
            message["tool_calls"] = native_calls
        if reasoning:
            self.reasoning[len(self.messages)] = reasoning
        self.messages.append(message)
        self.transcript.append({"role": "assistant", "content": text})
        return text, native_calls

    def estimated_context_tokens(self) -> int:
        """Use the worker's conference budget of one token per three characters and 1,000 per image."""
        total = 0
        for message in self.messages:
            content = message.get("content", "")
            if isinstance(content, str):
                total += len(content) // 3
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            total += len(part.get("text", "")) // 3
                        elif part.get("type") == "image_url":
                            total += 1000
        return total
