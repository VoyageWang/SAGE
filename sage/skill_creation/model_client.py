"""Optional OpenAI-compatible model client for skill optimizer plugins."""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field
from typing import Iterable

import requests


@dataclass
class ChatModelClient:
    model: str
    endpoints: list[str]
    api_key: str = "EMPTY"
    temperature: float = 0.2
    max_tokens: int = 2048
    enable_thinking: bool | None = False
    _cycle: object = field(init=False, repr=False)
    _session: requests.Session = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.endpoints:
            raise ValueError("endpoints must not be empty")
        self._cycle = itertools.cycle(self.endpoints)
        self._session = requests.Session()
        self._session.trust_env = False

    @classmethod
    def from_env(
        cls,
        model: str = "qwen3.5-9b",
        endpoints: str | None = None,
        enable_thinking: bool | None = False,
    ) -> "ChatModelClient":
        raw = endpoints or os.environ.get("SKILL_CREATOR_ENDPOINTS") or "http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1"
        return cls(model=model, endpoints=[x.strip() for x in raw.split(",") if x.strip()], enable_thinking=enable_thinking)

    def chat(self, messages: list[dict], **kwargs) -> str:
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        enable_thinking = kwargs.get("enable_thinking", self.enable_thinking)
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

        timeout = kwargs.get("timeout", 120)
        attempts = max(1, len(self.endpoints))
        last_error: Exception | None = None
        for _ in range(attempts):
            endpoint = next(self._cycle).rstrip("/")
            url = endpoint + "/chat/completions" if not endpoint.endswith("/chat/completions") else endpoint
            try:
                response = self._session.post(
                    url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                return message.get("content") or ""
            except requests.RequestException as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise RuntimeError("no model endpoint was attempted")
