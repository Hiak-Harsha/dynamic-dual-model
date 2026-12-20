"""Groq provider adapter for the Universal Model Runtime."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from base import (
    ModelProvider,
    ProviderCapabilities,
    ProviderResponse,
    ToolCall,
    ToolDef,
    count_tokens,
)


class GroqProvider(ModelProvider):
    """Model provider backed by the Groq Chat Completions API."""

    name: str = "groq"

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        request_fn: Optional[Any] = None,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.base_url = "https://api.groq.com/openai/v1"
        self.timeout = timeout
        self._request_fn = request_fn

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_reasoning_effort=False,
            supports_prompt_cache=False,
            supports_structured_output=True,
            supports_native_tool_history=True,
            supports_reasoning_usage=False,
            supports_tool_calls=True,
        )

    def _post(
        self,
        endpoint: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Send a JSON POST request to the Groq API."""

        if self._request_fn is not None:
            return self._request_fn(endpoint, payload)

        if not self.api_key:
            raise ValueError("GROQ_API_KEY is required")

        url = f"{self.base_url}{endpoint}"
        body = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "DualModeAgent/9.2",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                req, timeout=self.timeout
            ) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode(
                "utf-8", errors="replace"
            )

            raise RuntimeError(
                f"Groq API returned HTTP {exc.code}: {error_body}"
            ) from exc

        except urllib.error.URLError as exc:
            raise ConnectionError(
                "Failed to connect to the Groq API"
            ) from exc

    def _parse_response(
        self,
        response: Dict[str, Any],
        messages: List[Any],
    ) -> ProviderResponse:
        """Convert a Groq response into a canonical ProviderResponse."""

        choices = response.get("choices") or []

        if not choices:
            raise ValueError("Groq response contains no choices")

        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""

        tool_calls: List[ToolCall] = []

        for raw_tool in message.get("tool_calls") or []:
            function = raw_tool.get("function") or {}
            arguments = function.get("arguments", "{}")

            if isinstance(arguments, str):
                arguments = json.loads(arguments)

            if not isinstance(arguments, dict):
                raise ValueError(
                    "Groq tool arguments must be a JSON object"
                )

            tool_calls.append(
                ToolCall(
                    id=raw_tool["id"],
                    name=function["name"],
                    arguments=arguments,
                )
            )

        usage = response.get("usage") or {}

        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            stop_reason = "max_tokens"
        elif tool_calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"

        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")

        if input_tokens is None:
            input_tokens = count_tokens(messages)

        if output_tokens is None:
            output_tokens = count_tokens(text)

        return ProviderResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            raw=response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=0,
            cache_write_tokens=0,
            request_id=response.get("id"),
            native_assistant_turn=message,
        )

    def classify(
        self,
        user_message: str,
        recent_summary: str,
    ) -> str:
        """Classify a request into one of the two execution modes."""

        prompt = (
            "Classify the following request as 'muscle_memory' "
            "for simple questions, greetings, or routine tasks, "
            "or 'full_brain' for complex reasoning, coding, "
            "debugging, or tool usage.\n\n"
            f"User message: {user_message}\n"
            f"Context: {recent_summary}\n\n"
            "Respond only with 'muscle_memory' or 'full_brain'."
        )

        messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "stream": False,
        }

        response = self._post("/chat/completions", payload)
        result = self._parse_response(response, messages)

        classification = result.text.strip().lower()

        if classification == "muscle_memory":
            return "muscle_memory"

        return "full_brain"

    def route_classify(
        self,
        user_message: str,
        recent_summary: str,
    ) -> Dict[str, Any]:
        """Return structured routing information."""

        prompt = (
            "Analyze the following request for execution routing.\n"
            f"User message: {user_message}\n"
            f"Context: {recent_summary}\n\n"
            "Return a JSON object containing:\n"
            "pathway: muscle or full_brain,\n"
            "confidence: number between 0 and 1,\n"
            "context_required: boolean,\n"
            "tools_required: boolean,\n"
            "freshness_required: boolean,\n"
            "novelty: number between 0 and 1,\n"
            "risk: low, medium, or high,\n"
            "reasoning: string."
        )

        messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": 256,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "stream": False,
        }

        response = self._post("/chat/completions", payload)
        result = self._parse_response(response, messages)

        try:
            data = json.loads(result.text)

            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")

            pathway = data.get("pathway")

            if pathway not in ("muscle", "full_brain"):
                raise ValueError("Invalid pathway")

            confidence = float(data.get("confidence", 0.0))
            novelty = float(data.get("novelty", 0.0))

            if not 0 <= confidence <= 1:
                raise ValueError("Invalid confidence")

            if not 0 <= novelty <= 1:
                raise ValueError("Invalid novelty")

            return {
                "pathway": pathway,
                "confidence": confidence,
                "context_required": data.get(
                    "context_required"
                ) is True,
                "tools_required": data.get(
                    "tools_required", True
                ) is not False,
                "freshness_required": data.get(
                    "freshness_required"
                ) is True,
                "novelty": novelty,
                "risk": (
                    data["risk"]
                    if data.get("risk") in ("low", "medium", "high")
                    else "high"
                ),
                "reasoning": str(data.get("reasoning", "")),
                "_response": result,
            }

        except (ValueError, TypeError):
            return {
                "pathway": "full_brain",
                "confidence": 0.0,
                "context_required": True,
                "tools_required": True,
                "freshness_required": False,
                "novelty": 0.0,
                "risk": "high",
                "reasoning": "Invalid structured routing response.",
                "_response": result,
            }

    def muscle_memory_reply(
        self,
        user_message: str,
    ) -> ProviderResponse:
        """Generate a lightweight response without tools or history."""

        messages = [
            {"role": "user", "content": user_message}
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": 120,
            "temperature": 0.2,
            "stream": False,
        }

        response = self._post("/chat/completions", payload)
        return self._parse_response(response, messages)

    def full_brain_step(
        self,
        history: List[Any],
        tools: List[ToolDef],
        effort: str,
    ) -> ProviderResponse:
        """Execute one step of the full reasoning pathway."""

        token_budgets = {
            "low": 1024,
            "medium": 4096,
            "high": 8192,
        }

        messages = list(history)

        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": token_budgets.get(
                effort, 4096
            ),
            "temperature": 0.2,
            "stream": False,
        }

        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]

            payload["tool_choice"] = "auto"

        response = self._post("/chat/completions", payload)
        return self._parse_response(response, messages)

    def summarize_history_step(
        self,
        history_text: str,
    ) -> ProviderResponse:
        """Summarize history while preserving token accounting."""

        messages = [
            {
                "role": "system",
                "content": (
                    "Summarize the conversation in 3-5 sentences. "
                    "Preserve important facts, decisions, and context."
                ),
            },
            {
                "role": "user",
                "content": history_text,
            },
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": 256,
            "temperature": 0.0,
            "stream": False,
        }

        response = self._post("/chat/completions", payload)
        return self._parse_response(response, messages)

    def summarize_history(
        self,
        history_text: str,
    ) -> str:
        """Return the summarized conversation as text."""

        return self.summarize_history_step(history_text).text

    def append_user_turn(
        self,
        history: List[Any],
        text: str,
    ) -> None:
        """Append a user message to conversation history."""

        history.append({
            "role": "user",
            "content": text,
        })

    def append_assistant_turn(
        self,
        history: List[Any],
        resp: ProviderResponse,
    ) -> None:
        """Append assistant text and tool calls to history."""

        message = {
            "role": "assistant",
            "content": resp.text or None,
        }

        if resp.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in resp.tool_calls
            ]

        history.append(message)

    def append_tool_results(
        self,
        history: List[Any],
        tool_calls: List[ToolCall],
        results: Dict[str, str],
    ) -> None:
        """Append tool execution results using their call IDs."""

        for call in tool_calls:
            history.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": results.get(
                    call.id, "Tool result unavailable."
                ),
            })
