
"""Unit tests for the Groq provider adapter.

Tests HTTP authentication, error handling, tool calls,
token accounting, and request formatting without live API calls.
"""

import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from groq_provider import GroqProvider


def make_response(
    text="Groq response",
    tool_calls=None,
    finish_reason="stop",
):
    """Create a simulated Groq Chat Completions response."""

    message = {
        "role": "assistant",
        "content": text,
    }

    if tool_calls is not None:
        message["tool_calls"] = tool_calls

    return {
        "id": "chatcmpl-groq-test",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 40,
            "completion_tokens": 20,
            "total_tokens": 60,
        },
    }


def test_groq_http_authentication():
    """Groq sends the correct HTTP headers and endpoint."""

    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = json.dumps(
        make_response()
    ).encode("utf-8")

    provider = GroqProvider(api_key="fake_key")

    with patch(
        "urllib.request.urlopen",
        return_value=mock_response,
    ) as mock_urlopen:

        response = provider.muscle_memory_reply("Hello")

        request = mock_urlopen.call_args.args[0]

        assert request.full_url == (
            "https://api.groq.com/openai/v1/chat/completions"
        )
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == (
            "Bearer fake_key"
        )
        assert request.get_header("Content-type") == (
            "application/json"
        )
        assert request.get_header("User-agent") == (
            "DualModeAgent/9.2"
        )
        assert response.text == "Groq response"


def test_groq_missing_api_key():
    """Groq rejects requests without an API key."""

    with patch.dict("os.environ", {}, clear=True):
        provider = GroqProvider(api_key="")

        with pytest.raises(
            ValueError, match="GROQ_API_KEY"
        ):
            provider.muscle_memory_reply("Hello")


def test_groq_multiple_tool_calls():
    """Groq parses multiple function calls correctly."""

    calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": json.dumps(
                    {"path": "test.txt"}
                ),
            },
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "search",
                "arguments": json.dumps(
                    {"query": "Groq API"}
                ),
            },
        },
    ]

    provider = GroqProvider(
        request_fn=lambda endpoint, payload: make_response(
            text=None,
            tool_calls=calls,
            finish_reason="tool_calls",
        )
    )

    response = provider.full_brain_step(
        [{"role": "user", "content": "Read and search"}],
        [],
        effort="medium",
    )

    assert response.stop_reason == "tool_use"
    assert len(response.tool_calls) == 2

    assert response.tool_calls[0].id == "call_1"
    assert response.tool_calls[0].name == "read_file"
    assert response.tool_calls[0].arguments == {
        "path": "test.txt"
    }

    assert response.tool_calls[1].id == "call_2"
    assert response.tool_calls[1].name == "search"
    assert response.tool_calls[1].arguments == {
        "query": "Groq API"
    }


def test_groq_invalid_tool_arguments():
    """Malformed function arguments raise an error."""

    calls = [
        {
            "id": "call_invalid",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": "{invalid json",
            },
        }
    ]

    provider = GroqProvider(
        request_fn=lambda endpoint, payload: make_response(
            tool_calls=calls,
            finish_reason="tool_calls",
        )
    )

    with pytest.raises(ValueError):
        provider.full_brain_step([], [], effort="medium")


def test_groq_empty_choices():
    """Groq rejects responses without completion choices."""

    provider = GroqProvider(
        request_fn=lambda endpoint, payload: {
            "choices": []
        }
    )

    with pytest.raises(ValueError, match="choices"):
        provider.muscle_memory_reply("Hello")


def test_groq_token_accounting():
    """Groq preserves token usage returned by the API."""

    provider = GroqProvider(
        request_fn=lambda endpoint, payload: make_response()
    )

    response = provider.muscle_memory_reply("Hello")

    assert response.input_tokens == 40
    assert response.output_tokens == 20
    assert response.cache_read_tokens == 0
    assert response.cache_write_tokens == 0
    assert response.request_id == "chatcmpl-groq-test"


def test_groq_http_error_handling():
    """Groq handles unsuccessful HTTP responses."""

    provider = GroqProvider(api_key="fake_key")

    error = urllib.error.HTTPError(
        url="https://api.groq.com/openai/v1/chat/completions",
        code=429,
        msg="Too Many Requests",
        hdrs=None,
        fp=io.BytesIO(b'{"error": {"message": "Rate limit exceeded"}}'),
    )

    with patch(
        "urllib.request.urlopen",
        side_effect=error,
    ):
        with pytest.raises(RuntimeError, match="429.*Rate limit exceeded"):
            provider.muscle_memory_reply("Hello")


def test_groq_connection_error():
    """Groq handles network connection failures."""

    provider = GroqProvider(api_key="fake_key")

    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        with pytest.raises(ConnectionError):
            provider.muscle_memory_reply("Hello")


def test_groq_muscle_reply_token_limit():
    """Muscle Memory requests are limited to 120 tokens."""

    captured = []

    def mock_post(endpoint, payload):
        captured.append(payload)
        return make_response()

    provider = GroqProvider(request_fn=mock_post)

    provider.muscle_memory_reply("Quick question")

    assert captured[-1]["max_completion_tokens"] == 120
    assert "tools" not in captured[-1]
    assert captured[-1]["messages"] == [
        {"role": "user", "content": "Quick question"}
    ]


def test_groq_effort_token_mapping():
    """Higher effort levels receive larger token budgets."""

    captured = []

    def mock_post(endpoint, payload):
        captured.append(payload)
        return make_response()

    provider = GroqProvider(request_fn=mock_post)

    provider.full_brain_step([], [], effort="low")
    provider.full_brain_step([], [], effort="medium")
    provider.full_brain_step([], [], effort="high")

    budgets = [
        payload["max_completion_tokens"]
        for payload in captured
    ]

    assert 0 < budgets[0] < budgets[1] < budgets[2]
