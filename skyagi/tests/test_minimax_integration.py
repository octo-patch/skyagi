"""Integration tests for MiniMax model provider.

These tests verify the end-to-end integration with the MiniMax API.
They require MINIMAX_API_KEY to be set in the environment.
"""

import os

import pytest

# Skip all tests in this module if MINIMAX_API_KEY is not set
pytestmark = pytest.mark.skipif(
    not os.environ.get("MINIMAX_API_KEY"),
    reason="MINIMAX_API_KEY not set",
)


class TestMiniMaxLLMIntegration:
    """Integration tests for MiniMax LLM via OpenAI-compatible API."""

    def test_minimax_m27_chat_completion(self):
        import openai

        client = openai.OpenAI(
            api_key=os.environ["MINIMAX_API_KEY"],
            base_url="https://api.minimax.io/v1",
        )
        response = client.chat.completions.create(
            model="MiniMax-M2.7",
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_tokens=50,
            temperature=0.7,
        )
        assert response.choices[0].message.content
        assert len(response.choices[0].message.content) > 0

    def test_minimax_m27_highspeed_chat_completion(self):
        import openai

        client = openai.OpenAI(
            api_key=os.environ["MINIMAX_API_KEY"],
            base_url="https://api.minimax.io/v1",
        )
        response = client.chat.completions.create(
            model="MiniMax-M2.7-highspeed",
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_tokens=50,
            temperature=0.7,
        )
        assert response.choices[0].message.content
        assert len(response.choices[0].message.content) > 0

    def test_minimax_load_from_settings(self):
        from skyagi.model import load_llm_from_config
        from skyagi.settings import load_model_setting

        settings = load_model_setting("minimax-m2.7")
        settings.llm.openai_api_key = os.environ["MINIMAX_API_KEY"]
        llm = load_llm_from_config(settings.llm)
        assert llm is not None
