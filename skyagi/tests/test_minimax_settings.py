"""Unit tests for MiniMax model settings and configuration."""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest


class TestMiniMaxModelSettings:
    """Test MiniMax preset model settings."""

    def test_minimax_m27_settings_registered(self):
        from skyagi.settings import model_setting_type_to_cls_dict

        assert "minimax-m2.7" in model_setting_type_to_cls_dict

    def test_minimax_m27_highspeed_settings_registered(self):
        from skyagi.settings import model_setting_type_to_cls_dict

        assert "minimax-m2.7-highspeed" in model_setting_type_to_cls_dict

    def test_minimax_m27_settings_values(self):
        from skyagi.settings import MiniMaxM27Settings

        settings = MiniMaxM27Settings()
        assert settings.type == "minimax-m2.7"
        assert settings.llm.type == "chatopenai"
        assert settings.llm.model == "MiniMax-M2.7"
        assert settings.llm.max_tokens == 1500
        assert settings.llm.openai_api_base == "https://api.minimax.io/v1"
        assert settings.llm.temperature == 0.7

    def test_minimax_m27_highspeed_settings_values(self):
        from skyagi.settings import MiniMaxM27HighspeedSettings

        settings = MiniMaxM27HighspeedSettings()
        assert settings.type == "minimax-m2.7-highspeed"
        assert settings.llm.type == "chatopenai"
        assert settings.llm.model == "MiniMax-M2.7-highspeed"
        assert settings.llm.max_tokens == 1500
        assert settings.llm.openai_api_base == "https://api.minimax.io/v1"
        assert settings.llm.temperature == 0.7

    def test_minimax_uses_openai_embeddings(self):
        from skyagi.settings import MiniMaxM27Settings

        settings = MiniMaxM27Settings()
        assert settings.embedding.type == "openaiembeddings"

    def test_load_minimax_model_setting(self):
        from skyagi.settings import load_model_setting

        settings = load_model_setting("minimax-m2.7")
        assert settings.type == "minimax-m2.7"
        assert settings.llm.model == "MiniMax-M2.7"

    def test_load_minimax_highspeed_model_setting(self):
        from skyagi.settings import load_model_setting

        settings = load_model_setting("minimax-m2.7-highspeed")
        assert settings.type == "minimax-m2.7-highspeed"
        assert settings.llm.model == "MiniMax-M2.7-highspeed"

    def test_get_all_model_settings_includes_minimax(self):
        from skyagi.settings import get_all_model_settings

        all_settings = get_all_model_settings()
        assert "minimax-m2.7" in all_settings
        assert "minimax-m2.7-highspeed" in all_settings

    def test_minimax_temperature_in_valid_range(self):
        from skyagi.settings import MiniMaxM27Settings

        settings = MiniMaxM27Settings()
        assert 0.0 < settings.llm.temperature <= 1.0

    def test_minimax_llm_settings_dict_includes_api_base(self):
        from skyagi.settings import MiniMaxM27Settings

        settings = MiniMaxM27Settings()
        llm_dict = settings.llm.dict()
        assert llm_dict["openai_api_base"] == "https://api.minimax.io/v1"
        assert llm_dict["model"] == "MiniMax-M2.7"


class TestMiniMaxConfig:
    """Test MiniMax token configuration."""

    def test_set_and_load_minimax_token(self):
        from skyagi.config import load_minimax_token, set_minimax_token
        from skyagi.util import load_json_value

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("skyagi.config.Path.home", return_value=Path(tmpdir)):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("MINIMAX_API_KEY", None)
                    set_minimax_token("test-minimax-key-123")
                    token = load_minimax_token()
                    assert token == "test-minimax-key-123"

    def test_load_minimax_token_from_env(self):
        from skyagi.config import load_minimax_token

        with patch.dict(os.environ, {"MINIMAX_API_KEY": "env-minimax-key-456"}):
            token = load_minimax_token()
            assert token == "env-minimax-key-456"

    def test_load_minimax_token_env_takes_precedence(self):
        from skyagi.config import load_minimax_token, set_minimax_token

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("skyagi.config.Path.home", return_value=Path(tmpdir)):
                set_minimax_token("config-key")
                with patch.dict(os.environ, {"MINIMAX_API_KEY": "env-key"}):
                    token = load_minimax_token()
                    assert token == "env-key"

    def test_load_minimax_token_empty_when_not_configured(self):
        from skyagi.config import load_minimax_token

        with patch.dict(os.environ, {}, clear=True):
            env_backup = os.environ.pop("MINIMAX_API_KEY", None)
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    with patch("skyagi.config.Path.home", return_value=Path(tmpdir)):
                        token = load_minimax_token()
                        assert token == ""
            finally:
                if env_backup is not None:
                    os.environ["MINIMAX_API_KEY"] = env_backup


class TestMiniMaxTokenVerification:
    """Test MiniMax token verification."""

    def test_verify_minimax_token_valid(self):
        from skyagi.util import verify_minimax_token

        assert verify_minimax_token("valid-key-123") == "OK"

    def test_verify_minimax_token_empty(self):
        from skyagi.util import verify_minimax_token

        result = verify_minimax_token("")
        assert result != "OK"
        assert "empty" in result.lower()

    def test_verify_minimax_token_none(self):
        from skyagi.util import verify_minimax_token

        result = verify_minimax_token(None)
        assert result != "OK"

    def test_verify_minimax_token_whitespace(self):
        from skyagi.util import verify_minimax_token

        result = verify_minimax_token("   ")
        assert result != "OK"


class TestMiniMaxModelFactory:
    """Test MiniMax model loading through the factory."""

    def test_minimax_llm_config_type_is_chatopenai(self):
        from skyagi.settings import MiniMaxM27Settings

        settings = MiniMaxM27Settings()
        config_dict = settings.llm.dict()
        assert config_dict["type"] == "chatopenai"

    def test_minimax_llm_config_dict_has_required_keys(self):
        from skyagi.settings import MiniMaxM27Settings

        settings = MiniMaxM27Settings()
        config_dict = settings.llm.dict()
        assert "type" in config_dict
        assert "model" in config_dict
        assert "openai_api_base" in config_dict
        assert "temperature" in config_dict
        assert "max_tokens" in config_dict

    def test_chatopenai_type_registered_in_model_registry(self):
        from skyagi.model import llm_type_to_cls_dict

        assert "chatopenai" in llm_type_to_cls_dict
