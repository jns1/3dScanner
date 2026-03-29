import pytest

from turntable_scanner.settings import ConfigurationError, _command_from_env


def test_command_from_env_rejects_whitespace_only_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DA3_COMMAND", "   ")

    with pytest.raises(ConfigurationError, match="DA3_COMMAND"):
        _command_from_env("DA3_COMMAND", ("fallback",))


def test_command_from_env_rejects_malformed_quoting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CADRILLE_COMMAND", '"unterminated')

    with pytest.raises(ConfigurationError, match="CADRILLE_COMMAND"):
        _command_from_env("CADRILLE_COMMAND", ("fallback",))


def test_command_from_env_rejects_quoted_empty_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAD_RECODE_COMMAND", '""')

    with pytest.raises(ConfigurationError, match="CAD_RECODE_COMMAND"):
        _command_from_env("CAD_RECODE_COMMAND", ("fallback",))
