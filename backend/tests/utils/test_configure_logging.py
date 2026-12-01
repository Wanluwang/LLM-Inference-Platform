
import json

import pytest
import structlog

from src.utils.helpers import configure_logging


@pytest.fixture(autouse=True)
def reset_structlog():
    """Reset structlog configuration before and after each test."""
    structlog.reset_defaults()
    yield
    structlog.reset_defaults()


def test_configure_logging_outputs_json(capsys):
    """Verify logs are emitted in JSON format."""

    configure_logging(level="info")

    logger = structlog.get_logger("test_logger")
    logger.info("request_received", request_id="req_001")

    captured = capsys.readouterr()

    log_entry = json.loads(captured.out.strip())

    assert log_entry["event"] == "request_received"
    assert log_entry["level"] == "info"
    assert log_entry["request_id"] == "req_001"
    assert "timestamp" in log_entry


def test_configure_logging_filters_debug_at_info_level(capsys):
    """Verify DEBUG logs are filtered when level is INFO."""

    configure_logging(level="info")

    logger = structlog.get_logger("test_logger")
    logger.debug("debug_message")
    logger.info("info_message")

    captured = capsys.readouterr()

    output = captured.out.strip().splitlines()

    assert len(output) == 1

    log_entry = json.loads(output[0])

    assert log_entry["event"] == "info_message"
    assert log_entry["level"] == "info"


def test_configure_logging_allows_debug_at_debug_level(capsys):
    """Verify DEBUG logs are emitted when level is DEBUG."""

    configure_logging(level="debug")

    logger = structlog.get_logger("test_logger")
    logger.debug("debug_message")

    captured = capsys.readouterr()

    log_entry = json.loads(captured.out.strip())

    assert log_entry["event"] == "debug_message"
    assert log_entry["level"] == "debug"


@pytest.mark.parametrize(
    "level",
    ["warning", "error", "critical"],
)
def test_configure_logging_respects_log_level(level, capsys):
    """Verify configured log levels allow messages at their threshold."""

    configure_logging(level=level)

    logger = structlog.get_logger("test_logger")

    getattr(logger, level)("threshold_message")

    captured = capsys.readouterr()

    log_entry = json.loads(captured.out.strip())

    assert log_entry["event"] == "threshold_message"
    assert log_entry["level"] == level


def test_configure_logging_invalid_level():
    """Verify invalid logging levels raise an error."""

    with pytest.raises(AttributeError):
        configure_logging(level="invalid_level")
