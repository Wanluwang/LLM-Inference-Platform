import pytest

from src.utils.helpers import timer


def test_timer_returns_original_result(monkeypatch, capsys):
    """Timer should return the decorated function's result."""

    timestamps = iter([1.0, 1.025])

    monkeypatch.setattr(
        "src.utils.helpers.time.perf_counter",
        lambda: next(timestamps),
    )

    @timer
    def add(a, b):
        return a + b

    result = add(3, 5)

    captured = capsys.readouterr()

    assert result == 8
    assert captured.out == "add took 25.0ms\n"


def test_timer_passes_arguments_correctly(monkeypatch, capsys):
    """Timer should correctly pass positional and keyword arguments."""

    timestamps = iter([2.0, 2.010])

    monkeypatch.setattr(
        "src.utils.helpers.time.perf_counter",
        lambda: next(timestamps),
    )

    @timer
    def greet(name, greeting="Hello"):
        return f"{greeting}, {name}!"

    result = greet("Wanlu", greeting="Welcome")

    captured = capsys.readouterr()

    assert result == "Welcome, Wanlu!"
    assert captured.out == "greet took 10.0ms\n"


def test_timer_preserves_function_metadata():
    """Timer should preserve the original function metadata."""

    @timer
    def inference():
        """Run model inference."""
        return "result"

    assert inference.__name__ == "inference"
    assert inference.__doc__ == "Run model inference."


def test_timer_executes_function_once(monkeypatch, capsys):
    """Timer should execute the decorated function exactly once."""

    timestamps = iter([3.0, 3.005])
    monkeypatch.setattr(
        "src.utils.helpers.time.perf_counter",
        lambda: next(timestamps),
    )

    call_count = 0

    @timer
    def process_request():
        nonlocal call_count
        call_count += 1
        return "completed"

    result = process_request()

    captured = capsys.readouterr()

    assert result == "completed"
    assert call_count == 1
    assert captured.out == "process_request took 5.0ms\n"


def test_timer_propagates_function_exception(monkeypatch, capsys):
    """Timer should propagate exceptions from the decorated function."""

    monkeypatch.setattr(
        "src.utils.helpers.time.perf_counter",
        lambda: 1.0,
    )

    @timer
    def failing_function():
        raise ValueError("inference failed")

    with pytest.raises(ValueError, match="inference failed"):
        failing_function()

    captured = capsys.readouterr()

    assert captured.out == ""