from monitoring.drift import DriftDetector
import pytest

def test_drift_detector_initializes():
    detector = DriftDetector()

    assert detector.window_size == 1000
    assert detector.z_threshold == 3.0

    assert "latency_ms" in detector.windows
    assert "prompt_tokens" in detector.windows
    assert "completion_tokens" in detector.windows

    assert len(detector.windows["latency_ms"]) == 0
    assert len(detector.windows["prompt_tokens"]) == 0
    assert len(detector.windows["completion_tokens"]) == 0
    
def test_observe_request_adds_metrics():
    detector = DriftDetector()

    detector.observe_request(
        latency_ms=120.5,
        prompt_tokens=500,
        completion_tokens=200,
    )

    assert list(detector.windows["latency_ms"]) == [120.5]
    assert list(detector.windows["prompt_tokens"]) == [500]
    assert list(detector.windows["completion_tokens"]) == [200]
    
def test_sliding_window_removes_oldest_value():
    detector = DriftDetector(window_size=3)

    for latency in [100, 110, 120, 130]:
        detector.observe_request(
            latency_ms=latency,
            prompt_tokens=500,
            completion_tokens=200,
        )

    assert list(detector.windows["latency_ms"]) == [110, 120, 130]
    assert len(detector.windows["latency_ms"]) == 3

    assert list(detector.windows["prompt_tokens"]) == [500, 500, 500]
    assert len(detector.windows["prompt_tokens"]) == 3
    
def test_calculate_z_score():
    detector = DriftDetector()

    for latency in [90, 100, 110]:
        detector.observe_request(
            latency_ms=latency,
            prompt_tokens=500,
            completion_tokens=200,
        )

    z_score = detector.calculate_z_score(
        metric="latency_ms",
        current=120,
    )

    assert z_score == pytest.approx(2.44949, rel=1e-4)
    
def test_check_drift_detects_anomaly():
    detector = DriftDetector(
        window_size=1000,
        z_threshold=3.0,
    )

    # 建立有正常波动的历史数据
    for i in range(100):
        latency = [90, 100, 110][i % 3]

        detector.observe_request(
            latency_ms=latency,
            prompt_tokens=500 + (i % 3) * 10,
            completion_tokens=200 + (i % 3) * 5,
        )

    # 加入一个异常请求
    detector.observe_request(
        latency_ms=200,
        prompt_tokens=510,
        completion_tokens=205,
    )

    alerts = detector.check_drift()

    assert alerts["latency_ms"] is True
    assert alerts["prompt_tokens"] is False
    assert alerts["completion_tokens"] is False
    
def test_get_report():
    detector = DriftDetector()

    for latency in [90, 100, 110]:
        detector.observe_request(
            latency_ms=latency,
            prompt_tokens=500,
            completion_tokens=200,
        )

    report = detector.get_report()

    latency_report = report["latency_ms"]

    assert latency_report["current"] == 110
    assert latency_report["mean"] == pytest.approx(95)
    assert latency_report["std"] == pytest.approx(5)
    assert latency_report["z_score"] == pytest.approx(3.0)
    assert latency_report["is_drift"] is False
    
def test_detect_drift_with_1000_normal_requests():
    detector = DriftDetector(
        window_size=1000,
        z_threshold=3.0,
    )

    # 1. 输入 1000 个正常请求
    for i in range(1000):
        detector.observe_request(
            latency_ms=100 + (i % 3) * 5,
            prompt_tokens=500 + (i % 3) * 10,
            completion_tokens=200 + (i % 3) * 5,
        )

    # 2. 输入一个异常请求
    detector.observe_request(
        latency_ms=300,
        prompt_tokens=510,
        completion_tokens=205,
    )

    # 3. 检查异常
    alerts = detector.check_drift()

    assert alerts["latency_ms"] is True
    assert alerts["prompt_tokens"] is False
    assert alerts["completion_tokens"] is False

    # 4. 检查详细报告
    report = detector.get_report()

    assert report["latency_ms"]["z_score"] > 3.0
    assert report["latency_ms"]["is_drift"] is True