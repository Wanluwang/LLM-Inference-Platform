from deployment.manager import DeploymentStatus


def test_deployment_status_values():
    assert DeploymentStatus.PENDING.value == "pending"
    assert DeploymentStatus.DEPLOYING.value == "deploying"
    assert DeploymentStatus.HEALTHY.value == "healthy"
    assert DeploymentStatus.FAILED.value == "failed"
    assert DeploymentStatus.ROLLED_BACK.value == "rolled_back"
    
from deployment.manager import Deployment, DeploymentStatus


def test_deployment_creation():
    deployment = Deployment(
        deployment_id="deploy-001",
        model_id="llama-3",
        version="v2",
        strategy="blue_green",
    )

    assert deployment.deployment_id == "deploy-001"
    assert deployment.model_id == "llama-3"
    assert deployment.version == "v2"
    assert deployment.strategy == "blue_green"

    assert deployment.status == DeploymentStatus.PENDING
    assert deployment.current_traffic_pct == 0.0
    assert deployment.error_rate == 0.0
    assert deployment.rollback_reason is None
    
from deployment.manager import Deployment, DeploymentManager, DeploymentStatus


def test_deployment_manager_initialization():
    manager = DeploymentManager()

    assert manager.deployments == {}
    assert manager.active_versions == {}
    
def test_deploy_creates_deployment():
    manager = DeploymentManager(strategy="canary")

    deployment = manager.deploy(
        model_id="llama-3",
        version="v2",
    )

    assert deployment.model_id == "llama-3"
    assert deployment.version == "v2"
    assert deployment.strategy == "canary"
    assert deployment.status == DeploymentStatus.DEPLOYING

    assert deployment.deployment_id in manager.deployments
    assert manager.deployments[deployment.deployment_id] is deployment
    
def test_blue_green_deployment():
    manager = DeploymentManager(strategy="blue_green")

    # 假设线上当前运行 v1
    manager.active_versions["llama-3"] = "v1"

    deployment = manager.deploy("llama-3", "v2")

    assert deployment.status == DeploymentStatus.HEALTHY
    assert deployment.current_traffic_pct == 100.0

    assert manager.active_versions["llama-3"] == "v2"
    
def test_canary_deployment_starts_with_5_percent_traffic():
    manager = DeploymentManager(strategy="canary")

    manager.active_versions["llama-3"] = "v1"

    deployment = manager.deploy("llama-3", "v2")

    assert deployment.status == DeploymentStatus.DEPLOYING
    assert deployment.current_traffic_pct == 5.0

    # Canary 开始时，旧版本仍然是主版本
    assert manager.active_versions["llama-3"] == "v1"
    
def test_canary_increases_traffic_after_300_seconds():
    current_time = [1000.0]

    manager = DeploymentManager(
        strategy="canary",
        clock=lambda: current_time[0],
    )

    deployment = manager.deploy("llama-3", "v2")

    assert deployment.current_traffic_pct == 5.0

    # 时间前进 299 秒，还不能增加流量
    current_time[0] += 299
    manager.advance_canary(deployment.deployment_id)

    assert deployment.current_traffic_pct == 5.0

    # 再前进 1 秒，达到 300 秒
    current_time[0] += 1
    manager.advance_canary(deployment.deployment_id)

    assert deployment.current_traffic_pct == 15.0
    
def test_canary_auto_rollback_when_error_rate_exceeds_2_percent():
    manager = DeploymentManager(strategy="canary")
    manager.active_versions["llama-3"] = "v1"

    deployment = manager.deploy("llama-3", "v2")

    # 模拟新版本错误率达到 2.5%
    deployment.error_rate = 0.025

    manager.advance_canary(deployment.deployment_id)

    assert deployment.status == DeploymentStatus.ROLLED_BACK
    assert deployment.current_traffic_pct == 0.0
    assert deployment.rollback_reason is not None

    # 旧版本应该继续作为线上版本
    assert manager.active_versions["llama-3"] == "v1"
    
def test_manual_rollback():
    manager = DeploymentManager(strategy="blue_green")

    # 当前线上版本
    manager.active_versions["llama-3"] = "v1"

    # 部署 v2
    deployment = manager.deploy("llama-3", "v2")

    assert manager.active_versions["llama-3"] == "v2"

    # 手动回滚
    manager.rollback(
        deployment.deployment_id,
        reason="High latency detected",
    )

    assert deployment.status == DeploymentStatus.ROLLED_BACK
    assert deployment.current_traffic_pct == 0.0
    assert deployment.rollback_reason == "High latency detected"

    # 恢复旧版本
    assert manager.active_versions["llama-3"] == "v1"
    
def test_rolling_deployment():
    manager = DeploymentManager(
        strategy="rolling",
        instance_count=4,
    )

    manager.active_versions["llama-3"] = "v1"

    deployment = manager.deploy("llama-3", "v2")

    assert deployment.status == DeploymentStatus.DEPLOYING
    assert deployment.instances_total == 4
    assert deployment.instances_updated == 0

    manager.advance_rolling(deployment.deployment_id)

    assert deployment.instances_updated == 1
    assert deployment.status == DeploymentStatus.DEPLOYING

    # 替换剩余 3 个实例
    manager.advance_rolling(deployment.deployment_id)
    manager.advance_rolling(deployment.deployment_id)
    manager.advance_rolling(deployment.deployment_id)

    assert deployment.instances_updated == 4
    assert deployment.status == DeploymentStatus.HEALTHY
    assert manager.active_versions["llama-3"] == "v2"
    
def test_deployment_manager_instance_count():
    manager = DeploymentManager(
        strategy="rolling",
        instance_count=6,
    )

    assert manager.instance_count == 6
    
def test_rolling_does_not_update_after_completion():
    manager = DeploymentManager(
        strategy="rolling",
        instance_count=2,
    )

    deployment = manager.deploy("llama-3", "v2")

    manager.advance_rolling(deployment.deployment_id)
    manager.advance_rolling(deployment.deployment_id)

    assert deployment.instances_updated == 2
    assert deployment.status == DeploymentStatus.HEALTHY

    # 再调用一次，不应该超过总实例数
    manager.advance_rolling(deployment.deployment_id)

    assert deployment.instances_updated == 2
    
def test_get_status():
    manager = DeploymentManager(strategy="blue_green")

    deployment = manager.deploy("llama-3", "v2")

    result = manager.get_status(deployment.deployment_id)

    assert result is deployment
    assert result.model_id == "llama-3"
    assert result.version == "v2"
    assert result.status == DeploymentStatus.HEALTHY
    
def test_list_deployments():
    manager = DeploymentManager(strategy="blue_green")

    deployment1 = manager.deploy("llama-3", "v2")
    deployment2 = manager.deploy("qwen-3", "v3")

    result = manager.list_deployments()

    assert len(result) == 2
    assert deployment1 in result
    assert deployment2 in result
    
import pytest

def test_invalid_deployment_strategy():
    with pytest.raises(ValueError, match="Unsupported deployment strategy"):
        DeploymentManager(strategy="invalid")

def test_invalid_instance_count():
    with pytest.raises(ValueError, match="instance_count must be positive"):
        DeploymentManager(
            strategy="rolling",
            instance_count=0,
        )
        
def test_canary_completes_at_100_percent():
    current_time = [1000.0]

    manager = DeploymentManager(
        strategy="canary",
        clock=lambda: current_time[0],
    )

    deployment = manager.deploy("llama-3", "v2")

    # 从 5% 开始，推进 10 次，每次间隔 300 秒
    for _ in range(10):
        current_time[0] += 300
        manager.advance_canary(deployment.deployment_id)

    assert deployment.current_traffic_pct == 100.0
    assert deployment.status == DeploymentStatus.HEALTHY
    assert manager.active_versions["llama-3"] == "v2"