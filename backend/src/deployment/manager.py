from enum import Enum
from uuid import uuid4
import time
from typing import Callable


class DeploymentStatus(str, Enum):
    PENDING = "pending"
    DEPLOYING = "deploying"
    HEALTHY = "healthy"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    
from dataclasses import dataclass
from typing import Optional


@dataclass
class Deployment:
    deployment_id: str
    model_id: str
    version: str
    strategy: str

    status: DeploymentStatus = DeploymentStatus.PENDING
    current_traffic_pct: float = 0.0
    error_rate: float = 0.0
    rollback_reason: Optional[str] = None
    last_traffic_update: Optional[float] = None
    previous_version: Optional[str] = None
    instances_total: int = 0
    instances_updated: int = 0
    
class DeploymentManager:
    def __init__(self, strategy: str = "blue_green", clock: Callable[[], float] = time.time, instance_count: int = 4):
        supported_strategies = {
            "blue_green",
            "canary",
            "rolling",
        }

        if strategy not in supported_strategies:
            raise ValueError(
                f"Unsupported deployment strategy: {strategy}"
            )
        if instance_count < 1:
            raise ValueError("instance_count must be positive")
        self.deployments: dict[str, Deployment] = {}
        self.active_versions: dict[str, str] = {}
        self.strategy = strategy
        self.clock = clock
        self.instance_count = instance_count

    def deploy(self, model_id: str, version: str) -> Deployment:
        deployment = Deployment(
            deployment_id=str(uuid4()),
            model_id=model_id,
            version=version,
            strategy=self.strategy,
            previous_version=self.active_versions.get(model_id),
            instances_total=(
                self.instance_count if self.strategy == "rolling" else 0
            ),
        )

        self.deployments[deployment.deployment_id] = deployment
        
        if self.strategy == "blue_green":
            self._blue_green(deployment)
        elif self.strategy == "canary":
            self._canary(deployment)
        elif self.strategy == "rolling":
            self._rolling(deployment)
        else:
            raise ValueError(f"Unsupported deployment strategy: {self.strategy}")

        return deployment
    
    def _blue_green(self, deployment: Deployment) -> None:
        deployment.status = DeploymentStatus.DEPLOYING

        # 新版本立即接管 100% 流量
        deployment.current_traffic_pct = 100.0

        # 更新当前线上版本
        self.active_versions[deployment.model_id] = deployment.version

        deployment.status = DeploymentStatus.HEALTHY
        
    def _canary(self, deployment: Deployment) -> None:
        deployment.status = DeploymentStatus.DEPLOYING

        # 新版本先接收 5% 流量
        deployment.current_traffic_pct = 5.0
        deployment.last_traffic_update = self.clock()
        
    def advance_canary(self, deployment_id: str) -> None:
        deployment = self.deployments[deployment_id]

        if deployment.strategy != "canary":
            raise ValueError("Only canary deployments can advance traffic")

        if deployment.status != DeploymentStatus.DEPLOYING:
            return

        # 先检查错误率，不必等待 300 秒
        if deployment.error_rate > 0.02:
            self.rollback(
                deployment_id,
                reason=f"Error rate exceeded 2%: {deployment.error_rate:.2%}",
            )
            return

        now = self.clock()
        elapsed = now - deployment.last_traffic_update

        if elapsed < 300:
            return

        deployment.current_traffic_pct = min(
            deployment.current_traffic_pct + 10.0,
            100.0,
        )

        deployment.last_traffic_update = now

        if deployment.current_traffic_pct >= 100.0:
            deployment.status = DeploymentStatus.HEALTHY
            self.active_versions[deployment.model_id] = deployment.version
            
    def rollback(self, deployment_id: str, reason: str) -> Deployment:
        deployment = self.deployments[deployment_id]

        deployment.status = DeploymentStatus.ROLLED_BACK
        deployment.current_traffic_pct = 0.0
        deployment.rollback_reason = reason

        # 恢复之前的线上版本
        if deployment.previous_version is not None:
            self.active_versions[deployment.model_id] = (
                deployment.previous_version
            )
        else:
            # 没有旧版本，说明之前没有线上版本
            self.active_versions.pop(deployment.model_id, None)

        return deployment
    
    def _rolling(self, deployment: Deployment) -> None:
        deployment.status = DeploymentStatus.DEPLOYING
        deployment.instances_updated = 0
        
    def advance_rolling(self, deployment_id: str) -> None:
        deployment = self.deployments[deployment_id]

        if deployment.strategy != "rolling":
            raise ValueError("Only rolling deployments can advance instances")

        if deployment.status != DeploymentStatus.DEPLOYING:
            return

        if deployment.instances_updated >= deployment.instances_total:
            return

        # 模拟替换一个实例
        deployment.instances_updated += 1

        # 所有实例替换完成
        if deployment.instances_updated == deployment.instances_total:
            deployment.status = DeploymentStatus.HEALTHY
            deployment.current_traffic_pct = 100.0
            self.active_versions[deployment.model_id] = deployment.version
            
    def get_status(self, deployment_id: str) -> Deployment:
        return self.deployments[deployment_id]
    
    def list_deployments(self) -> list[Deployment]:
        return list(self.deployments.values())