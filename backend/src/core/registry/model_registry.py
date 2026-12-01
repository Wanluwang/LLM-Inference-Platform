
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


class ModelRegistry:

    def __init__(
        self,
        tracking_uri: str = "sqlite:///mlflow.db",
    ):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)

        self.client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

    def register(
        self,
        model_name: str,
        artifact_path: str,
        description: str = "",
    ):
        # 1. Create an MLflow run
        with mlflow.start_run() as run:
            # 2. Store model artifacts in MLflow
            mlflow.log_artifacts(
                artifact_path,
                artifact_path="model",
            )

            run_id = run.info.run_id

        # 3. Create registered model if it doesn't exist
        try:
            self.client.create_registered_model(
                model_name,
                description=description,
            )
        except MlflowException:
            # Model already exists
            pass

        # 4. Create a new model version
        model_version = self.client.create_model_version(
            name=model_name,
            source=f"runs:/{run_id}/model",
            run_id=run_id,
            description=description,
        )

        return model_version

    def list_models(self):
        return self.client.search_registered_models()

    def get_model(self, model_name: str):
        return self.client.get_registered_model(model_name)
