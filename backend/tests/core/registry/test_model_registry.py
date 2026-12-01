from pathlib import Path

from core.registry.model_registry import ModelRegistry


def test_register_model(tmp_path):
    # Create a fake model artifact
    model_dir = tmp_path / "fake_model"
    model_dir.mkdir()

    (model_dir / "config.json").write_text(
        '{"model_type": "llama"}'
    )
    (model_dir / "weights.bin").write_bytes(b"fake model weights")

    # Use temporary MLflow database
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"

    registry = ModelRegistry(
        tracking_uri=tracking_uri,
    )

    version = registry.register(
        model_name="llama-test",
        artifact_path=str(model_dir),
        description="Test model registration",
    )

    assert version.name == "llama-test"
    assert version.version == 1
    
def test_list_models(tmp_path):
    model_dir = tmp_path / "fake_model"
    model_dir.mkdir()

    (model_dir / "config.json").write_text(
        '{"model_type": "llama"}'
    )

    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"

    registry = ModelRegistry(tracking_uri=tracking_uri)

    registry.register(
        model_name="llama-test",
        artifact_path=str(model_dir),
        description="Test model",
    )

    models = registry.list_models()

    assert len(models) == 1
    assert models[0].name == "llama-test"
    
def test_get_model(tmp_path):
    model_dir = tmp_path / "fake_model"
    model_dir.mkdir()

    (model_dir / "config.json").write_text(
        '{"model_type": "llama"}'
    )

    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"

    registry = ModelRegistry(tracking_uri=tracking_uri)

    registry.register(
        model_name="llama-test",
        artifact_path=str(model_dir),
        description="Test model",
    )

    model = registry.get_model("llama-test")

    assert model.name == "llama-test"
    assert model.description == "Test model"
    assert len(model.latest_versions) == 1
    assert model.latest_versions[0].version == 1