import pytest

from model_ops.config import MODEL_NAME, Settings
from model_ops.monitoring import measure_drift
from model_ops.registry import Registry
from model_ops.schema import Features
from model_ops.training import FEATURES, fit_candidates, load_partitions, probabilities


def test_register_load_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")
    registry = Registry(f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}")
    fit, validation, _ = load_partitions(Settings.dataset)
    trained = fit_candidates(fit, validation, n_trials=1)
    version, metrics = registry.save_training("bootstrap:1", trained, {})

    assert registry.save_training("bootstrap:1", trained, {}) == (version, metrics)
    assert registry.training_result("bootstrap:1") == (version, metrics)
    pipeline = registry.load_pipeline(version)
    assert probabilities(pipeline, validation) == pytest.approx(
        probabilities(trained.pipeline, validation)
    )
    assert Features.model_validate(registry.smoke_input(version))
    assert registry.load_reference(version).equals(trained.reference.reset_index(drop=True))

    registry.sync_champion(version)
    champion = registry.client.get_model_version_by_alias(MODEL_NAME, "champion")
    assert int(champion.version) == version
    registry.sync_champion(None)

    snapshot, summary = measure_drift(validation[FEATURES], fit[FEATURES])
    run_id = registry.save_drift("drift:1", snapshot, summary)
    assert registry.save_drift("drift:1", snapshot, summary) == run_id
    assert {artifact.path for artifact in registry.client.list_artifacts(run_id)} == {
        "drift.html",
        "drift.json",
    }
