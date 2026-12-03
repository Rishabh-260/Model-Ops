from itertools import combinations

import numpy as np
import pytest
from pydantic import ValidationError

from model_ops.config import WINDOW_SIZE, Settings
from model_ops.monitoring import eligible_labels, measure_drift
from model_ops.schema import Features
from model_ops.training import (
    FEATURES,
    fit_candidates,
    load_partitions,
    probabilities,
    replay_cohorts,
)


@pytest.fixture(scope="module")
def partitions():
    return load_partitions(Settings.dataset)


def test_dataset_splits_are_disjoint_and_reproducible(partitions):
    for first, second in combinations(partitions, 2):
        assert first.merge(second, on=FEATURES).empty
        assert set(first["churn"]) == set(second["churn"]) == {0, 1}
    for expected, actual in zip(partitions, load_partitions(Settings.dataset), strict=True):
        assert expected.equals(actual)


def test_features_reject_non_integer_invalid_or_extra_values(partitions):
    valid = partitions[0].iloc[0][FEATURES].to_dict()
    assert Features.model_validate(valid).model_dump() == valid
    for bad in ({**valid, "complaint": True}, {**valid, "tariff_plan": 0}, {**valid, "churn": 1}):
        with pytest.raises(ValidationError):
            Features.model_validate(bad)


def test_training_is_reproducible(partitions):
    fit, validation, _ = partitions
    first = fit_candidates(fit, validation, n_trials=2)
    second = fit_candidates(fit, validation, n_trials=2)
    assert first.metrics["average_precision"] > first.metrics["prevalence"]
    assert first.params == second.params
    assert first.trials == second.trials
    np.testing.assert_allclose(
        probabilities(first.pipeline, validation), probabilities(second.pipeline, validation)
    )


def test_public_replay_has_two_drifted_windows_after_ordinary_traffic(partitions):
    fit, _, replay = partitions
    stable, shifted = replay_cohorts(replay)
    assert stable.index.intersection(shifted.index).empty
    assert not measure_drift(stable[FEATURES], fit[FEATURES])[1]["drifted"]
    for offset in (0, WINDOW_SIZE):
        window = shifted.iloc[offset : offset + WINDOW_SIZE]
        assert measure_drift(window[FEATURES], fit[FEATURES])[1]["drifted"]
        window_rows = [{"churn": value} for value in window["churn"]]
        assert eligible_labels(window_rows)
        for row in window_rows[:21]:
            row["churn"] = None
        assert eligible_labels(window_rows) is None
