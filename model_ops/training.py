import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from model_ops.config import SEED, WINDOW_SIZE
from model_ops.schema import (
    CATEGORICAL,
    DATASET_COLUMNS,
    FEATURE_NAMES,
    NUMERICAL,
    validate_labeled,
)

FEATURES = list(FEATURE_NAMES)


@dataclass
class TrainedModel:
    pipeline: Pipeline
    reference: pd.DataFrame
    params: dict
    metrics: dict
    trials: list[dict]
    inputs: dict


def distinct_examples(frame: pd.DataFrame) -> pd.DataFrame:
    agreed = frame.groupby(FEATURES)["churn"].transform("nunique").eq(1)
    return frame.loc[agreed].drop_duplicates(subset=FEATURES).reset_index(drop=True)


def load_partitions(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contents = path.read_bytes()
    checksum = path.with_suffix(".sha256")
    if (
        checksum.exists()
        and hashlib.sha256(contents).hexdigest() != checksum.read_text().split()[0]
    ):
        raise ValueError(f"Dataset checksum does not match {checksum.name}")
    data = pd.read_csv(io.BytesIO(contents), encoding="utf-8-sig")
    data.columns = [" ".join(column.split()) for column in data.columns]
    missing = set(DATASET_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing))}")
    data = data[list(DATASET_COLUMNS)].rename(columns=DATASET_COLUMNS)
    data = distinct_examples(validate_labeled(data))
    bootstrap, replay = split_labeled(data, 0.40)
    fit, validation = split_labeled(bootstrap, 0.20)
    return fit, validation, replay


def split_labeled(frame: pd.DataFrame, fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not enough_classes(frame, 2):
        raise ValueError("Both churn classes are required for a stratified data split")
    train, test = train_test_split(
        frame, test_size=fraction, stratify=frame["churn"], random_state=SEED
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def enough_classes(frame: pd.DataFrame, minimum: int) -> bool:
    counts = frame["churn"].value_counts()
    return all(counts.get(label, 0) >= minimum for label in (0, 1))


def novel_examples(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    known = pd.MultiIndex.from_frame(reference[FEATURES])
    return frame.loc[~pd.MultiIndex.from_frame(frame[FEATURES]).isin(known)].reset_index(drop=True)


def replay_cohorts(replay: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stable = replay.sample(n=WINDOW_SIZE, random_state=SEED)
    remainder = replay.drop(stable.index)
    low_usage = remainder.nsmallest(len(remainder) // 2, "seconds_of_use")
    shifted = low_usage.sample(n=2 * WINDOW_SIZE, random_state=SEED)
    return stable, shifted


def pipeline_for(estimator) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("numerical", StandardScaler(), list(NUMERICAL)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL),
            ),
        ]
    )
    return Pipeline([("features", preprocess), ("classifier", estimator)])


def probabilities(pipeline: Pipeline, features: pd.DataFrame):
    return pipeline.predict_proba(features[FEATURES])[:, 1]


def classification_metrics(pipeline: Pipeline, frame: pd.DataFrame) -> dict[str, float]:
    scores = probabilities(pipeline, frame)
    return {
        "average_precision": float(average_precision_score(frame["churn"], scores)),
        "roc_auc": float(roc_auc_score(frame["churn"], scores)),
        "prevalence": float(frame["churn"].mean()),
    }


def fit_candidates(train: pd.DataFrame, evaluation: pd.DataFrame, n_trials: int) -> TrainedModel:
    if not enough_classes(train, 3) or not enough_classes(evaluation, 1) or n_trials < 1:
        raise ValueError(
            "Training needs three examples per class, evaluation labels, and Optuna trials"
        )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def cross_validation(pipeline: Pipeline) -> float:
        scores = cross_val_score(
            pipeline,
            train[FEATURES],
            train["churn"],
            cv=folds,
            scoring="average_precision",
            error_score="raise",
        )
        return float(scores.mean())

    def boosted(params: dict) -> Pipeline:
        return pipeline_for(
            XGBClassifier(
                **params, random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="logloss"
            )
        )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 180, step=20),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.25, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        }
        return cross_validation(boosted(params))

    baseline = pipeline_for(LogisticRegression(max_iter=500, random_state=SEED))
    baseline_score = cross_validation(baseline)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    uses_xgboost = study.best_value > baseline_score
    selected = boosted(study.best_params) if uses_xgboost else baseline
    selected.fit(train[FEATURES], train["churn"])
    return TrainedModel(
        pipeline=selected,
        reference=train[FEATURES],
        params={
            "selected_classifier": "xgboost" if uses_xgboost else "logistic_regression",
            "seed": SEED,
            "optuna_trials": n_trials,
            **{f"xgb_{key}": value for key, value in study.best_params.items()},
        },
        metrics={
            **classification_metrics(selected, evaluation),
            "logistic_cv_average_precision": baseline_score,
            "xgboost_cv_average_precision": float(study.best_value),
        },
        trials=[
            {"trial": trial.number, "average_precision": trial.value, "params": trial.params}
            for trial in study.trials
        ],
        inputs={
            name: {
                "rows": len(frame),
                "sha256": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
            }
            for name, frame in (("training", train), ("evaluation", evaluation))
        },
    )
