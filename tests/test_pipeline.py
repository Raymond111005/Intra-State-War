"""Correctness, leakage, determinism, and SHAP additivity tests for CS471 project."""
from pathlib import Path
import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from main import RANDOM_STATE, fit_default_models, parse_what_if
from src.data import (
    BASE_FEATURES,
    EXTENDED_CATEGORICAL,
    EXTENDED_NUMERIC,
    LEAKAGE_COLUMNS,
    build_preprocessor,
    load_battles,
)
from src.explain import verify_shap_additivity
from src.models import multiclass_brier_score

DATA_PATH = Path(__file__).resolve().parents[1] / 'battles.csv'


@pytest.fixture(scope='module')
def dataset():
    return load_battles(DATA_PATH, feature_set='extended')


@pytest.fixture(scope='module')
def split_and_models(dataset):
    _, X, y, war_groups, has_neg = dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    rf_pipe, cal_rf = fit_default_models(X_train, y_train, has_negatives=has_neg)
    return X_train, X_test, y_train, y_test, rf_pipe, cal_rf


def test_data_schema_and_no_leakage(dataset):
    df, X, y, war_groups, _ = dataset
    assert len(df) == len(X) == len(y) == len(war_groups) == 600
    assert set(y.unique()) == {-1, 0, 1}
    assert set(X.columns) == set(EXTENDED_NUMERIC + EXTENDED_CATEGORICAL)
    assert not (LEAKAGE_COLUMNS & set(X.columns)), 'Outcome leakage column found in X!'


def test_base_feature_set_loads_cleanly():
    _, X_base, y_base, _, _ = load_battles(DATA_PATH, feature_set='base')
    assert list(X_base.columns) == BASE_FEATURES
    assert len(X_base) == len(y_base) == 600


def test_preprocessor_handles_clean_and_kaggle_exports(dataset):
    _, X, _, _, _ = dataset
    sample = X.head(25).copy()
    sample.iloc[0, 0] = np.nan

    for has_neg in (False, True):
        pre = build_preprocessor(feature_set='extended', has_negatives=has_neg)
        X_out = pre.fit_transform(sample)
        assert not np.isnan(X_out).any()


def test_war_grouped_cv_has_zero_war_overlap(dataset):
    _, X, y, war_groups, _ = dataset
    sgkf = StratifiedGroupKFold(n_splits=5)
    for train_idx, val_idx in sgkf.split(X, y, war_groups):
        train_wars = set(war_groups.iloc[train_idx])
        val_wars = set(war_groups.iloc[val_idx])
        assert train_wars.isdisjoint(val_wars), 'Same war appeared in train and validation!'


def test_train_test_disjoint_and_valid_probabilities(split_and_models):
    X_train, X_test, _, y_test, _, cal_rf = split_and_models
    assert set(X_train.index).isdisjoint(set(X_test.index))

    probs = cal_rf.predict_proba(X_test)
    assert probs.shape == (len(X_test), 3)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    brier = multiclass_brier_score(y_test, probs, cal_rf.classes_)
    assert 0.0 <= brier <= 2.0


def test_training_is_deterministic(dataset, split_and_models):
    _, _, _, _, has_neg = dataset
    X_train, X_test, y_train, _, _, cal_rf_1 = split_and_models
    _, cal_rf_2 = fit_default_models(X_train, y_train, has_negatives=has_neg)

    assert np.array_equal(cal_rf_1.predict(X_test), cal_rf_2.predict(X_test))
    assert np.allclose(cal_rf_1.predict_proba(X_test), cal_rf_2.predict_proba(X_test))


def test_shap_additivity_exact(split_and_models):
    _, X_test, _, _, rf_pipe, _ = split_and_models
    ok, max_err = verify_shap_additivity(rf_pipe, X_test.head(20), atol=1e-4)
    assert ok, f'TreeSHAP additivity failed with max_err={max_err}'


def test_what_if_parser(dataset):
    _, X, _, _, _ = dataset
    cols = list(X.columns)

    row = parse_what_if(['aeroa=1', 'leada=2', 'post1=fd'], cols)
    assert row.shape == (1, len(cols))
    assert row.loc[0, 'aeroa'] == 1.0
    assert row.loc[0, 'leada'] == 2.0
    assert row.loc[0, 'post1'] == 'FD'

    with pytest.raises(ValueError):
        parse_what_if(['not_a_feature=1'], cols)
    with pytest.raises(ValueError):
        parse_what_if(['missing_equals'], cols)