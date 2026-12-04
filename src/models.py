"""Hyperparameter tuning, probability calibration, and deferral analysis."""
from pathlib import Path
import time
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.data import LABEL_NAMES, build_preprocessor, load_battles

RANDOM_STATE = 471


def multiclass_brier_score(y_true, probs: np.ndarray, classes: np.ndarray) -> float:
    """Compute multiclass Brier score (lower is better; 0.0 is perfect)."""
    y_arr = np.asarray(y_true)
    y_onehot = np.zeros_like(probs, dtype=float)
    for idx, cls in enumerate(classes):
        y_onehot[y_arr == cls, idx] = 1.0
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def tune_and_calibrate(
    X_train,
    y_train,
    groups_train,
    feature_set: str = 'extended',
    has_negatives: bool = False,
):
    """Tune a Random Forest via war-grouped CV, then fit a sigmoid-calibrated wrapper.

    Returns (tuned_rf_pipeline, calibrated_rf, best_params, best_cv_macro_f1).
    Keeping tuned_rf_pipeline separate allows exact TreeSHAP explanations in Step 4,
    while calibrated_rf provides well-calibrated probabilities for commanders.
    """
    pipe = Pipeline([
        ('pre', build_preprocessor(feature_set=feature_set, has_negatives=has_negatives)),
        ('clf', RandomForestClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
            n_jobs=1,  # Avoid nested thread contention during CV
        )),
    ])

    param_grid = {
        'clf__max_depth': [None, 6, 10],
        'clf__min_samples_leaf': [1, 3],
        'clf__class_weight': [None, 'balanced', 'balanced_subsample'],
    }

    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring='f1_macro',
        cv=StratifiedGroupKFold(n_splits=5),
        n_jobs=1,
        refit=True,
    )
    grid.fit(X_train, y_train, groups=groups_train)

    tuned_rf = grid.best_estimator_
    calibrated_rf = CalibratedClassifierCV(tuned_rf, method='sigmoid', cv=5)
    calibrated_rf.fit(X_train, y_train)

    return tuned_rf, calibrated_rf, grid.best_params_, float(grid.best_score_)


def run_model_study(csv_path: str | Path = 'battles.csv'):
    """Run tuning, calibration comparison, deferral analysis, and binary check."""
    t0 = time.time()
    print('Loading battles and splitting 75/25 stratified...', flush=True)
    _, X, y, war_groups, has_neg = load_battles(csv_path, feature_set='extended')
    X_train, X_test, y_train, y_test, g_train, _ = train_test_split(
        X, y, war_groups, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    print('Running war-grouped GridSearchCV (18 configs x 5 folds) + Sigmoid calibration...', flush=True)
    tuned_rf, cal_rf, best_params, best_cv_f1 = tune_and_calibrate(
        X_train, y_train, g_train, feature_set='extended', has_negatives=has_neg
    )
    print(f'Done in {time.time() - t0:.1f}s', flush=True)
    print(f'Best war-grouped CV Macro F1 : {best_cv_f1:.3f}')
    print(f'Best hyperparameters         : {best_params}')

    for name, est in [
        ('Tuned RF (Uncalibrated)', tuned_rf),
        ('Tuned RF + Sigmoid Calibration', cal_rf),
    ]:
        preds = est.predict(X_test)
        probs = est.predict_proba(X_test)
        print(f'\n=== {name} ===')
        print(
            f'Acc: {accuracy_score(y_test, preds):.3f} | '
            f'BalAcc: {balanced_accuracy_score(y_test, preds):.3f} | '
            f'MacroF1: {f1_score(y_test, preds, average="macro"): .3f} | '
            f'LogLoss: {log_loss(y_test, probs, labels=[-1, 0, 1]):.3f} | '
            f'Brier: {multiclass_brier_score(y_test, probs, est.classes_):.3f}'
        )
        print(classification_report(
            y_test,
            preds,
            labels=[-1, 0, 1],
            target_names=[LABEL_NAMES[c] for c in (-1, 0, 1)],
            zero_division=0,
        ))

    # Confidence-gated deferral analysis
    cal_probs = cal_rf.predict_proba(X_test)
    cal_preds = cal_rf.predict(X_test)
    max_p = cal_probs.max(axis=1)
    print('=== CONFIDENCE-GATED DEFERRAL ANALYSIS (Calibrated RF) ===')
    for tau in (0.55, 0.65, 0.75):
        hi = max_p >= tau
        acc_hi = accuracy_score(y_test[hi], cal_preds[hi]) if hi.any() else float('nan')
        acc_lo = accuracy_score(y_test[~hi], cal_preds[~hi]) if (~hi).any() else float('nan')
        print(
            f'Confidence >= {tau:.2f} | Auto-Decide: {hi.mean():5.1%} '
            f'({hi.sum():3d}/{len(y_test)}) Acc={acc_hi:.3f} | '
            f'Defer to Commander: {(~hi).sum():2d} Acc={acc_lo:.3f}'
        )

    # Binary sensitivity check: Attacker Win (1) vs. Non-Attacker Win (-1 or 0)
    y_bin_train = (y_train == 1).astype(int)
    y_bin_test = (y_test == 1).astype(int)
    bin_pipe = Pipeline([
        ('pre', build_preprocessor(feature_set='extended', has_negatives=has_neg)),
        ('clf', RandomForestClassifier(
            n_estimators=150,
            max_depth=best_params['clf__max_depth'],
            min_samples_leaf=best_params['clf__min_samples_leaf'],
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ])
    bin_cal = CalibratedClassifierCV(bin_pipe, method='sigmoid', cv=5)
    bin_cal.fit(X_train, y_bin_train)
    bin_preds = bin_cal.predict(X_test)
    bin_probs = bin_cal.predict_proba(X_test)[:, 1]
    print('\n=== BINARY SENSITIVITY CHECK (Attacker Win vs. Defender Win / Stalemate) ===')
    print(
        f'Acc: {accuracy_score(y_bin_test, bin_preds):.3f} | '
        f'BalAcc: {balanced_accuracy_score(y_bin_test, bin_preds):.3f} | '
        f'F1: {f1_score(y_bin_test, bin_preds):.3f} | '
        f'ROC-AUC: {roc_auc_score(y_bin_test, bin_probs):.3f}'
    )


if __name__ == '__main__':
    run_model_study('battles.csv')