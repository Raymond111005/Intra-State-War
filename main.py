"""CS471 Final Project: Explainable Tactical Battle Outcome Decision Support.

Usage:
    python3 main.py                                    # Fast run + 3 case studies + plots
    python3 main.py --battle "DEFENSE OF MOSCOW"       # Brief a specific historical battle
    python3 main.py --what-if aeroa=1 leada=2 wxa=-1 fortsa=-1 post1=FD
    python3 main.py --benchmark                        # Full 5-fold Stratified + War-Grouped CV
    python3 main.py --tune                             # Re-run full war-grouped GridSearchCV
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import LABEL_NAMES, build_preprocessor, load_battles
from src.evaluate import run_benchmark
from src.explain import (
    DEFAULT_DEFERRAL_THRESHOLD,
    print_commander_brief,
    save_confusion_matrix_plot,
    save_deferral_curve_plot,
    save_global_shap_plot,
    verify_shap_additivity,
)
from src.models import multiclass_brier_score, tune_and_calibrate

DATA_PATH = Path(__file__).with_name('battles.csv')
RANDOM_STATE = 471

# Validated optimal hyperparameters from war-grouped GridSearchCV (src/models.py)
VALIDATED_RF_PARAMS = {
    'n_estimators': 150,
    'max_depth': 6,
    'min_samples_leaf': 3,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
}


def fit_default_models(X_train, y_train, has_negatives: bool):
    """Fit the validated tuned RF pipeline and its sigmoid-calibrated wrapper."""
    rf_pipe = Pipeline([
        ('pre', build_preprocessor(feature_set='extended', has_negatives=has_negatives)),
        ('clf', RandomForestClassifier(**VALIDATED_RF_PARAMS)),
    ])
    rf_pipe.fit(X_train, y_train)

    cal_rf = CalibratedClassifierCV(rf_pipe, method='sigmoid', cv=5)
    cal_rf.fit(X_train, y_train)
    return rf_pipe, cal_rf


def parse_what_if(pairs: list[str], columns: list[str]) -> pd.DataFrame:
    """Parse CLI key=value pairs into a single-row tactical scenario DataFrame."""
    row: dict[str, object] = {col: 0.0 for col in columns}
    if 'post1' in row:
        row['post1'] = 'PD'  # Prepared Defense default posture
    for item in pairs:
        if '=' not in item:
            raise ValueError(f'Expected key=value format, got {item!r}')
        key, raw_val = item.split('=', 1)
        if key not in row:
            raise ValueError(f'Unknown feature {key!r}. Valid: {list(row.keys())}')
        row[key] = raw_val.upper() if key == 'post1' else float(raw_val)
    return pd.DataFrame([row])


def main():
    parser = argparse.ArgumentParser(description='Explainable Tactical Battle Decision Support')
    parser.add_argument('--data', default=str(DATA_PATH), help='Path to battles.csv')
    parser.add_argument('--threshold', type=float, default=DEFAULT_DEFERRAL_THRESHOLD,
                        help='Confidence cutoff below which AI defers to commander (default: 0.65)')
    parser.add_argument('--tune', action='store_true',
                        help='Re-run full war-grouped GridSearchCV instead of validated params')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run full 5-fold Stratified + War-Grouped CV benchmark')
    parser.add_argument('--battle', type=str, default=None,
                        help='Explain a specific historical battle by name (substring match)')
    parser.add_argument('--what-if', nargs='+', default=None,
                        help='Explain a custom scenario, e.g. aeroa=1 leada=2 wxa=-1 post1=FD')
    parser.add_argument('--no-plots', action='store_true', help='Skip saving PNG charts')
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark(args.data, output_csv='outputs/cv_benchmark.csv')
        return

    df, X, y, war_groups, has_neg = load_battles(args.data, feature_set='extended')
    X_train, X_test, y_train, y_test, g_train, _ = train_test_split(
        X, y, war_groups, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    if args.tune:
        print('Running war-grouped GridSearchCV + Sigmoid calibration...', flush=True)
        rf_pipe, cal_rf, best_params, best_cv_f1 = tune_and_calibrate(
            X_train, y_train, g_train, feature_set='extended', has_negatives=has_neg
        )
        print(f'Best war-grouped CV Macro F1: {best_cv_f1:.3f} | Params: {best_params}')
    else:
        rf_pipe, cal_rf = fit_default_models(X_train, y_train, has_negatives=has_neg)

    # Custom battle lookup mode
    if args.battle:
        matches = df[df['name'].str.contains(args.battle, case=False, na=False)]
        if matches.empty:
            print(f'No battle matched {args.battle!r}.')
            return
        for idx in matches.index[:3]:
            split_tag = 'TEST SET' if idx in X_test.index else 'TRAIN SET'
            label = f'{df.loc[idx, "name"]} ({df.loc[idx, "war"]}) [{split_tag}]'
            print_commander_brief(
                title='BATTLE QUERY',
                battle_label=label,
                X_row=X.loc[[idx]],
                rf_pipeline=rf_pipe,
                calibrated_model=cal_rf,
                actual_label=int(y.loc[idx]),
                deferral_threshold=args.threshold,
            )
        return

    # Hypothetical what-if mode
    if args.what_if:
        scenario = parse_what_if(args.what_if, list(X.columns))
        print_commander_brief(
            title='WHAT-IF TACTICAL SCENARIO',
            battle_label=' '.join(args.what_if),
            X_row=scenario,
            rf_pipeline=rf_pipe,
            calibrated_model=cal_rf,
            actual_label=None,
            deferral_threshold=args.threshold,
        )
        return

    # Standard evaluation & case-study briefing
    preds = cal_rf.predict(X_test)
    probs = cal_rf.predict_proba(X_test)
    baseline = np.full(len(y_test), y_train.mode().iloc[0])

    print(f'Battles with known outcome : {len(df)} (CSV negatives intact: {has_neg})')
    print(f'Test accuracy              : {accuracy_score(y_test, preds):.3f}')
    print(f'Test balanced accuracy     : {balanced_accuracy_score(y_test, preds):.3f}')
    print(f'Test macro F1              : {f1_score(y_test, preds, average="macro"): .3f}')
    print(f'Test log loss              : {log_loss(y_test, probs, labels=[-1, 0, 1]):.3f}')
    print(f'Test multiclass Brier      : {multiclass_brier_score(y_test, probs, cal_rf.classes_):.3f}')
    print(f'Majority baseline accuracy : {accuracy_score(y_test, baseline):.3f}')

    hi_conf = probs.max(axis=1) >= args.threshold
    print(
        f'Deferral policy (>={args.threshold:.0%})   : Auto-decide {hi_conf.mean():.1%} '
        f'({hi_conf.sum()}/{len(y_test)}) at {accuracy_score(y_test[hi_conf], preds[hi_conf]):.3f} acc | '
        f'Defer {(~hi_conf).sum()} battles'
    )
    print('\nConfusion matrix (rows=actual, cols=predicted; order -1, 0, 1):')
    print(confusion_matrix(y_test, preds, labels=[-1, 0, 1]))

    add_ok, max_err = verify_shap_additivity(rf_pipe, X_test)
    print(f'\nTreeSHAP additivity check  : {"PASS" if add_ok else "FAIL"} (max error={max_err:.2e})')

    max_probs = probs.max(axis=1)
    correct_idx = np.where(preds == y_test.to_numpy())[0]
    wrong_idx = np.where(preds != y_test.to_numpy())[0]

    cases = [
        ('CASE 1: CONFIDENT CORRECT', correct_idx[int(np.argmax(max_probs[correct_idx]))]),
        ('CASE 2: LOW-CONFIDENCE MISS (DEFERRAL)', wrong_idx[int(np.argmin(max_probs[wrong_idx]))]),
        ('CASE 3: HIGH-CONFIDENCE MISS (CRITICAL FAILURE)', wrong_idx[int(np.argmax(max_probs[wrong_idx]))]),
    ]
    for title, pos in cases:
        idx = X_test.index[pos]
        label = f'{df.loc[idx, "name"]} ({df.loc[idx, "war"]})'
        print_commander_brief(
            title=title,
            battle_label=label,
            X_row=X_test.iloc[[pos]],
            rf_pipeline=rf_pipe,
            calibrated_model=cal_rf,
            actual_label=int(y_test.iloc[pos]),
            deferral_threshold=args.threshold,
        )

    if not args.no_plots:
        save_global_shap_plot(rf_pipe, X_test)
        save_confusion_matrix_plot(y_test, preds)
        save_deferral_curve_plot(y_test, probs, preds)
        print('\nSaved report figures to outputs/:')
        print('  - outputs/global_shap_importance.png')
        print('  - outputs/confusion_matrix.png')
        print('  - outputs/confidence_deferral.png')

    print('\nNOTE: This models historical CDB90 coded outcomes, not future combat performance.')


if __name__ == '__main__':
    main()