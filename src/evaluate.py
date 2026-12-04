"""Cross-validation benchmark comparing baselines, RF variants, and feature sets."""
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from src.data import build_preprocessor, load_battles

RANDOM_STATE = 471
SCORING = {
    'acc': 'accuracy',
    'bal_acc': 'balanced_accuracy',
    'f1_macro': 'f1_macro',
    'neg_log_loss': 'neg_log_loss',
}


def build_candidate_models(feature_set: str, has_negatives: bool) -> dict[str, Pipeline]:
    """Build baseline and candidate pipelines with fold-safe preprocessing."""
    def make_pre():
        return build_preprocessor(feature_set=feature_set, has_negatives=has_negatives)

    return {
        'Majority Dummy': Pipeline([
            ('pre', make_pre()),
            ('clf', DummyClassifier(strategy='most_frequent')),
        ]),
        'Stratified Dummy': Pipeline([
            ('pre', make_pre()),
            ('clf', DummyClassifier(strategy='stratified', random_state=RANDOM_STATE)),
        ]),
        'LogReg (default)': Pipeline([
            ('pre', make_pre()),
            ('scale', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        'LogReg (balanced)': Pipeline([
            ('pre', make_pre()),
            ('scale', StandardScaler()),
            ('clf', LogisticRegression(
                class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE
            )),
        ]),
        'RF (checkpoint cw)': Pipeline([
            ('pre', make_pre()),
            ('clf', RandomForestClassifier(
                n_estimators=150,
                min_samples_leaf=3,
                class_weight={-1: 1.0, 0: 4.0, 1: 1.0},
                random_state=RANDOM_STATE,
            )),
        ]),
        'RF (balanced)': Pipeline([
            ('pre', make_pre()),
            ('clf', RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=3,
                class_weight='balanced',
                random_state=RANDOM_STATE,
            )),
        ]),
        'HistGB (balanced)': Pipeline([
            ('pre', make_pre()),
            ('clf', HistGradientBoostingClassifier(
                max_depth=4,
                class_weight='balanced',
                random_state=RANDOM_STATE,
            )),
        ]),
        
        'RF (tuned + calibrated)': CalibratedClassifierCV(
            Pipeline([
                ('pre', make_pre()),
                ('clf', RandomForestClassifier(
                    n_estimators=150,
                    max_depth=6,
                    min_samples_leaf=3,
                    class_weight='balanced',
                    random_state=RANDOM_STATE,
                )),
            ]),
            method='sigmoid',
            cv=5,
        ),
    }


def evaluate_models(
    csv_path: str | Path = 'battles.csv',
    feature_set: str = 'extended',
    n_splits: int = 5,
) -> pd.DataFrame:
    """Run Stratified K-Fold and War-Grouped K-Fold CV across all models."""
    _, X, y, war_groups, has_neg = load_battles(csv_path, feature_set=feature_set)
    models = build_candidate_models(feature_set=feature_set, has_negatives=has_neg)

    cv_protocols = {
        'Stratified 5-Fold': (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
            None,
        ),
        'War-Grouped 5-Fold': (
            StratifiedGroupKFold(n_splits=n_splits),
            war_groups,
        ),
    }

    rows = []
    for protocol_name, (cv, groups) in cv_protocols.items():
        for model_name, pipe in models.items():
            scores = cross_validate(pipe, X, y, groups=groups, cv=cv, scoring=SCORING)
            rows.append({
                'Feature Set': feature_set,
                'CV Protocol': protocol_name,
                'Model': model_name,
                'Acc': f"{scores['test_acc'].mean():.3f} +/- {scores['test_acc'].std():.3f}",
                'BalAcc': f"{scores['test_bal_acc'].mean():.3f} +/- {scores['test_bal_acc'].std():.3f}",
                'MacroF1': f"{scores['test_f1_macro'].mean():.3f} +/- {scores['test_f1_macro'].std():.3f}",
                'LogLoss': f"{-scores['test_neg_log_loss'].mean():.3f}",
            })
    return pd.DataFrame(rows)


def run_benchmark(csv_path: str | Path = 'battles.csv', output_csv: str | Path | None = None):
    """Run both base (8-feature) and extended (20-feature) ablations."""
    base_df = evaluate_models(csv_path, feature_set='base')
    ext_df = evaluate_models(csv_path, feature_set='extended')
    results = pd.concat([base_df, ext_df], ignore_index=True)

    for (feat_set, protocol), grp in results.groupby(['Feature Set', 'CV Protocol'], sort=False):
        print(f"\n=== {feat_set.upper()} FEATURES | {protocol} ===")
        print(grp[['Model', 'Acc', 'BalAcc', 'MacroF1', 'LogLoss']].to_string(index=False))

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(out_path, index=False)
        print(f"\nSaved benchmark table to {out_path}")

    return results


if __name__ == '__main__':
    run_benchmark('battles.csv', output_csv='outputs/cv_benchmark.csv')