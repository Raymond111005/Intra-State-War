"""Data loading, leakage guards, and preprocessing for CDB90 battles."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

LABEL_NAMES = {-1: 'Defender Win', 0: 'Stalemate', 1: 'Attacker Win'}

# Original 8 tactical factors from the checkpoint
BASE_FEATURES = [
    'aeroa', 'surpa', 'leada', 'trnga', 'morala', 'logsa', 'intela', 'techa',
]

# Additional pre-battle environment, fortification, and force-posture features
EXTENDED_NUMERIC = BASE_FEATURES + [
    'wxa', 'terra', 'fortsa', 'deepa', 'quala', 'mobila', 'resa',
]
EXTENDED_CATEGORICAL = ['post1']

# Explicitly excluded: measured during or after battle (outcome leakage)
LEAKAGE_COLUMNS = {'wina', 'kmda', 'crit', 'cea', 'momnta', 'inita'}

FEATURE_NAMES = {
    'aeroa': 'Air Superiority', 'surpa': 'Surprise', 'leada': 'Leadership',
    'trnga': 'Training', 'morala': 'Morale', 'logsa': 'Logistics',
    'intela': 'Intelligence', 'techa': 'Technology', 'wxa': 'Weather',
    'terra': 'Terrain', 'fortsa': 'Fortifications', 'deepa': 'Defensive Depth',
    'quala': 'Force Quality', 'mobila': 'Mobility', 'resa': 'Reserves',
    'post1_DL': 'Posture: Delay', 'post1_FD': 'Posture: Fortified Defense',
    'post1_HD': 'Posture: Hasty Defense', 'post1_PD': 'Posture: Prepared Defense',
    'post1_WD': 'Posture: Withdrawal',
}


def load_battles(
    csv_path: str | Path = 'battles.csv',
    feature_set: str = 'extended',
    hero_only: bool = True,
):
    """Load battles.csv and return (df, X, y, war_groups, has_negatives)."""
    df = pd.read_csv(csv_path)
    if hero_only:
        df = df[df['is_hero'] == 1].copy()

    # Check whether negative values survived in this CSV export
    has_negatives = bool((df['wina'] < 0).any())
    if has_negatives:
        df = df.dropna(subset=['wina']).copy()
        y = df['wina'].astype(int)
    else:
        # Kaggle CDB90 export artifact: negative values (Defender Wins) were saved as NaN
        y = df['wina'].fillna(-1).astype(int)

    if feature_set == 'base':
        num_cols, cat_cols = BASE_FEATURES, []
    elif feature_set == 'extended':
        num_cols, cat_cols = EXTENDED_NUMERIC, EXTENDED_CATEGORICAL
    else:
        raise ValueError(f"Unknown feature_set: {feature_set!r}")

    assert not (LEAKAGE_COLUMNS & set(num_cols + cat_cols)), "Leakage column detected!"

    X = df[num_cols + cat_cols].copy()
    for col in num_cols:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    # Group identifier for war-level cross-validation (prevents same-war leakage)
    war_groups = df['war4'].fillna(df['war']).fillna('UNKNOWN')

    return df, X, y, war_groups, has_negatives


def build_preprocessor(
    feature_set: str = 'extended',
    has_negatives: bool = False,
) -> ColumnTransformer:
    """Build a scikit-learn preprocessor safe to place inside a Pipeline."""
    num_cols = BASE_FEATURES if feature_set == 'base' else EXTENDED_NUMERIC
    cat_cols = [] if feature_set == 'base' else EXTENDED_CATEGORICAL

    if has_negatives:
        # Clean CDB90: -1 is a real value, so impute true NaNs with 0 and flag missingness
        num_imputer = SimpleImputer(strategy='constant', fill_value=0.0, add_indicator=True)
    else:
        # Kaggle export: NaNs encode negative Defender advantage; avoid duplicate indicator columns
        num_imputer = SimpleImputer(strategy='constant', fill_value=-1.0)

    transformers = [('num', num_imputer, num_cols)]
    if cat_cols:
        transformers.append(
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        )

    return ColumnTransformer(transformers=transformers, verbose_feature_names_out=False)


if __name__ == '__main__':
    df_clean, X, y, groups, has_neg = load_battles('battles.csv', feature_set='extended')
    pre = build_preprocessor(feature_set='extended', has_negatives=has_neg)
    X_out = pre.fit_transform(X)
    print(f'Battles loaded     : {len(df_clean)} (negatives intact: {has_neg})')
    print(f'Unique war groups  : {groups.nunique()}')
    print(f'Class distribution : {y.value_counts().sort_index().to_dict()}')
    print(f'Feature matrix     : {X.shape} -> {X_out.shape} ({len(pre.get_feature_names_out())} features)')