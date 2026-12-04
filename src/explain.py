"""SHAP explanations, additivity verification, commander briefs, and report plots."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend so plotting never hangs on Linux
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

from src.data import FEATURE_NAMES, LABEL_NAMES

DEFAULT_DEFERRAL_THRESHOLD = 0.65


def _extract_shap_3d(explanation) -> tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP Explanation outputs to shapes (n, p, c) and (n, c)."""
    values = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values)
    if values.ndim != 3:
        raise ValueError(f'Expected 3D multiclass SHAP array, got shape {values.shape}')
    if base.ndim == 1:
        base = np.broadcast_to(base, (values.shape[0], base.shape[0]))
    return values, base


def compute_shap_values(rf_pipeline, X: pd.DataFrame):
    """Compute TreeSHAP values for the Random Forest inside a fitted Pipeline."""
    pre = rf_pipeline.named_steps['pre']
    clf = rf_pipeline.named_steps['clf']
    X_trans = pre.transform(X)
    feature_names = list(pre.get_feature_names_out())

    explainer = shap.TreeExplainer(clf)
    explanation = explainer(X_trans)
    shap_3d, base_2d = _extract_shap_3d(explanation)
    return shap_3d, base_2d, X_trans, feature_names


def verify_shap_additivity(
    rf_pipeline, X: pd.DataFrame, atol: float = 1e-4
) -> tuple[bool, float]:
    """Verify E[f_c(X)] + sum(SHAP_c) == P_RF(y=c|x) across all rows and classes."""
    shap_3d, base_2d, _, _ = compute_shap_values(rf_pipeline, X)
    rf_probs = rf_pipeline.predict_proba(X)
    reconstructed = base_2d + shap_3d.sum(axis=1)
    max_err = float(np.max(np.abs(reconstructed - rf_probs)))
    return bool(max_err <= atol), max_err


def format_feature_label(feat_code: str) -> str:
    return FEATURE_NAMES.get(feat_code, feat_code)


def print_commander_brief(
    title: str,
    battle_label: str,
    X_row: pd.DataFrame,
    rf_pipeline,
    calibrated_model,
    actual_label: int | None = None,
    deferral_threshold: float = DEFAULT_DEFERRAL_THRESHOLD,
    top_k: int = 6,
):
    """Print calibrated decision brief, deferral status, and TreeSHAP drivers."""
    cal_probs = calibrated_model.predict_proba(X_row)[0]
    classes = list(calibrated_model.classes_)
    pred_idx = int(np.argmax(cal_probs))
    pred_class = int(classes[pred_idx])
    confidence = float(cal_probs[pred_idx])

    status = (
        f'RECOMMEND ACTION (confidence >= {deferral_threshold:.0%})'
        if confidence >= deferral_threshold
        else f'LOW CONFIDENCE (< {deferral_threshold:.0%}) — DEFER TO HUMAN COMMANDER'
    )

    prob_str = ', '.join(f'{LABEL_NAMES[c]}: {p:.1%}' for c, p in zip(classes, cal_probs))
    actual_str = LABEL_NAMES[actual_label] if actual_label is not None else 'N/A (Hypothetical)'

    print(f'\n--- {title} ---')
    print(f'Battle     : {battle_label}')
    print(f'Predicted  : {LABEL_NAMES[pred_class]} | Actual: {actual_str}')
    print(f'Calibrated : {prob_str}')
    print(f'Policy     : {status}')

    shap_3d, base_2d, X_trans, feat_names = compute_shap_values(rf_pipeline, X_row)
    rf_class_idx = list(rf_pipeline.classes_).index(pred_class)
    contributions = shap_3d[0, :, rf_class_idx]
    base_val = float(base_2d[0, rf_class_idx])
    rf_prob = float(rf_pipeline.predict_proba(X_row)[0, rf_class_idx])

    ranking = sorted(
        zip(feat_names, X_trans[0], contributions),
        key=lambda item: abs(item[2]),
        reverse=True,
    )
    print(
        f'Top TreeSHAP drivers for {LABEL_NAMES[pred_class]} '
        f'(base={base_val:.3f} -> RF prob={rf_prob:.3f}):'
    )
    for feat, val, shap_val in ranking[:top_k]:
        direction = 'FOR' if shap_val >= 0 else 'AGAINST'
        label = format_feature_label(feat)
        print(f'  {label:28s} ({feat}={val:>4.1f})  {shap_val:+.4f} [{direction}]')


def save_global_shap_plot(
    rf_pipeline, X_eval: pd.DataFrame, output_path: str | Path = 'outputs/global_shap_importance.png'
):
    """Save stacked mean |SHAP| global feature importance across all 3 outcomes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    shap_3d, _, _, feat_names = compute_shap_values(rf_pipeline, X_eval)
    mean_abs = np.abs(shap_3d).mean(axis=0)  # (n_features, n_classes)
    totals = mean_abs.sum(axis=1)
    top_idx = np.argsort(totals)[-12:]  # Top 12 ascending for horizontal bar plot

    labels = [format_feature_label(feat_names[i]) for i in top_idx]
    classes = list(rf_pipeline.classes_)
    colors = {-1: '#d62728', 0: '#ff7f0e', 1: '#1f77b4'}

    fig, ax = plt.subplots(figsize=(8, 5.5))
    left = np.zeros(len(top_idx))
    for c_idx, cls in enumerate(classes):
        vals = mean_abs[top_idx, c_idx]
        ax.barh(labels, vals, left=left, label=LABEL_NAMES[cls], color=colors[cls])
        left += vals

    ax.set_xlabel('Mean |SHAP value| (Average Impact on Class Probability)')
    ax.set_title('Global Tactical Feature Importance (TreeSHAP — Test Set)')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(
    y_true, y_pred, output_path: str | Path = 'outputs/confusion_matrix.png'
):
    """Save test-set confusion matrix heatmap."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[-1, 0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[LABEL_NAMES[c] for c in (-1, 0, 1)],
    )
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title('Calibrated Tuned RF — Test Confusion Matrix')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def save_deferral_curve_plot(
    y_true,
    probs: np.ndarray,
    preds: np.ndarray,
    output_path: str | Path = 'outputs/confidence_deferral.png',
):
    """Save accuracy-vs-coverage trade-off curve for commander deferral thresholds."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    max_p = probs.max(axis=1)
    thresholds = np.linspace(0.40, 0.85, 19)
    accs, covs = [], []
    for tau in thresholds:
        mask = max_p >= tau
        covs.append(mask.mean() * 100.0)
        accs.append(accuracy_score(y_true[mask], preds[mask]) * 100.0 if mask.any() else np.nan)

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(thresholds, accs, marker='o', color='#1f77b4', label='Auto-Decided Accuracy (%)')
    ax1.set_xlabel('Confidence Threshold (Defer Below Threshold)')
    ax1.set_ylabel('Accuracy on Auto-Decided Battles (%)', color='#1f77b4')
    ax1.set_ylim(70, 100)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(thresholds, covs, marker='s', linestyle='--', color='#d62728', label='Coverage (%)')
    ax2.set_ylabel('Battles Auto-Decided (%)', color='#d62728')
    ax2.set_ylim(0, 105)

    ax1.axvline(DEFAULT_DEFERRAL_THRESHOLD, color='gray', linestyle=':', linewidth=1.5)
    ax1.text(0.655, 72, 'Recommended\nDeferral Cutoff\n(0.65)', fontsize=8, color='dimgray')
    ax1.set_title('Commander Deferral Trade-off: Accuracy vs. Coverage')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)