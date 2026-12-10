# src/evaluate_classifier.py
#
# Evaluates the trained classifier on the validation set.
# Reports both segment-level and patient-level (mean-pooled) metrics,
# plus ROC curve, threshold calibration, and classification report —
# same presentation format as evaluate.py, for direct comparison.
#
# Usage:
#   python src/evaluate_classifier.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report
)
from pathlib import Path
from torch.utils.data import DataLoader
import json

from Dataset import build_dataset, split_dataset, PCGDataset
from model import CardiacSpectrogramClassifier

RESULTS_DIR = Path('data/results')
MODEL_PATH  = Path('data/models/classifier_best.pt')
BATCH_SIZE  = 64

DEVICE = (
    'cuda' if torch.cuda.is_available() else
    'mps'  if torch.backends.mps.is_available() else
    'cpu'
)


def compute_probs(model, loader, device):
    """Run all validation segments through model, collect predicted probabilities and labels."""
    all_probs  = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for batch, labels in loader:
            batch = batch.to(device)
            probs = model.predict_proba(batch)
            all_probs.extend(probs.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    return np.array(all_probs), np.array(all_labels)


def aggregate_by_group(probs, labels, groups):
    """Aggregate segment-level probabilities to one score per patient (mean pooling)."""
    unique_groups = np.unique(groups)
    agg_probs  = np.zeros(len(unique_groups))
    agg_labels = np.zeros(len(unique_groups), dtype=int)

    for i, g in enumerate(unique_groups):
        mask = (groups == g)
        agg_probs[i]  = probs[mask].mean()
        agg_labels[i] = labels[mask].max()

    return agg_probs, agg_labels


def plot_roc_curve(scores, labels, save_path, title_suffix=''):
    fpr, tpr, roc_thresh = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)

    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = average_precision_score(labels, scores)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(fpr, tpr, linewidth=2.5, color='#9C27B0', label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    ax.fill_between(fpr, tpr, alpha=0.1, color='#9C27B0')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve {title_suffix}', fontsize=13, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(recall, precision, linewidth=2.5, color='#4CAF50', label=f'AP = {ap:.3f}')
    ax.axhline(labels.mean(), color='k', linestyle='--', alpha=0.5, label=f'Baseline ({labels.mean():.2f})')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title(f'Precision-Recall Curve {title_suffix}', fontsize=13, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'ROC curve saved: {save_path}')

    return fpr, tpr, roc_thresh, auc


def calibrate_threshold(fpr, tpr, thresholds):
    print('\n' + '=' * 65)
    print(f'{"Threshold Calibration Table":^65}')
    print('=' * 65)
    print(f'{"Sensitivity":>12} | {"Specificity":>12} | {"Threshold":>12} | Note')
    print('-' * 65)

    targets = [0.95, 0.90, 0.85, 0.80]
    chosen_threshold = None

    for target_sens in targets:
        idx = np.where(tpr >= target_sens)[0]
        if len(idx) == 0:
            continue
        i    = idx[0]
        spec = 1 - fpr[i]
        thr  = thresholds[i]

        note = ''
        if abs(target_sens - 0.90) < 0.01:
            note = '← recommended'
            chosen_threshold = float(thr)

        print(f'{target_sens:>12.0%} | {spec:>12.3f} | {thr:>12.6f} | {note}')

    print('=' * 65)

    j_scores   = tpr - fpr
    best_idx   = np.argmax(j_scores)
    youden_thr = thresholds[best_idx]
    print(f"\nYouden's J optimal threshold: {youden_thr:.6f}")
    print(f'  Sensitivity: {tpr[best_idx]:.3f}')
    print(f'  Specificity: {1 - fpr[best_idx]:.3f}')

    return chosen_threshold if chosen_threshold is not None else float(youden_thr)


def print_classification_report(scores, labels, threshold, title=''):
    preds = (scores > threshold).astype(int)

    print('\n' + '=' * 45)
    print(f'{title:^45}')
    print(f'{"(threshold = " + str(round(threshold, 6)) + ")":^45}')
    print('=' * 45)
    print(classification_report(labels, preds, target_names=['Normal', 'Abnormal']))

    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    print('Confusion Matrix:')
    print(f'  True Negatives  (Normal correctly identified):   {tn}')
    print(f'  False Positives (Normal flagged as abnormal):    {fp}')
    print(f'  False Negatives (Anomaly missed):                {fn}')
    print(f'  True Positives  (Anomaly correctly detected):    {tp}')
    print(f'\n  Sensitivity (recall): {tp / (tp + fn):.3f}')
    print(f'  Specificity:          {tn / (tn + fp):.3f}')


def evaluate():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('Loading model...')
    model = CardiacSpectrogramClassifier.load(MODEL_PATH, device=DEVICE)
    model = model.to(DEVICE)

    print('Loading dataset...')
    X, y, groups = build_dataset()
    _, _, _, X_val, y_val, groups_val = split_dataset(X, y, groups)

    val_ds     = PCGDataset(X_val, y_val)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print('Computing predicted probabilities...')
    probs, labels = compute_probs(model, val_loader, DEVICE)

    # ── Segment-level metrics ─────────────────────────────────────────────────
    print('\n' + '#' * 65)
    print('# SEGMENT-LEVEL METRICS')
    print('#' * 65)
    fpr, tpr, roc_thresh, auc = plot_roc_curve(
        probs, labels, RESULTS_DIR / 'classifier_roc_segment.png', title_suffix='(segment-level)'
    )
    print(f'\nSegment-level AUC: {auc:.4f}')
    threshold_seg = calibrate_threshold(fpr, tpr, roc_thresh)
    print_classification_report(probs, labels, threshold_seg, title='Segment-Level Classification Report')

    # ── Patient-level metrics (mean-pooled) ───────────────────────────────────
    probs_agg, labels_agg = aggregate_by_group(probs, labels, groups_val)

    print('\n' + '#' * 65)
    print('# PATIENT-LEVEL METRICS (mean-pooled probability)')
    print('#' * 65)
    print(f'Patients in val set: {len(probs_agg)} '
          f'(Normal: {(labels_agg==0).sum()} | Abnormal: {(labels_agg==1).sum()})')

    fpr_p, tpr_p, roc_thresh_p, auc_p = plot_roc_curve(
        probs_agg, labels_agg, RESULTS_DIR / 'classifier_roc_patient.png', title_suffix='(patient-level)'
    )
    print(f'\nPatient-level AUC: {auc_p:.4f}')
    threshold_pat = calibrate_threshold(fpr_p, tpr_p, roc_thresh_p)
    print_classification_report(probs_agg, labels_agg, threshold_pat, title='Patient-Level Classification Report')

    # Save results
    results = {
        'segment_auc': float(auc),
        'segment_threshold': float(threshold_seg),
        'patient_auc': float(auc_p),
        'patient_threshold': float(threshold_pat),
    }
    with open(RESULTS_DIR / 'classifier_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f'\nAll results saved to {RESULTS_DIR}/')
    print(f'Segment AUC: {auc:.4f} | Patient AUC: {auc_p:.4f}')


if __name__ == '__main__':
    evaluate()
