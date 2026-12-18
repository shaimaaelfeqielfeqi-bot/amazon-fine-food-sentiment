# Locked. Import it, do not edit it.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

SEED = 42
N_BOOT = 1000
VIEWS = ('five', 'binary', 'three')


def mcnemar(correct_a, correct_b):
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError('correct_a and correct_b must have the same length')
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        return {'test': 'none', 'statistic': 0.0, 'p_value': 1.0, 'n01': n01, 'n10': n10}
    if n < 25:
        p = binomtest(min(n01, n10), n, 0.5).pvalue
        return {'test': 'exact_binomial', 'statistic': float(min(n01, n10)), 'p_value': float(p), 'n01': n01, 'n10': n10}
    stat = (abs(n01 - n10) - 1) ** 2 / n
    return {'test': 'chi2', 'statistic': float(stat), 'p_value': float(chi2.sf(stat, 1)), 'n01': n01, 'n10': n10}


def _predict(proba, label_5, label_3, label_binary, view):
    if view == 'five':
        return label_5, np.argmax(proba, axis=1) + 1, np.array([1, 2, 3, 4, 5])
    if view == 'binary':
        keep = label_5 != 3
        p = np.stack([proba[:, 0] + proba[:, 1], proba[:, 3] + proba[:, 4]], axis=1)
        return label_binary[keep], np.argmax(p[keep], axis=1), np.array([0, 1])
    if view == 'three':
        p = np.stack([proba[:, 0] + proba[:, 1], proba[:, 2], proba[:, 3] + proba[:, 4]], axis=1)
        return label_3, np.argmax(p, axis=1), np.array([0, 1, 2])
    raise ValueError(f'unknown view: {view}')


def _bootstrap_ci(y_true, y_pred, classes):
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    scores = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        scores[i] = f1_score(y_true[idx], y_pred[idx], labels=classes, average='macro', zero_division=0)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate(preds_path, model_name, config=None):
    preds_path = Path(preds_path)
    data = np.load(preds_path)
    proba = data['proba']
    if proba.ndim != 2 or proba.shape[1] != 5:
        raise ValueError(f'proba must have shape (n, 5), got {proba.shape}')

    row_id = data['row_id']
    label_5 = data['label_5']
    label_3 = data['label_3']
    label_binary = data['label_binary']

    split = pd.read_csv(preds_path.parent / 'split.csv')
    test_ids = split.loc[split['split'] == 'test', 'row_id']
    position = pd.Series(np.arange(len(row_id)), index=row_id)
    joined = pd.DataFrame({'row_id': test_ids}).join(position.rename('pos'), on='row_id', how='inner')
    if len(joined) < len(test_ids):
        print(f'warning: {len(test_ids) - len(joined)} test rows are not in {preds_path.name}')
    order = joined.sort_values('row_id')['pos'].to_numpy()

    proba = proba[order]
    label_5 = label_5[order]
    label_3 = label_3[order]
    label_binary = label_binary[order]

    results = {'model': model_name}
    for view in VIEWS:
        y_true, y_pred, classes = _predict(proba, label_5, label_3, label_binary, view)
        f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        results[view] = {
            'model': model_name,
            'view': view,
            'macro_f1': round(float(f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)), 4),
            'macro_f1_ci': _bootstrap_ci(y_true, y_pred, classes),
            'per_class_f1': {str(c): round(float(v), 4) for c, v in zip(classes, f1)},
            'support': {str(c): int(v) for c, v in zip(classes, cm.sum(axis=1))},
            'confusion_matrix': cm.tolist(),
            'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
            'n_test': int(len(y_true)),
            'mcnemar_vs': None,
            'config': config,
        }
    return results
