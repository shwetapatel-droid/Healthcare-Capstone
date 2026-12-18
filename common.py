"""Helpers shared by part2.py and part4.py.  Importing this file runs nothing."""
import csv
import os

import numpy as np


def load_data(path=os.path.join("data", "records.csv")):
    """Return (X_all with X1..X7, y_all = no_show as int, value)."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        data = np.array([[float(v) for v in r[1:]] for r in reader])
    return data[:, 0:7], data[:, 7].astype(int), data[:, 8]


def split_and_standardise(X_all, y_all):
    """Task 2.1: stratified 70/30 split in file order; standardise with training mean and sample SD."""
    train_idx, test_idx = [], []
    for cls in (0, 1):
        rows_cls = [i for i in range(len(y_all)) if y_all[i] == cls]
        cut = 7 * len(rows_cls) // 10
        train_idx += rows_cls[:cut]
        test_idx += rows_cls[cut:]
    train_idx, test_idx = np.array(sorted(train_idx)), np.array(sorted(test_idx))
    X_tr_raw, y_tr = X_all[train_idx], y_all[train_idx]
    X_te_raw, y_te = X_all[test_idx], y_all[test_idx]
    n_tr = len(y_tr)
    mu = X_tr_raw.sum(axis=0) / n_tr
    sd = np.sqrt(((X_tr_raw - mu) ** 2).sum(axis=0) / (n_tr - 1))
    return {"X_tr_raw": X_tr_raw, "X_te_raw": X_te_raw, "y_tr": y_tr, "y_te": y_te,
            "X_tr": (X_tr_raw - mu) / sd, "X_te": (X_te_raw - mu) / sd}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def bce(X, y, w, b):
    p = sigmoid(X @ w + b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_logistic(X, y, eta, updates, record=()):
    """Task 2.2: batch gradient descent from zero; returns weights, bias, recorded losses."""
    w, b = np.zeros(X.shape[1]), 0.0
    losses = {0: bce(X, y, w, b)}
    n = len(y)
    for step in range(1, updates + 1):
        p = sigmoid(X @ w + b)
        grad_w = (X.T @ (p - y)) / n
        grad_b = np.sum(p - y) / n
        w, b = w - eta * grad_w, b - eta * grad_b
        if step in record:
            losses[step] = bce(X, y, w, b)
    return w, b, losses


def confusion(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return tp, fp, tn, fn


def ratio(a, b):
    return a / b if b != 0 else 0.0


def metrics(tp, fp, tn, fn):
    """accuracy, precision, recall, f1, specificity (0 when a denominator is 0)."""
    acc = ratio(tp + tn, tp + fp + tn + fn)
    prec = ratio(tp, tp + fp)
    rec = ratio(tp, tp + fn)
    spec = ratio(tn, tn + fp)
    f1 = ratio(2 * prec * rec, prec + rec)
    return acc, prec, rec, f1, spec


def knn_positive_share(X_ref, y_ref, X_query, K):
    """Share of positive labels among the K nearest reference rows (ties keep file order)."""
    shares = np.empty(len(X_query))
    for i, q in enumerate(X_query):
        dist = np.sqrt(np.sum((X_ref - q) ** 2, axis=1))
        nearest = np.argsort(dist, kind="stable")[:K]
        shares[i] = np.sum(y_ref[nearest]) / K
    return shares


def knn_predict(X_ref, y_ref, X_query, K):
    """Positive when at least (K + 1) / 2 of the K neighbours are positive."""
    preds = np.empty(len(X_query), dtype=int)
    need = (K + 1) // 2
    for i, q in enumerate(X_query):
        dist = np.sqrt(np.sum((X_ref - q) ** 2, axis=1))
        nearest = np.argsort(dist, kind="stable")[:K]
        preds[i] = 1 if np.sum(y_ref[nearest]) >= need else 0
    return preds


def knn_cross_validate(X_tr, y_tr):
    """Task 2.7: 5-fold CV (fold = position mod 5) over odd K = 1..21; returns [(K, mean F1)]."""
    folds = np.arange(len(y_tr)) % 5
    rows = []
    for K in range(1, 22, 2):
        f1s = []
        for fold in range(5):
            hold, ref = folds == fold, folds != fold
            pred = knn_predict(X_tr[ref], y_tr[ref], X_tr[hold], K)
            f1s.append(metrics(*confusion(y_tr[hold], pred))[3])
        rows.append((K, sum(f1s) / 5))
    return rows


def best_k(cv_rows):
    best_k_, best_f1 = cv_rows[0]
    for K, f1 in cv_rows:
        if f1 > best_f1:                     # strict: ties keep the smaller K
            best_k_, best_f1 = K, f1
    return best_k_


def fmt(v):
    """Results-file formatting: ints as ints, yes/no, text as is, floats to 4 decimals."""
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.4f}"
