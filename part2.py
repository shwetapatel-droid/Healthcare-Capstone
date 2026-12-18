"""Part 2 - Classification and evaluation.
Writes outputs/part2_results.txt, outputs/part2_thresholds.csv, outputs/part2_knn_cv.csv.
Run from the repository root:  python part2.py"""
import math
import os

import numpy as np

from common import (best_k, bce, confusion, fmt, knn_cross_validate, knn_predict, load_data,
                    metrics, ratio, sigmoid, split_and_standardise, train_logistic)

X_all, y_all, _ = load_data()
results = []


def put(key, value):
    results.append((key, value))


# ---------- 2.1 stratified 70/30 split (file order kept) and standardisation ----------
s = split_and_standardise(X_all, y_all)
X_tr, X_te, y_tr, y_te = s["X_tr"], s["X_te"], s["y_tr"], s["y_te"]
n_tr = len(y_tr)

put("train_rows", n_tr)
put("train_positives", int(y_tr.sum()))
put("test_rows", len(y_te))
put("test_positives", int(y_te.sum()))


# ---------- 2.2 logistic regression from scratch ----------
w, b, losses = train_logistic(X_tr, y_tr, 0.1, 1000, record={1, 10, 100, 1000})
for step in (0, 1, 10, 100, 1000):
    put(f"loss_epoch_{step}", losses[step])
for j in range(7):
    put(f"weight_X{j + 1}", w[j])
put("bias", b)
put("test_bce", bce(X_te, y_te, w, b))

# ---------- 2.3 learning-rate effect ----------
for eta in (0.01, 0.1, 1.0):
    _, _, l_eta = train_logistic(X_tr, y_tr, eta, 200, record={200})
    put(f"loss_epoch_200_eta_{eta}", l_eta[200])

# ---------- 2.4 odds ratios (per one training SD) ----------
for j in range(7):
    put(f"odds_ratio_X{j + 1}", math.exp(w[j]))


p_te = sigmoid(X_te @ w + b)
p_tr = sigmoid(X_tr @ w + b)

for tau in (0.5, 0.3):
    tp, fp, tn, fn = confusion(y_te, (p_te >= tau).astype(int))
    acc, prec, rec, f1, spec = metrics(tp, fp, tn, fn)
    for name, val in (("tp", tp), ("fp", fp), ("tn", tn), ("fn", fn), ("accuracy", acc),
                      ("precision", prec), ("recall", rec), ("f1", f1), ("specificity", spec)):
        put(f"tau_{tau}_{name}", val)

tp, fp, tn, fn = confusion(y_te, np.zeros(len(y_te), dtype=int))
put("blind_accuracy", metrics(tp, fp, tn, fn)[0])

# ---------- 2.6 threshold sweep (ROC points) ----------
sweep_rows = []
for k in range(1, 10):
    tau = k / 10
    tp, fp, tn, fn = confusion(y_te, (p_te >= tau).astype(int))
    sweep_rows.append((tau, tp, fp, tn, fn, ratio(tp, tp + fn), ratio(fp, fp + tn)))


# ---------- 2.7 K-nearest neighbours with 5-fold CV ----------
cv_rows = knn_cross_validate(X_tr, y_tr)
chosen_k = best_k(cv_rows)
put("knn_best_k", chosen_k)

pred = knn_predict(X_tr, y_tr, X_te, chosen_k)
tp, fp, tn, fn = confusion(y_te, pred)
acc, prec, rec, f1, _ = metrics(tp, fp, tn, fn)
for name, val in (("tp", tp), ("fp", fp), ("tn", tn), ("fn", fn), ("accuracy", acc),
                  ("precision", prec), ("recall", rec), ("f1", f1)):
    put(f"knn_{name}", val)


# ---------- 2.8 choose the alert threshold with money (training rows only) ----------
def money(y_true, probs, tau):
    _, fp, _, fn = confusion(y_true, (probs >= tau).astype(int))
    return 50 * fp + 400 * fn


best_tau, best_cost = None, None
for k in range(1, 20):
    tau = k / 20
    c = money(y_tr, p_tr, tau)
    if best_cost is None or c < best_cost:   # strict: ties keep the smaller tau
        best_tau, best_cost = tau, c
put("cost_tau", best_tau)
put("cost_train_at_tau", best_cost)
put("cost_test_at_tau", money(y_te, p_te, best_tau))
put("cost_test_at_0.5", money(y_te, p_te, 0.5))
put("cost_test_flag_nobody", 400 * int(y_te.sum()))


# ---------- write outputs ----------
os.makedirs("outputs", exist_ok=True)
with open(os.path.join("outputs", "part2_results.txt"), "w") as f:
    for key, value in results:
        f.write(f"{key} = {fmt(value)}\n")

with open(os.path.join("outputs", "part2_thresholds.csv"), "w", newline="") as f:
    f.write("tau,tp,fp,tn,fn,tpr,fpr\n")
    for row in sweep_rows:
        f.write(",".join(fmt(v) for v in row) + "\n")

with open(os.path.join("outputs", "part2_knn_cv.csv"), "w", newline="") as f:
    f.write("K,mean_cv_f1\n")
    for K, f1 in cv_rows:
        f.write(f"{K},{f1:.4f}\n")

for name in ("part2_results.txt", "part2_thresholds.csv", "part2_knn_cv.csv"):
    print("==", name)
    print(open(os.path.join("outputs", name)).read())
