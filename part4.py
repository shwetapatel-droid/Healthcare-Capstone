"""Part 4 - Model-choice and architecture memo (numbers only; nothing is trained for Models A/B).
Writes outputs/part4_results.txt, part4_splits.csv, part4_voting.csv, part4_adaboost.csv,
part4_architecture.csv.  Run from the repository root:  python part4.py"""
import math
import os

import numpy as np

from common import (best_k, confusion, fmt, knn_cross_validate, knn_positive_share, knn_predict,
                    load_data, metrics, sigmoid, split_and_standardise, train_logistic)

X_all, y_all, _ = load_data()
s = split_and_standardise(X_all, y_all)
X_tr_raw, X_te_raw = s["X_tr_raw"], s["X_te_raw"]
X_tr, X_te, y_tr, y_te = s["X_tr"], s["X_te"], s["y_tr"], s["y_te"]

results = []


def put(key, value):
    results.append((key, value))


# ---------- 4.1 which split is purest? (training rows, original units) ----------
def entropy(pos, n):
    if n == 0:
        return 0.0
    total = 0.0
    for p in (pos / n, 1 - pos / n):
        if p > 0:
            total -= p * math.log2(p)
    return total


def gini(pos, n):
    if n == 0:
        return 0.0
    p = pos / n
    return 1.0 - p ** 2 - (1 - p) ** 2


n_tr, pos_tr = len(y_tr), int(y_tr.sum())
root_entropy, root_gini = entropy(pos_tr, n_tr), gini(pos_tr, n_tr)
put("root_entropy", root_entropy)
put("root_gini", root_gini)

# X1 = column 0, X3 = column 2, X6 = column 5, X7 = column 6
candidates = {
    "S1": X_tr_raw[:, 5] == 1,        # X6 = 1
    "S2": X_tr_raw[:, 6] == 1,        # X7 = 1
    "S3": X_tr_raw[:, 2] > 0.5,       # X3 > 0.5
    "S4": X_tr_raw[:, 0] <= 24,       # X1 <= 24
}
split_rows, info_gain, gini_gain = [], {}, {}
for name, yes in candidates.items():
    n_yes, n_no = int(yes.sum()), int((~yes).sum())
    p_yes, p_no = int(y_tr[yes].sum()), int(y_tr[~yes].sum())
    ig = root_entropy - (n_yes / n_tr) * entropy(p_yes, n_yes) - (n_no / n_tr) * entropy(p_no, n_no)
    gg = root_gini - (n_yes / n_tr) * gini(p_yes, n_yes) - (n_no / n_tr) * gini(p_no, n_no)
    info_gain[name], gini_gain[name] = ig, gg
    split_rows.append([name, n_yes, p_yes, n_no, p_no, ig, gg])

best_info = max(info_gain, key=lambda k: info_gain[k])    # first one wins on a tie
best_gini = max(gini_gain, key=lambda k: gini_gain[k])
put("best_split_by_info_gain", best_info)
put("best_split_by_gini_gain", best_gini)

# ---------- 4.2 stump, KNN, logistic, and two ways to combine ----------
best_row = next(r for r in split_rows if r[0] == best_info)
stump_rate_yes = best_row[2] / best_row[1]
stump_rate_no = best_row[4] / best_row[3]
put("stump_rate_yes", stump_rate_yes)
put("stump_rate_no", stump_rate_no)

# logistic model of Task 2.2 (same training recipe, imported from the shared helper)
w, b, _ = train_logistic(X_tr, y_tr, 0.1, 1000)
p_logit = sigmoid(X_te @ w + b)
pred_logit = (p_logit >= 0.3).astype(int)

# KNN of Task 2.7 with the K chosen by the same cross-validation
K = best_k(knn_cross_validate(X_tr, y_tr))
pred_knn = knn_predict(X_tr, y_tr, X_te, K)
p_knn = knn_positive_share(X_tr, y_tr, X_te, K)

# stump: probability = positive share on the record's side of the split
split_test = {"S1": X_te_raw[:, 5] == 1, "S2": X_te_raw[:, 6] == 1,
              "S3": X_te_raw[:, 2] > 0.5, "S4": X_te_raw[:, 0] <= 24}[best_info]
p_stump = np.where(split_test, stump_rate_yes, stump_rate_no)
pred_stump = (p_stump >= 0.3).astype(int)

pred_hard = ((pred_logit + pred_knn + pred_stump) >= 2).astype(int)
pred_soft = (((p_logit + p_knn + p_stump) / 3) >= 0.3).astype(int)

voting_rows = []
for name, pred in (("logistic", pred_logit), ("knn", pred_knn), ("stump", pred_stump),
                   ("hard_vote", pred_hard), ("soft_vote", pred_soft)):
    tp, fp, tn, fn = confusion(y_te, pred)
    _, prec, rec, f1, _ = metrics(tp, fp, tn, fn)
    voting_rows.append([name, tp, fp, tn, fn, prec, rec, f1])

# ---------- 4.3 two rounds of AdaBoost by hand ----------
y_ab = np.array([+1, +1, +1, -1, -1, -1, +1, -1])
h1 = np.array([+1, +1, -1, -1, -1, -1, -1, -1])
h2 = np.array([-1, +1, +1, -1, +1, -1, +1, -1])

weights = np.full(8, 1 / 8)
ada_rows, alphas = [], []
for rnd, h in ((1, h1), (2, h2)):
    eps = float(weights[h != y_ab].sum())
    alpha = 0.5 * math.log((1 - eps) / eps)
    unnorm = weights * np.exp(-alpha * y_ab * h)
    new_w = unnorm / unnorm.sum()
    for pt in range(8):
        ada_rows.append([rnd, pt + 1, weights[pt], unnorm[pt], new_w[pt]])
    put(f"round{rnd}_error", eps)
    put(f"round{rnd}_alpha", alpha)
    alphas.append(alpha)
    weights = new_w

score = alphas[0] * h1 + alphas[1] * h2
ensemble_pred = np.where(score > 0, 1, np.where(score < 0, -1, 0))    # 0 = exact tie (counts as wrong)
put("ensemble_accuracy", float(np.mean(ensemble_pred == y_ab)))

# ---------- 4.4 out-of-bag share ----------
put("oob_fraction", (1 - 1 / 560) ** 560)

# ---------- 4.5 sizing the neural networks (counting only) ----------
def dense_params(n_in, n_out):
    return n_in * n_out + n_out                      # weights + one bias per neuron


def conv_params(k, depth_in, n_filters):
    return k * k * depth_in * n_filters + n_filters  # k*k*depth per filter + one bias each


def conv_out(size, k, pad, stride):
    return (size - k + 2 * pad) // stride + 1


# Model A, option 1: fully connected 784 -> 16 -> 16 -> 10
mlp = [("mlp_hidden1", dense_params(784, 16)), ("mlp_hidden2", dense_params(16, 16)),
       ("mlp_output", dense_params(16, 10))]

# Model A, option 2: convolutional network (shapes tracked as we go)
side = 28
side = conv_out(side, 5, 2, 1)                       # conv1: 28 x 28 x 6
shape_conv1 = (side, side, 6)
side = conv_out(side, 2, 0, 2)                       # pool1: 14 x 14 x 6
shape_pool1 = (side, side, 6)
side = conv_out(side, 5, 0, 1)                       # conv2: 10 x 10 x 16
shape_conv2 = (side, side, 16)
side = conv_out(side, 2, 0, 2)                       # pool2: 5 x 5 x 16
shape_pool2 = (side, side, 16)
flat = side * side * 16
cnn = [("cnn_conv1", conv_params(5, 1, 6)), ("cnn_conv2", conv_params(5, 6, 16)),
       ("cnn_dense1", dense_params(flat, 32)), ("cnn_dense2", dense_params(32, 10))]
print("CNN shapes (not a results key):", shape_conv1, shape_pool1, shape_conv2, shape_pool2, "flatten", flat)

arch_rows = mlp + cnn
put("mlp_total", sum(p for _, p in mlp))
put("cnn_total", sum(p for _, p in cnn))

put("fc_layer_params", dense_params(128 * 128 * 3, 1024))
put("conv_layer_params", conv_params(3, 3, 64))

# Model B: simple RNN, 64-d inputs, 128-d hidden state, 16 classes
d_in, d_h, d_out = 64, 128, 16
put("rnn_total", d_h * d_in + d_h * d_h + d_out * d_h + d_h + d_out)   # W_xh, W_hh, W_hy, b_h, b_y

# ---------- write outputs ----------
os.makedirs("outputs", exist_ok=True)
with open(os.path.join("outputs", "part4_results.txt"), "w") as f:
    for key, val in results:
        f.write(f"{key} = {fmt(val)}\n")

with open(os.path.join("outputs", "part4_splits.csv"), "w", newline="") as f:
    f.write("split,n_yes,positives_yes,n_no,positives_no,info_gain,gini_gain\n")
    for row in split_rows:
        f.write(",".join(fmt(v) for v in row) + "\n")

with open(os.path.join("outputs", "part4_voting.csv"), "w", newline="") as f:
    f.write("model,tp,fp,tn,fn,precision,recall,f1\n")
    for row in voting_rows:
        f.write(",".join(fmt(v) for v in row) + "\n")

with open(os.path.join("outputs", "part4_adaboost.csv"), "w", newline="") as f:
    f.write("round,point,weight_before,weight_unnormalised,weight_after\n")
    for row in ada_rows:
        f.write(",".join(fmt(v) for v in row) + "\n")

with open(os.path.join("outputs", "part4_architecture.csv"), "w", newline="") as f:
    f.write("layer,parameters\n")
    for name, p in arch_rows:
        f.write(f"{name},{p}\n")

for name in ("part4_results.txt", "part4_splits.csv", "part4_voting.csv",
             "part4_adaboost.csv", "part4_architecture.csv"):
    print("==", name)
    print(open(os.path.join("outputs", name)).read())
