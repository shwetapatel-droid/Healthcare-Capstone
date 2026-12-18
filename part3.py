"""Part 3 - Segmentation and dimensionality reduction (all 800 rows, X1..X5).
Writes outputs/part3_results.txt, outputs/part3_segments.csv, outputs/part3_hierarchical.csv.
Run from the repository root:  python part3.py"""
import csv
import os

import numpy as np

# ---------- load data ----------
with open(os.path.join("data", "records.csv"), newline="") as f:
    reader = csv.reader(f)
    next(reader)
    data = np.array([[float(v) for v in r[1:]] for r in reader])

X_raw = data[:, 0:5]                 # X1..X5 (continuous predictors)
outcome = data[:, 7]
value = data[:, 8]
n = len(X_raw)

results = []


def put(key, val):
    results.append((key, val))


# ---------- 3.1 K-means from scratch ----------
mu = X_raw.sum(axis=0) / n
sd = np.sqrt(((X_raw - mu) ** 2).sum(axis=0) / (n - 1))
X = (X_raw - mu) / sd


def kmeans(X, K):
    """Pinned K-means: start rows 0, n//K, 2*(n//K), ...; stop at first pass with no change."""
    step = len(X) // K
    centroids = X[[i * step for i in range(K)]].copy()
    labels = None
    passes = 0
    while True:
        passes += 1
        # squared distance of every row to every centroid; argmin keeps the lowest index on ties
        d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(d2, axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            members = X[labels == k]
            if len(members) > 0:                   # empty cluster keeps its centroid
                centroids[k] = members.sum(axis=0) / len(members)
    wcss = float(((X - centroids[labels]) ** 2).sum())
    return labels, centroids, wcss, passes


wcss = {}
km_labels = {}
for K in range(2, 7):
    labels, cents, w, passes = kmeans(X, K)
    wcss[K] = w
    km_labels[K] = labels
    put(f"wcss_k{K}", w)
    print(f"K={K}: {passes} assignment passes")     # progress note; not a results key

# ---------- 3.2 elbow rule ----------
elbow_k = None
for K in (3, 4, 5):
    if wcss[K] - wcss[K + 1] < 0.5 * (wcss[K - 1] - wcss[K]):
        elbow_k = K
        break
put("elbow_k", elbow_k if elbow_k is not None else 0)   # 0 would mean "no K met the rule"
print("elbow_k:", elbow_k)

# ---------- 3.3 profile the K = 3 segments ----------
lab3 = km_labels[3]
order = sorted(range(3), key=lambda k: X_raw[lab3 == k, 2].mean())   # ascending mean X3
segment_of = {}                                                       # cluster id -> A/B/C
seg_names = ["A", "B", "C"]
for rank, k in enumerate(order):
    segment_of[k] = seg_names[rank]
seg_label = np.array([seg_names.index(segment_of[k]) for k in lab3])  # 0/1/2 per row

segment_rows = []
for s, name in enumerate(seg_names):
    mask = seg_label == s
    size = int(mask.sum())
    means = X_raw[mask].sum(axis=0) / size
    segment_rows.append([name, size, *means, outcome[mask].sum() / size, value[mask].sum() / size])
    put(f"size_segment_{name}", size)

# ---------- 3.4 hierarchical clustering on the supplied table ----------
names = ["E1", "E2", "E3", "E4", "E5", "E6"]
D = np.array([
    [0.0, 7.9, 7.4, 2.9, 2.9, 6.1],
    [7.9, 0.0, 1.4, 5.9, 5.3, 2.0],
    [7.4, 1.4, 0.0, 5.8, 4.6, 1.3],
    [2.9, 5.9, 5.8, 0.0, 2.8, 4.5],
    [2.9, 5.3, 4.6, 2.8, 0.0, 3.4],
    [6.1, 2.0, 1.3, 4.5, 3.4, 0.0],
])


def linkage_distance(a, b, rule):
    dists = [D[i, j] for i in a for j in b]       # all member-to-member distances
    if rule == "single":
        return min(dists)
    if rule == "complete":
        return max(dists)
    return sum(dists) / len(dists)                # average


def cluster_name(members):
    return "+".join(names[i] for i in sorted(members))


def agglomerate(rule):
    clusters = [[i] for i in range(6)]
    merges = []
    while len(clusters) > 1:
        best = None
        for p in range(len(clusters)):
            for q in range(p + 1, len(clusters)):
                h = linkage_distance(clusters[p], clusters[q], rule)
                if best is None or h < best[0]:
                    best = (h, p, q)
        h, p, q = best
        a, b = clusters[p], clusters[q]
        first, second = (a, b) if min(a) < min(b) else (b, a)
        merges.append((cluster_name(first), cluster_name(second), h))
        clusters = [c for idx, c in enumerate(clusters) if idx not in (p, q)] + [a + b]
    return merges


hier_rows = []
for rule in ("single", "complete", "average"):
    merges = agglomerate(rule)
    for m_no, (ca, cb, h) in enumerate(merges, start=1):
        hier_rows.append([rule, m_no, ca, cb, h])
    heights = [m[2] for m in merges]
    gaps = [heights[i + 1] - heights[i] for i in range(4)]
    biggest = gaps.index(max(gaps)) + 1            # merges below the cut
    put(f"{rule}_clusters_at_cut", 6 - biggest)

# ---------- 3.5 PCA by the seven steps ----------
mean_vec = X.sum(axis=0) / n                         # step 1 (all ~0 after standardising)
Xc = X - mean_vec                                    # step 2
S = (Xc.T @ Xc) / (n - 1)                            # step 3
eigvals, eigvecs = np.linalg.eigh(S)                 # step 4
idx = np.argsort(eigvals)[::-1]                      # step 5
eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
for j in range(eigvecs.shape[1]):                    # sign convention
    if eigvecs[np.argmax(np.abs(eigvecs[:, j])), j] < 0:
        eigvecs[:, j] = -eigvecs[:, j]
W = eigvecs[:, :2]                                   # step 6
Z = Xc @ W                                           # step 7

total = eigvals.sum()
put("eigenvalue_sum", total)
for j in range(5):
    put(f"eigenvalue_{j + 1}", eigvals[j])
ratios = eigvals / total
for j in range(5):
    put(f"explained_ratio_{j + 1}", ratios[j])
cum = np.cumsum(ratios)
for j in range(5):
    put(f"cumulative_ratio_{j + 1}", cum[j])
put("components_for_80pct", int(np.argmax(cum >= 0.8)) + 1)
for pc in (0, 1):
    for j in range(5):
        put(f"pc{pc + 1}_loading_X{j + 1}", eigvecs[j, pc])
for r in range(3):
    put(f"row{r + 1}_pc1", Z[r, 0])
    put(f"row{r + 1}_pc2", Z[r, 1])
for s, name in enumerate(seg_names):
    put(f"mean_pc1_segment_{name}", Z[seg_label == s, 0].sum() / (seg_label == s).sum())


# ---------- write outputs ----------
def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.4f}"


os.makedirs("outputs", exist_ok=True)
with open(os.path.join("outputs", "part3_results.txt"), "w") as f:
    for key, val in results:
        f.write(f"{key} = {fmt(val)}\n")

with open(os.path.join("outputs", "part3_segments.csv"), "w", newline="") as f:
    f.write("segment,size,mean_X1,mean_X2,mean_X3,mean_X4,mean_X5,outcome_rate,mean_value\n")
    for row in segment_rows:
        f.write(",".join(fmt(v) for v in row) + "\n")

with open(os.path.join("outputs", "part3_hierarchical.csv"), "w", newline="") as f:
    f.write("linkage,merge_no,cluster_a,cluster_b,height\n")
    for row in hier_rows:
        f.write(",".join(fmt(v) for v in row) + "\n")

for name in ("part3_results.txt", "part3_segments.csv", "part3_hierarchical.csv"):
    print("==", name)
    print(open(os.path.join("outputs", name)).read())
