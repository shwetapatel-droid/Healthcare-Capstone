"""Part 1 - Estimation, inference and a regression baseline (all 800 rows).
Writes outputs/part1_results.txt.  Run from the repository root:  python part1.py"""
import csv
import math
import os

import numpy as np

# ---------- load data (file order; X1..X7 = columns 2..8, outcome = 9, value = 10) ----------
with open(os.path.join("data", "records.csv"), newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = [r for r in reader]

data = np.array([[float(v) for v in r[1:]] for r in rows])   # drop record_id
X1, X2, X3, X4, X5, X6, X7 = (data[:, j] for j in range(7))
y = data[:, 8]                                                # care_plan_cost_inr_thousands
n = len(y)

results = []   # (key, value) in output order


def put(key, value):
    results.append((key, value))


def mean(a):
    return np.sum(a) / len(a)


def sample_sd(a):
    m = mean(a)
    return math.sqrt(np.sum((a - m) ** 2) / (len(a) - 1))


def simple_regression(x, yy):
    """Closed-form one-predictor least squares, using n - 1 divisors."""
    mx, my = mean(x), mean(yy)
    cov_xy = np.sum((x - mx) * (yy - my)) / (len(x) - 1)
    var_x = np.sum((x - mx) ** 2) / (len(x) - 1)
    slope = cov_xy / var_x
    intercept = my - slope * mx
    fitted = intercept + slope * x
    return slope, intercept, fitted


def fit_stats(yy, fitted):
    my = mean(yy)
    tss = np.sum((yy - my) ** 2)
    ess = np.sum((fitted - my) ** 2)
    rss = np.sum((yy - fitted) ** 2)
    r2 = 1.0 - rss / tss
    rmse = math.sqrt(rss / len(yy))
    mae = mean(np.abs(yy - fitted))
    return tss, ess, rss, r2, rmse, mae


def adjusted_r2(r2, n_rows, p):
    return 1.0 - (1.0 - r2) * (n_rows - 1) / (n_rows - p - 1)


def halves_sd(fitted, resid):
    """Sort by fitted value (stable, ties keep row order); SD of residuals in each half."""
    order = np.argsort(fitted, kind="stable")
    half = len(order) // 2
    lower = sample_sd(resid[order[:half]])
    upper = sample_sd(resid[order[half:]])
    return lower, upper, upper / lower


# ---------- 1.1 estimate with an interval ----------
mean_value = mean(y)
sd_value = sample_sd(y)
se_value = sd_value / math.sqrt(n)
put("n", n)
put("mean_value", mean_value)
put("sd_value", sd_value)
put("se_value", se_value)
put("ci95_low", mean_value - 1.96 * se_value)
put("ci95_high", mean_value + 1.96 * se_value)

# ---------- 1.2 two-tailed z-test of H0: mu = 8.0 ----------
z_stat = (mean_value - 8.0) / se_value
put("z_stat", z_stat)
put("reject_h0", abs(z_stat) > 1.96)

# ---------- 1.3 sample size for margin E = 0.5 ----------
E = 0.5
put("n_required", math.ceil((1.96 * sd_value / E) ** 2))

# ---------- 1.4 simple regression of value on X4 (closed form) ----------
reg_slope, reg_intercept, fitted_raw = simple_regression(X4, y)
tss, ess, rss, r2, rmse, mae = fit_stats(y, fitted_raw)
put("reg_slope", reg_slope)
put("reg_intercept", reg_intercept)
put("tss", tss)
put("ess", ess)
put("rss", rss)
put("tss_equals_ess_plus_rss", abs(tss - ess - rss) < 1e-6 * tss)
put("r2", r2)
put("rmse", rmse)
put("mae", mae)

# ---------- 1.5 same line by batch gradient descent on standardised X4 ----------
mean_x4, sd_x4 = mean(X4), sample_sd(X4)
z = (X4 - mean_x4) / sd_x4
m, c, eta = 0.0, 0.0, 0.1


def cost(m_, c_):
    e = y - (m_ * z + c_)
    return np.sum(e ** 2) / n


put("gd_J0", cost(m, c))
checkpoints = {1, 10, 100, 500}
for step in range(1, 501):
    e = y - (m * z + c)
    grad_m = -(2.0 / n) * np.sum(z * e)
    grad_c = -(2.0 / n) * np.sum(e)
    m, c = m - eta * grad_m, c - eta * grad_c     # simultaneous update
    if step in checkpoints:
        put(f"gd_J{step}", cost(m, c))
gd_slope = m / sd_x4
gd_intercept = c - m * mean_x4 / sd_x4
put("gd_slope", gd_slope)
put("gd_intercept", gd_intercept)
put("gd_slope_gap", abs(gd_slope - reg_slope))

# ---------- 1.6 funnel check, then the log-log remedy ----------
lo, up, ratio = halves_sd(fitted_raw, y - fitted_raw)
put("resid_sd_lower_raw", lo)
put("resid_sd_upper_raw", up)
put("resid_sd_ratio_raw", ratio)

ln_y, ln_x4 = np.log(y), np.log(X4)
ll_slope, ll_intercept, fitted_log = simple_regression(ln_x4, ln_y)
_, _, _, ll_r2, ll_rmse, _ = fit_stats(ln_y, fitted_log)
put("loglog_intercept", ll_intercept)
put("loglog_slope", ll_slope)
put("loglog_r2", ll_r2)
put("loglog_rmse", ll_rmse)
lo, up, ratio = halves_sd(fitted_log, ln_y - fitted_log)
put("resid_sd_lower_log", lo)
put("resid_sd_upper_log", up)
put("resid_sd_ratio_log", ratio)

# ---------- 1.7 multiple regression by the normal equation ----------
X = np.column_stack([np.ones(n), ln_x4, X1, X2, X3, X5, X6, X7])
beta = np.linalg.solve(X.T @ X, X.T @ ln_y)
fitted_mr = X @ beta
_, _, _, mr_r2, _, _ = fit_stats(ln_y, fitted_mr)
for j, b in enumerate(beta):
    put(f"mr_beta_{j}", b)
put("mr_r2", mr_r2)
put("mr_adj_r2", adjusted_r2(mr_r2, n, 7))
put("loglog_adj_r2", adjusted_r2(ll_r2, n, 1))


# ---------- write results ----------
def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.4f}"


os.makedirs("outputs", exist_ok=True)
with open(os.path.join("outputs", "part1_results.txt"), "w") as f:
    for key, value in results:
        f.write(f"{key} = {fmt(value)}\n")
print(open(os.path.join("outputs", "part1_results.txt")).read())
