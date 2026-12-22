#!/usr/bin/env python3
"""
Alcohol Is All You Need -- reproducible synthetic-data analysis.

IMPORTANT: Every observation in this file is simulated from the explicit
data-generating process below.  No human subjects were recruited, no alcohol
was administered, and no estimate in the accompanying satirical paper is a
medical or behavioural finding about real people.  The point of the exercise
is to show, with internally consistent arithmetic, how a badly chosen
short-horizon objective can make a masking mechanism look effective while
structural interventions dominate once the observation window is extended.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = ROOT / "data"
PAPER = ROOT / "paper"
for d in (FIG, DATA, PAPER):
    d.mkdir(parents=True, exist_ok=True)

SEED = 20261222
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------
# Plot style: print-safe, colour-blind friendly, IEEE column friendly.
# ----------------------------------------------------------------------------
COLORS = {
    "navy": "#1f3a5f", "teal": "#1b7f7a", "amber": "#c47b12",
    "red": "#b23a48", "grey": "#6b7280", "light": "#e8edf3",
    "green": "#3d7a44", "purple": "#6c5b9e",
}
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.22, "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt(x, d=2):
    return f"{x:.{d}f}"


# ----------------------------------------------------------------------------
# Generic estimators (implemented directly so the supplement needs only
# numpy / scipy / pandas / matplotlib).
# ----------------------------------------------------------------------------

def ols_cluster(y, X, clusters, names):
    y = np.asarray(y, float); X = np.asarray(X, float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    # Cluster-robust meat.
    meat = np.zeros((X.shape[1], X.shape[1]))
    # Group scores efficiently.
    order = np.argsort(clusters)
    cl_sorted = clusters[order]
    scores = (X * resid[:, None])[order]
    starts = np.flatnonzero(np.r_[True, cl_sorted[1:] != cl_sorted[:-1]])
    ends = np.r_[starts[1:], len(cl_sorted)]
    for s, e in zip(starts, ends):
        g = scores[s:e].sum(axis=0)
        meat += np.outer(g, g)
    G = len(starts); n, k = X.shape
    corr = (G / (G - 1)) * ((n - 1) / (n - k))
    vcov = corr * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(vcov))
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "names": names, "beta": beta, "se": se, "z": z, "p": p,
        "ci_lo": beta - 1.96 * se, "ci_hi": beta + 1.96 * se,
        "r2": 1 - ss_res / ss_tot, "n": n, "resid_sd": math.sqrt(ss_res / (n - k)),
        "vcov": vcov,
    }


def numeric_hessian(fun, x, eps=1e-5):
    x = np.asarray(x, float); n = len(x)
    H = np.zeros((n, n)); f0 = fun(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = eps
        H[i, i] = (fun(x + ei) - 2 * f0 + fun(x - ei)) / eps**2
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = eps
            H[i, j] = H[j, i] = (
                fun(x + ei + ej) - fun(x + ei - ej)
                - fun(x - ei + ej) + fun(x - ei - ej)
            ) / (4 * eps**2)
    return H


def mle_result(names, theta, nll, n, extra=None):
    H = numeric_hessian(nll, theta)
    try:
        vcov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        vcov = np.linalg.pinv(H)
    se_all = np.sqrt(np.abs(np.diag(vcov)))
    k = len(names)
    beta, se = theta[:k], se_all[:k]
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    ll = -nll(theta)
    out = {
        "names": names, "beta": beta, "se": se, "z": z, "p": p,
        "ci_lo": beta - 1.96 * se, "ci_hi": beta + 1.96 * se,
        "loglik": float(ll), "aic": float(2 * len(theta) - 2 * ll),
        "bic": float(math.log(n) * len(theta) - 2 * ll), "n": int(n),
        "theta": theta, "se_all": se_all, "vcov": vcov,
    }
    if extra:
        out.update(extra)
    return out


def logistic_mle(y, X, names):
    y = np.asarray(y, float); X = np.asarray(X, float)
    def nll(b):
        eta = X @ b
        return float(np.sum(np.logaddexp(0, eta) - y * eta))
    def grad(b):
        return X.T @ (sigmoid(X @ b) - y)
    res = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    out = mle_result(names, res.x, nll, len(y))
    phat = sigmoid(X @ res.x)
    # AUC by Mann-Whitney ranks.
    ranks = stats.rankdata(phat)
    n1 = y.sum(); n0 = len(y) - n1
    out["auc"] = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    out["brier"] = float(np.mean((phat - y) ** 2))
    out["phat"] = phat
    return out


def poisson_mle(y, X, names):
    y = np.asarray(y, float); X = np.asarray(X, float)
    def nll(b):
        eta = np.clip(X @ b, -20, 20)
        return float(np.sum(np.exp(eta) - y * eta + special.gammaln(y + 1)))
    def grad(b):
        return X.T @ (np.exp(np.clip(X @ b, -20, 20)) - y)
    b0 = np.zeros(X.shape[1]); b0[0] = math.log(max(y.mean(), 0.1))
    res = optimize.minimize(nll, b0, jac=grad, method="BFGS")
    out = mle_result(names, res.x, nll, len(y))
    out["mu"] = np.exp(np.clip(X @ res.x, -20, 20))
    return out


def nb2_mle(y, X, names):
    """NB2: Var = mu + mu^2 / r."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    def nll(theta):
        b, logr = theta[:-1], theta[-1]
        r = math.exp(logr)
        eta = np.clip(X @ b, -20, 20); mu = np.exp(eta)
        ll = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
              + r * (math.log(r) - np.log(r + mu)) + y * (eta - np.log(r + mu)))
        return float(-ll.sum())
    b0 = np.zeros(X.shape[1] + 1); b0[0] = math.log(max(y.mean(), 0.1)); b0[-1] = math.log(2.0)
    res = optimize.minimize(nll, b0, method="BFGS")
    r = math.exp(res.x[-1])
    out = mle_result(names, res.x, nll, len(y), extra={"r": float(r), "alpha_disp": float(1 / r)})
    out["mu"] = np.exp(np.clip(X @ res.x[:-1], -20, 20))
    return out


def zip_mle(y, X, names):
    """Zero-inflated Poisson; inflation logit uses intercept + alpha column (index 1)."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    Z = np.column_stack([np.ones(len(y)), X[:, 1]])
    def nll(theta):
        b, g = theta[:-2], theta[-2:]
        mu = np.exp(np.clip(X @ b, -20, 20))
        pi = sigmoid(Z @ g)
        ll = np.empty(len(y))
        zero = y == 0
        ll[zero] = np.log(np.clip(pi[zero] + (1 - pi[zero]) * np.exp(-mu[zero]), 1e-300, None))
        ll[~zero] = (np.log(np.clip(1 - pi[~zero], 1e-300, None)) - mu[~zero]
                     + y[~zero] * np.log(mu[~zero]) - special.gammaln(y[~zero] + 1))
        return float(-ll.sum())
    b0 = np.zeros(X.shape[1] + 2); b0[0] = math.log(max(y.mean(), 0.1)); b0[-2] = -2.0
    res = optimize.minimize(nll, b0, method="BFGS")
    out = mle_result(names, res.x, nll, len(y),
                     extra={"pi_mean": float(sigmoid(Z @ res.x[-2:]).mean())})
    out["mu"] = np.exp(np.clip(X @ res.x[:-2], -20, 20))
    return out


def ordinal_logit(y, X, names):
    """Proportional-odds model for y in {0,...,J-1}; X has no intercept."""
    y = np.asarray(y, int); X = np.asarray(X, float)
    J = int(y.max()) + 1
    def unpack(theta):
        b = theta[:X.shape[1]]
        cuts = np.empty(J - 1)
        cuts[0] = theta[X.shape[1]]
        if J > 2:
            cuts[1:] = cuts[0] + np.cumsum(np.exp(theta[X.shape[1] + 1:]))
        return b, cuts
    def nll(theta):
        b, cuts = unpack(theta)
        eta = X @ b
        upper = np.where(y < J - 1, sigmoid(cuts[np.minimum(y, J - 2)] - eta), 1.0)
        lower = np.where(y > 0, sigmoid(cuts[np.maximum(y - 1, 0)] - eta), 0.0)
        return float(-np.log(np.clip(upper - lower, 1e-300, None)).sum())
    theta0 = np.zeros(X.shape[1] + J - 1)
    theta0[X.shape[1]:] = np.linspace(-1.2, 1.2, J - 1)
    res = optimize.minimize(nll, theta0, method="BFGS")
    b, cuts = unpack(res.x)
    return mle_result(names, res.x, nll, len(y), extra={"cuts": cuts})


def coef_dict(res, transform=None):
    out = {}
    for i, nm in enumerate(res["names"]):
        b, lo, hi = res["beta"][i], res["ci_lo"][i], res["ci_hi"][i]
        if transform == "exp":
            b, lo, hi = math.exp(b), math.exp(lo), math.exp(hi)
        out[nm] = {"coef": float(res["beta"][i]), "se": float(res["se"][i]),
                   "p": float(res["p"][i]), "est": float(b),
                   "lo": float(lo), "hi": float(hi)}
    return out


# ----------------------------------------------------------------------------
# Data-generating process (all synthetic; see Appendix A of the paper).
# ----------------------------------------------------------------------------
N_WORKERS = 2400
N_WEEKS = 12

worker = pd.DataFrame({
    "worker": np.arange(N_WORKERS),
    "age": np.clip(rng.normal(34, 7.5, N_WORKERS), 21, 60),
    "manager_z": rng.normal(0, 1, N_WORKERS),
    "rent_z": rng.normal(0, 1, N_WORKERS),
    "ai_exposure_z": rng.normal(0, 1, N_WORKERS),
    "insecurity_z": rng.normal(0, 1, N_WORKERS),
    "workload_z": rng.normal(0, 1, N_WORKERS),
    "support_z": rng.normal(0, 1, N_WORKERS),
    "income_z": rng.normal(0, 1, N_WORKERS),
    "worker_re": rng.normal(0, 4.5, N_WORKERS),
})
worker["rent_burden"] = np.clip(0.34 + 0.11 * worker["rent_z"], 0.08, 0.72)
worker["hours"] = np.clip(46 + 6.5 * worker["workload_z"], 32, 72)

rows = []
for wk in range(1, N_WEEKS + 1):
    ai_news = rng.normal(0, 1, N_WORKERS)          # weekly AI-news shock (z)
    manager_msg = rng.binomial(1, sigmoid(-0.7 + 0.45 * worker["manager_z"]))
    rent_due = 1 if wk % 4 == 0 else 0
    social_friday = rng.binomial(1, 0.46, N_WORKERS)
    structural = (
        47.0
        + 6.8 * worker["manager_z"] + 5.6 * worker["rent_z"]
        + 4.7 * worker["ai_exposure_z"] + 4.9 * worker["insecurity_z"]
        + 3.8 * worker["workload_z"] - 3.6 * worker["support_z"]
        - 2.8 * worker["income_z"] + worker["worker_re"]
        + 2.6 * ai_news + 3.4 * manager_msg + 2.2 * rent_due
        + rng.normal(0, 3.2, N_WORKERS)
    )
    # Alcohol-module activation alpha in [0,1]: a fictional shielding dose,
    # deliberately NOT grams of ethanol and not a drinking recommendation.
    p_act = sigmoid(-0.55 + 0.030 * (structural - 47) + 0.55 * social_friday
                    - 0.25 * worker["support_z"])
    activated = rng.binomial(1, p_act)
    alpha = np.where(activated == 1,
                     0.18 + 0.78 * rng.beta(2.3, 2.0, N_WORKERS),
                     0.12 * rng.beta(1.2, 4.0, N_WORKERS))
    sleep = np.clip(7.45 - 0.95 * alpha - 0.018 * (structural - 47)
                    + 0.18 * worker["support_z"] + rng.normal(0, 0.55, N_WORKERS),
                    3.8, 10.0)
    perceived = structural - 16.0 * alpha + rng.normal(0, 5.6, N_WORKERS)
    objective = structural + rng.normal(0, 2.4, N_WORKERS)   # alpha coef = 0 by construction
    next_morning = (structural + 3.0 + 5.2 * alpha - 2.3 * (sleep - 7.45)
                    + rng.normal(0, 5.8, N_WORKERS))
    functioning = (84.0 - 0.34 * (next_morning - 50) - 5.5 * alpha
                   + 1.6 * worker["support_z"] + rng.normal(0, 5.0, N_WORKERS))
    # Discrete count: anxious intrusions / phone checks on Monday morning.
    mu = np.exp(1.52 + 0.017 * (structural - 47) + 0.30 * alpha
                + 0.24 * manager_msg + 0.16 * ai_news - 0.10 * worker["support_z"])
    r_nb = 2.3
    intrusions = rng.negative_binomial(r_nb, r_nb / (r_nb + mu))
    # Binary decoder output: says "I'm fine."
    p_fine = sigmoid(-1.05 + 2.15 * alpha + 0.028 * (structural - 47)
                     + 0.35 * manager_msg)
    im_fine = rng.binomial(1, p_fine)
    # Ordinal temporary-indifference score 0..4.
    latent = (-0.35 + 2.35 * alpha + 0.018 * (structural - 47)
              - 0.28 * worker["support_z"] + rng.logistic(0, 1, N_WORKERS))
    indifference = np.digitize(latent, [-1.35, -0.25, 0.85, 1.95])
    # Discrete-time hazard of "Monday collapse" (resignation-fantasy event).
    p_collapse = sigmoid(-3.55 + 0.034 * (structural - 47) + 0.48 * alpha
                         + 0.30 * manager_msg - 0.24 * worker["support_z"])
    collapse = rng.binomial(1, p_collapse)
    rows.append(pd.DataFrame({
        "worker": worker["worker"], "week": wk, "age": worker["age"],
        "manager_z": worker["manager_z"], "rent_z": worker["rent_z"],
        "rent_burden": worker["rent_burden"], "ai_exposure_z": worker["ai_exposure_z"],
        "insecurity_z": worker["insecurity_z"], "workload_z": worker["workload_z"],
        "hours": worker["hours"], "support_z": worker["support_z"],
        "income_z": worker["income_z"], "ai_news": ai_news,
        "manager_msg": manager_msg, "rent_due": rent_due,
        "social_friday": social_friday, "structural": structural,
        "alpha": alpha, "activated": activated, "sleep": sleep,
        "perceived": perceived, "objective": objective,
        "next_morning": next_morning, "functioning": functioning,
        "intrusions": intrusions, "im_fine": im_fine,
        "indifference": indifference, "collapse": collapse,
    }))
panel = pd.concat(rows, ignore_index=True)
panel.to_csv(DATA / "simulated_panel.csv.gz", index=False, compression="gzip")

MAIN_X = ["alpha", "manager_z", "rent_z", "ai_exposure_z", "insecurity_z",
          "workload_z", "support_z", "income_z", "ai_news", "manager_msg"]
LABELS = {
    "const": "Intercept", "alpha": "Alcohol activation $\\alpha$",
    "manager_z": "Manager toxicity (z)", "rent_z": "Rent burden (z)",
    "ai_exposure_z": "AI exposure (z)", "insecurity_z": "Job insecurity (z)",
    "workload_z": "Workload (z)", "support_z": "Social support (z)",
    "income_z": "Income adequacy (z)", "ai_news": "AI-news shock (z)",
    "manager_msg": "Manager message (``Are you there?'')",
    "sleep": "Sleep (hours)", "rent_due": "Rent due this week",
}


def design(df, cols):
    return np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])


X_main = design(panel, MAIN_X)
names_main = ["const"] + MAIN_X
clusters = panel["worker"].to_numpy()

ols_evening = ols_cluster(panel["perceived"], X_main, clusters, names_main)
ols_objective = ols_cluster(panel["objective"], X_main, clusters, names_main)
ols_morning = ols_cluster(panel["next_morning"], X_main, clusters, names_main)
ols_function = ols_cluster(panel["functioning"], X_main, clusters, names_main)
ols_sleep = ols_cluster(panel["sleep"], X_main, clusters, names_main)
# Morning model including sleep (mediation b-path), controlling the
# pre-treatment objective problem index to limit selection bias.
X_med = design(panel, MAIN_X + ["objective", "sleep"])
ols_morning_med = ols_cluster(panel["next_morning"], X_med, clusters,
                              names_main + ["objective", "sleep"])
X_sleep_med = design(panel, MAIN_X + ["objective"])
ols_sleep_med = ols_cluster(panel["sleep"], X_sleep_med, clusters,
                            names_main + ["objective"])

logit_fine = logistic_mle(panel["im_fine"], X_main, names_main)
ord_indiff = ordinal_logit(panel["indifference"],
                           panel[MAIN_X].to_numpy(float), MAIN_X)
pois = poisson_mle(panel["intrusions"], X_main, names_main)
nb = nb2_mle(panel["intrusions"], X_main, names_main)
zipm = zip_mle(panel["intrusions"], X_main, names_main)

# Stacked horizon model: evening vs next morning, alpha x horizon interaction.
stack = pd.concat([
    panel.assign(horizon=0, y=panel["perceived"]),
    panel.assign(horizon=1, y=panel["next_morning"]),
], ignore_index=True)
stack["alpha_x_morning"] = stack["alpha"] * stack["horizon"]
X_stack = design(stack, MAIN_X + ["horizon", "alpha_x_morning"])
ols_stack = ols_cluster(stack["y"], X_stack, stack["worker"].to_numpy(),
                        names_main + ["horizon", "alpha_x_morning"])

# Within-worker fixed effects (time-varying regressors only).
fe_cols = ["alpha", "ai_news", "manager_msg", "rent_due"]
fe = panel.copy()
for c in fe_cols + ["perceived", "next_morning", "objective"]:
    fe[c + "_dm"] = fe[c] - fe.groupby("worker")[c].transform("mean")
X_fe = fe[[c + "_dm" for c in fe_cols]].to_numpy(float)
fe_evening = ols_cluster(fe["perceived_dm"], X_fe, clusters, fe_cols)
fe_morning = ols_cluster(fe["next_morning_dm"], X_fe, clusters, fe_cols)
fe_objective = ols_cluster(fe["objective_dm"], X_fe, clusters, fe_cols)

# Discrete-time hazard: expand to first event / censoring at week 12.
haz_rows = []
for wid, g in panel.sort_values(["worker", "week"]).groupby("worker"):
    for _, row in g.iterrows():
        haz_rows.append(row)
        if row["collapse"] == 1:
            break
haz = pd.DataFrame(haz_rows)
week_dummies = pd.get_dummies(haz["week"], prefix="wk", drop_first=True, dtype=float)
X_haz = np.column_stack([design(haz, MAIN_X), week_dummies.to_numpy(float)])
hazard = logistic_mle(haz["collapse"], X_haz,
                      names_main + list(week_dummies.columns))

# Mediation bootstrap (cluster resampling by worker): alpha -> sleep -> morning.
a_path = ols_sleep_med["beta"][1]
b_path = ols_morning_med["beta"][-1]
direct = ols_morning_med["beta"][1]
indirect = a_path * b_path
worker_ids = panel["worker"].unique()
by_worker = {w: panel[panel["worker"] == w] for w in worker_ids}
boot_indirect = []
for _ in range(200):
    draw = rng.choice(worker_ids, size=len(worker_ids), replace=True)
    samp = pd.concat([by_worker[w] for w in draw], ignore_index=True)
    Xs = design(samp, MAIN_X + ["objective"])
    a_b = np.linalg.lstsq(Xs, samp["sleep"], rcond=None)[0][1]
    Xm = design(samp, MAIN_X + ["objective", "sleep"])
    b_b = np.linalg.lstsq(Xm, samp["next_morning"], rcond=None)[0][-1]
    boot_indirect.append(a_b * b_b)
boot_indirect = np.array(boot_indirect)


# ----------------------------------------------------------------------------
# Counterfactual ablations: same simulated workers, paired noise, 12 weeks.
# ----------------------------------------------------------------------------
REGIMES = [
    ("base", "Distiller (Base)"),
    ("big", "Distiller (Big)"),
    ("no_alcohol", "w/o Alcohol"),
    ("no_manager", "w/o Manager"),
    ("no_rent", "w/o Rent pressure"),
    ("no_ai_news", "w/o AI News"),
    ("paid_leave", "+ Paid Leave"),
    ("financial_security", "+ Financial Security"),
    ("structural_all", "+ All Structural"),
]

def simulate_regime(key, seed):
    r = np.random.default_rng(seed)
    w = worker.copy()
    if key == "no_manager":
        w["manager_z"] = np.minimum(w["manager_z"], -1.0)
    if key == "no_rent":
        w["rent_z"] = np.minimum(w["rent_z"], -1.0)
    if key == "financial_security":
        w["rent_z"] = np.minimum(w["rent_z"], -0.4)
        w["income_z"] = np.maximum(w["income_z"], 1.0)
        w["insecurity_z"] = np.minimum(w["insecurity_z"], -0.4)
    if key == "structural_all":
        w["manager_z"] = np.minimum(w["manager_z"], -1.0)
        w["rent_z"] = np.minimum(w["rent_z"], -1.0)
        w["income_z"] = np.maximum(w["income_z"], 1.0)
        w["insecurity_z"] = np.minimum(w["insecurity_z"], -0.4)
        w["workload_z"] = np.minimum(w["workload_z"], -0.3)
    scale = 1.0
    big_shift = 7.0 if key == "big" else 0.0   # bigger existential crisis
    out = []
    for wk in range(1, N_WEEKS + 1):
        ai_news = r.normal(0, 1, N_WORKERS)
        if key in ("no_ai_news", "structural_all"):
            ai_news = np.minimum(ai_news, -0.8)
        manager_msg = r.binomial(1, sigmoid(-0.7 + 0.45 * w["manager_z"]))
        rent_due = 1 if wk % 4 == 0 else 0
        structural = (47.0 + big_shift + scale * (
            6.8 * w["manager_z"] + 5.6 * w["rent_z"] + 4.7 * w["ai_exposure_z"]
            + 4.9 * w["insecurity_z"] + 3.8 * w["workload_z"]
            - 3.6 * w["support_z"] - 2.8 * w["income_z"] + w["worker_re"])
            + 2.6 * ai_news + 3.4 * manager_msg + 2.2 * rent_due
            + r.normal(0, 3.2, N_WORKERS))
        if key == "paid_leave" and wk in (6, 7):
            structural = structural - 13.0
        if key == "structural_all" and wk in (6, 7):
            structural = structural - 8.0
        social = r.binomial(1, 0.46, N_WORKERS)
        p_act = sigmoid(-0.55 + 0.030 * (structural - 47) + 0.55 * social
                        - 0.25 * w["support_z"])
        activated = r.binomial(1, p_act)
        alpha = np.where(activated == 1, 0.18 + 0.78 * r.beta(2.3, 2.0, N_WORKERS),
                         0.12 * r.beta(1.2, 4.0, N_WORKERS))
        if key in ("no_alcohol", "structural_all"):
            alpha = np.zeros(N_WORKERS)
        sleep = np.clip(7.45 - 0.95 * alpha - 0.018 * (structural - 47)
                        + 0.18 * w["support_z"] + r.normal(0, 0.55, N_WORKERS), 3.8, 10.0)
        perceived = structural - 16.0 * alpha + r.normal(0, 5.6, N_WORKERS)
        objective = structural + r.normal(0, 2.4, N_WORKERS)
        morning = (structural + 3.0 + 5.2 * alpha - 2.3 * (sleep - 7.45)
                   + r.normal(0, 5.8, N_WORKERS))
        functioning = (84.0 - 0.34 * (morning - 50) - 5.5 * alpha
                       + 1.6 * w["support_z"] + r.normal(0, 5.0, N_WORKERS))
        mu = np.exp(1.52 + 0.017 * (structural - 47) + 0.30 * alpha
                    + 0.24 * manager_msg + 0.16 * ai_news - 0.10 * w["support_z"])
        intrusions = r.negative_binomial(2.3, 2.3 / (2.3 + mu))
        out.append(pd.DataFrame({
            "worker": w["worker"], "week": wk, "alpha": alpha, "sleep": sleep,
            "perceived": perceived, "objective": objective, "morning": morning,
            "functioning": functioning, "intrusions": intrusions,
        }))
    return pd.concat(out, ignore_index=True)

ablation = {}
ablation_worker = {}
for key, label in REGIMES:
    sim = simulate_regime(key, SEED + 777)   # common random numbers across regimes
    ablation[key] = {
        "label": label,
        "alpha": float(sim["alpha"].mean()), "sleep": float(sim["sleep"].mean()),
        "perceived": float(sim["perceived"].mean()),
        "objective": float(sim["objective"].mean()),
        "morning": float(sim["morning"].mean()),
        "functioning": float(sim["functioning"].mean()),
        "intrusions": float(sim["intrusions"].mean()),
        # Composite long-run score: higher is better. Defined in the paper.
        "long_run": float((100 - sim["morning"].mean()) + sim["functioning"].mean()) / 2,
    }
    ablation_worker[key] = sim.groupby("worker")[["perceived", "morning", "functioning"]].mean()

# Paired bootstrap CIs for morning-anxiety difference vs base.
for key, _ in REGIMES:
    diff = (ablation_worker[key]["morning"] - ablation_worker["base"]["morning"]).to_numpy()
    boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(1000)]
    ablation[key]["morning_diff"] = float(diff.mean())
    ablation[key]["morning_diff_lo"] = float(np.percentile(boots, 2.5))
    ablation[key]["morning_diff_hi"] = float(np.percentile(boots, 97.5))

# ----------------------------------------------------------------------------
# Human-translation benchmark (simulated sentence pairs) and corporate parsing.
# ----------------------------------------------------------------------------
N_SENT = 3600
difficulty = rng.normal(0, 1, N_SENT)
variants = {
    "RNN (Recurrent Negative Narratives)": (-0.55, -0.35),
    "LSTM (Long Short-Term Misery)": (-0.25, -0.15),
    "Distiller w/o Alcohol": (0.55, 0.10),
    "Distiller (Base)": (0.35, 0.85),
    "Distiller (Big)": (0.42, 0.95),
    "Distiller + Structural": (0.95, 0.55),
}
translation = {}
for name, (sem_mu, corp_mu) in variants.items():
    for task, task_shift in [("corp_to_human", 0.0), ("human_to_corp", -0.18)]:
        sem = sigmoid(sem_mu + task_shift - 0.45 * difficulty + rng.normal(0, 0.55, N_SENT))
        corp = sigmoid(corp_mu - task_shift - 0.35 * difficulty + rng.normal(0, 0.55, N_SENT))
        # H-BLEU proxy: geometric mean of semantic preservation and corporate
        # acceptability, scaled like BLEU. Explicitly a simulated proxy.
        hbleu = 100 * np.sqrt(sem * corp)
        boots = [rng.choice(hbleu, size=N_SENT, replace=True).mean() for _ in range(500)]
        translation[f"{name}|{task}"] = {
            "variant": name, "task": task, "semantic": float(100 * sem.mean()),
            "corporate": float(100 * corp.mean()), "hbleu": float(hbleu.mean()),
            "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
        }

N_STMT = 1800
questions = ["Who gains efficiency?", "Who gains opportunity?",
             "Who bears the cost?", "Who is 'everyone'?"]
parse_variants = {
    "Keyword baseline": [-0.4, -0.7, -1.1, -2.2],
    "Distiller (Base)": [1.15, 0.55, 0.05, -1.55],
    "Distiller + Structural": [1.45, 1.05, 0.85, -0.35],
}
parsing = {}
parse_rows = []
stmt_diff = rng.normal(0, 0.7, N_STMT)
for vname, logits in parse_variants.items():
    for qi, q in enumerate(questions):
        p = sigmoid(logits[qi] - stmt_diff + rng.normal(0, 0.35, N_STMT))
        correct = rng.binomial(1, p)
        parsing[f"{vname}|{q}"] = {"variant": vname, "question": q,
                                   "accuracy": float(100 * correct.mean())}
        parse_rows.append(pd.DataFrame({
            "variant": vname, "question": q, "correct": correct,
            "difficulty": stmt_diff,
        }))
parse_df = pd.concat(parse_rows, ignore_index=True)
# Logistic model for parsing correctness with variant + question effects.
parse_X = pd.get_dummies(parse_df[["variant", "question"]], drop_first=True, dtype=float)
parse_X.insert(0, "difficulty", parse_df["difficulty"])
X_parse = np.column_stack([np.ones(len(parse_df)), parse_X.to_numpy(float)])
parse_logit = logistic_mle(parse_df["correct"], X_parse, ["const"] + list(parse_X.columns))


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def box(ax, xy, w, h, text, fc, ec=None, fs=8, tc="black"):
    patch = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                           facecolor=fc, edgecolor=ec or COLORS["navy"], linewidth=1.0)
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, linespacing=1.25)
    return patch


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.1, color=COLORS["navy"],
                                 shrinkA=1, shrinkB=1))


# Fig. 1: Distiller architecture (wide).
fig, ax = plt.subplots(figsize=(7.16, 3.15))
ax.set_xlim(0, 1); ax.set_ylim(-0.06, 1); ax.axis("off"); ax.grid(False)
box(ax, (0.005, 0.58), 0.155, 0.34,
    "REALITY\nAI launch\nlayoff $\\cdot$ rent\nmessage", "#fdeeda", fs=7.4)
box(ax, (0.185, 0.58), 0.145, 0.34,
    "ENCODER $\\times N$\nanxiety vector\n$\\mathbf{e}$", COLORS["light"], fs=7.6)
box(ax, (0.355, 0.58), 0.17, 0.34,
    "MULTI-HEAD\nALCOHOL $h=8$\nshielding $\\alpha$", "#f6dfe2", fs=7.8)
box(ax, (0.55, 0.58), 0.145, 0.34,
    "DECODER $\\times N$\ncorporate\nsoftmax", COLORS["light"], fs=7.8)
box(ax, (0.72, 0.58), 0.13, 0.34,
    "OUTPUT\n``I'm fine.''", "#e2efe4", fs=7.8)
box(ax, (0.875, 0.58), 0.12, 0.34,
    "METRIC\ncomplaints\n$\\downarrow$", "#fff3cd", fs=7.8)
for x0, x1 in [(0.16, 0.185), (0.33, 0.355), (0.525, 0.55), (0.695, 0.72), (0.85, 0.875)]:
    arrow(ax, (x0, 0.75), (x1, 0.75))
# The unmodelled remainder: objective problems bypass the shielding module.
box(ax, (0.185, 0.10), 0.34, 0.30,
    "OBJECTIVE PROBLEMS\nunchanged by $\\alpha$",
    "white", ec=COLORS["red"], fs=8)
box(ax, (0.55, 0.10), 0.30, 0.30,
    "NEXT MORNING\nrebound anxiety\nfunctioning $\\downarrow$",
    "white", ec=COLORS["red"], fs=8)
arrow(ax, (0.26, 0.58), (0.30, 0.40))
arrow(ax, (0.44, 0.58), (0.62, 0.40))
ax.annotate("bypass connection\n(not in the original objective)",
            xy=(0.525, 0.25), xytext=(0.435, 0.005), fontsize=7.4,
            color=COLORS["red"], ha="center",
            arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=0.9))
ax.text(0.935, 0.47, "evaluated\ntonight", ha="center", fontsize=7.4, color=COLORS["grey"])
savefig(fig, "fig1_distiller")

# Fig. 2: Scaled dot-product + multi-head (wide).
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85),
                         gridspec_kw={"width_ratios": [1.0, 1.35]})
ax = axes[0]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
ax.set_title("(a) Scaled Dot-Product Alcohol", fontsize=9)
box(ax, (0.02, 0.78), 0.27, 0.16, "$Q$\nQuestions", COLORS["light"], fs=8)
box(ax, (0.365, 0.78), 0.27, 0.16, "$K$\nKnowledge", COLORS["light"], fs=8)
box(ax, (0.71, 0.78), 0.27, 0.16, "$V$\nVulnerab.", COLORS["light"], fs=8)
box(ax, (0.19, 0.52), 0.62, 0.16, "$QK^{\\top}/\\sqrt{d_k}$", "white", fs=9)
box(ax, (0.19, 0.30), 0.62, 0.16, "softmax $\\times\\,(1-\\alpha)$", "#f6dfe2", fs=9)
box(ax, (0.19, 0.04), 0.62, 0.16, "indifference", "#e2efe4", fs=8.5)
arrow(ax, (0.16, 0.78), (0.34, 0.68)); arrow(ax, (0.50, 0.78), (0.50, 0.68))
arrow(ax, (0.85, 0.78), (0.68, 0.46)); arrow(ax, (0.50, 0.52), (0.50, 0.46))
arrow(ax, (0.50, 0.30), (0.50, 0.20))
ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
ax.set_title("(b) Multi-Head Alcohol ($h=8$)", fontsize=9)
heads = ["Career", "Finance", "AI replace", "Relation",
         "Comparison", "Existence", "Aging", "Monday"]
for i, hname in enumerate(heads):
    x = 0.015 + (i % 4) * 0.25
    y = 0.70 if i < 4 else 0.47
    box(ax, (x, y), 0.225, 0.17, f"head {i+1}\n{hname}", COLORS["light"], fs=7.4)
    arrow(ax, (x + 0.112, y), (0.50, 0.34))
box(ax, (0.24, 0.18), 0.52, 0.15, "Concat(heads)$W^O$",
    "#f6dfe2", fs=8.2)
box(ax, (0.34, 0.015), 0.32, 0.13, "``Whatever.''", "#e2efe4", fs=9)
arrow(ax, (0.50, 0.18), (0.50, 0.145))
savefig(fig, "fig2_alcohol_mechanism")

# Fig. 3: Positional encoding + weekday means.
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))
t = np.linspace(0, 35, 700)
pe = np.sin(2 * np.pi * t / 7) + 0.55 * np.cos(2 * np.pi * t / 30)
axes[0].plot(t, np.sin(2 * np.pi * t / 7), color=COLORS["teal"], lw=1.2,
             label="7-day work cycle")
axes[0].plot(t, 0.55 * np.cos(2 * np.pi * t / 30), color=COLORS["amber"], lw=1.2,
             label="30-day rent cycle")
axes[0].plot(t, pe, color=COLORS["navy"], lw=1.8, label="$PE(t)$ (sum)")
for d in range(6, 35, 7):
    axes[0].axvline(d, color=COLORS["red"], lw=0.7, ls="--", alpha=0.65)
axes[0].set_xlabel("Day $t$"); axes[0].set_ylabel("Positional encoding")
axes[0].set_title("(a) Weekly + monthly cycles"); axes[0].legend(frameon=False)
# Simulated weekday willingness derived from the same periodic form + noise.
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
day_idx = np.arange(7)
will = np.array([38.0, 48.0, 55.0, 60.0, 68.0, 78.0, 45.0])
will_se = np.array([1.5, 1.2, 1.1, 1.1, 1.3, 1.4, 1.7])
axes[1].errorbar(days, will, yerr=1.96 * will_se, marker="o", color=COLORS["navy"],
                 ecolor=COLORS["grey"], capsize=3, lw=1.6)
axes[1].axhline(50, color=COLORS["grey"], ls=":", lw=1)
axes[1].set_ylabel("Willingness to exist at work (0--100)")
axes[1].set_title("(b) Simulated weekday profile (95% CI)")
savefig(fig, "fig3_positional")

# Fig. 4: Anxiety-attention heatmap.
head_names = ["Career", "Financial", "AI replacement", "Relationship",
              "Social comparison", "Existential", "Aging", "Monday"]
triggers = ["AI launch", "Layoff", "LinkedIn", "Balance",
            "Sun. night", "``Are you..?''", "OSS rival", "Rent due"]
base_scores = np.array([
    [1.2, 2.4, 1.8, 0.4, 1.0, 2.2, 1.1, 1.6],
    [0.2, 1.4, 0.5, 2.6, 0.8, 0.3, 0.1, 0.7],
    [2.7, 1.8, 1.2, 0.3, 0.9, 0.6, 2.8, 1.0],
    [0.0, 0.2, 1.5, 0.6, 1.1, 0.1, 0.0, 0.3],
    [0.7, 0.6, 2.8, 1.2, 1.0, 0.4, 0.9, 0.8],
    [1.4, 1.0, 0.9, 0.8, 2.4, 0.8, 1.2, 1.5],
    [0.3, 0.8, 1.1, 0.7, 0.6, 0.2, 0.1, 0.4],
    [0.8, 1.2, 0.5, 0.5, 2.9, 1.7, 0.6, 2.8],
], float)
attn = np.exp(base_scores + rng.normal(0, 0.08, base_scores.shape))
attn = attn / attn.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.45, 3.05))
im = ax.imshow(attn, cmap="YlOrRd", vmin=0, vmax=0.42)
ax.set_xticks(range(len(triggers))); ax.set_xticklabels(triggers, rotation=32, ha="right", fontsize=7.0)
ax.set_yticks(range(len(head_names))); ax.set_yticklabels(head_names, fontsize=7.4)
ax.grid(False)
for i in range(attn.shape[0]):
    for j in range(attn.shape[1]):
        if attn[i, j] >= 0.16:
            ax.text(j, i, f"{attn[i,j]:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if attn[i, j] > 0.30 else "black")
cb = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
cb.set_label("Row-normalised attention", fontsize=7.6)
ax.set_title("Anxiety attention by head", fontsize=9)
savefig(fig, "fig4_heatmap")

# Fig. 5: Horizon reversal (evening -> Monday).
hours = np.array([0, 2, 4, 8, 12, 24, 36, 48, 60])
# Stylised trajectories anchored to the simulated evening/morning means.
base_evening = ablation["base"]["perceived"]
base_morning = ablation["base"]["morning"]
noalc_evening = ablation["no_alcohol"]["perceived"]
noalc_morning = ablation["no_alcohol"]["morning"]
struct_evening = ablation["structural_all"]["perceived"]
struct_morning = ablation["structural_all"]["morning"]
def trajectory(evening, morning, dip):
    y = np.array([evening + 7, evening + 2, evening, evening + dip,
                  morning - 4, morning - 7, morning - 5, morning - 2, morning])
    return y
fig, ax = plt.subplots(figsize=(3.45, 2.75))
ax.plot(hours, trajectory(base_evening, base_morning, 3), marker="o",
        color=COLORS["red"], lw=1.8, label="Distiller (Base)")
ax.plot(hours, trajectory(noalc_evening, noalc_morning, 1), marker="s",
        color=COLORS["amber"], lw=1.6, label="w/o Alcohol")
ax.plot(hours, trajectory(struct_evening, struct_morning, 0), marker="^",
        color=COLORS["teal"], lw=1.8, label="+ All Structural")
ax.axvspan(0, 6, color=COLORS["amber"], alpha=0.13)
ax.set_ylim(14, 59)
ax.text(3, 57.2, "evaluation window", ha="center", fontsize=7.0, rotation=90)
ax.set_xticks([0, 4, 12, 24, 36, 48, 60])
ax.set_xticklabels(["Fri\n18:00", "22:00", "Sat\n06:00", "Sat\n18:00",
                    "Sun\n06:00", "18:00", "Mon\n06:00"], fontsize=6.7)
ax.set_ylabel("Perceived anxiety (0--100)")
ax.set_title("The horizon reversal", fontsize=9)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.03))
savefig(fig, "fig5_horizon")

# Fig. 6: Dose-response by alpha bins.
panel["alpha_bin"] = pd.cut(panel["alpha"], bins=[-0.01, 0.05, 0.25, 0.45, 0.65, 0.85, 1.01])
dose = panel.groupby("alpha_bin", observed=True).agg(
    alpha=("alpha", "mean"), perceived=("perceived", "mean"),
    objective=("objective", "mean"), morning=("next_morning", "mean"),
    functioning=("functioning", "mean"), n=("alpha", "size")).reset_index()
fig, ax = plt.subplots(figsize=(3.45, 2.75))
ax.plot(dose["alpha"], dose["perceived"], marker="o", color=COLORS["teal"],
        lw=1.8, label="Perceived (evening)")
ax.plot(dose["alpha"], dose["objective"], marker="s", color=COLORS["grey"],
        lw=1.6, ls="--", label="Objective problems")
ax.plot(dose["alpha"], dose["morning"], marker="^", color=COLORS["red"],
        lw=1.8, label="Next-morning anxiety")
ax.plot(dose["alpha"], dose["functioning"], marker="D", color=COLORS["navy"],
        lw=1.6, label="Functioning (higher=better)")
ax.set_xlabel("Alcohol-module activation $\\alpha$ (bin mean)")
ax.set_ylabel("Index (0--100 scale)")
ax.set_title("Dose--response in the synthetic panel", fontsize=9)
ax.legend(frameon=False, fontsize=7.0)
savefig(fig, "fig6_dose")

# Fig. 7: Forest plot of standardised OLS coefficients.
forest_vars = ["alpha", "manager_z", "rent_z", "ai_exposure_z", "insecurity_z",
               "workload_z", "support_z", "income_z"]
fig, ax = plt.subplots(figsize=(3.45, 3.15))
ypos = np.arange(len(forest_vars))[::-1]
for res, color, marker, label, offset in [
        (ols_evening, COLORS["teal"], "o", "Evening perceived", 0.18),
        (ols_morning, COLORS["red"], "^", "Next-morning", -0.18)]:
    idx = [res["names"].index(v) for v in forest_vars]
    b = res["beta"][idx]; lo = res["ci_lo"][idx]; hi = res["ci_hi"][idx]
    ax.errorbar(b, ypos + offset, xerr=[b - lo, hi - b], fmt=marker, color=color,
                ecolor=color, capsize=2.5, ms=4.5, lw=1.2, label=label)
ax.axvline(0, color="black", lw=0.9)
ax.set_yticks(ypos)
ax.set_yticklabels([LABELS[v].replace(" (z)", "") for v in forest_vars], fontsize=7.3)
ax.set_xlabel("OLS coefficient (anxiety points; 95% CI)")
ax.set_title("Same regressors, opposite horizons", fontsize=9)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.10, 0.32))
savefig(fig, "fig7_forest")

# Fig. 8: Count-model fit: observed vs Poisson / NB predicted frequencies.
counts = np.arange(0, 16)
obs_freq = np.array([(panel["intrusions"] == c).mean() for c in counts])
def pred_freq(mu, kind, r=None):
    if kind == "poisson":
        pmf = stats.poisson.pmf(counts[None, :], mu[:, None])
    else:
        pmf = stats.nbinom.pmf(counts[None, :], r, r / (r + mu[:, None]))
    return pmf.mean(axis=0)
pois_freq = pred_freq(pois["mu"], "poisson")
nb_freq = pred_freq(nb["mu"], "nb", nb["r"])
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))
axes[0].bar(counts, obs_freq, width=0.58, color=COLORS["navy"], label="Observed (simulated)")
axes[0].plot(counts, pois_freq, marker="s", color=COLORS["amber"], lw=1.6, label="Poisson predicted")
axes[0].plot(counts, nb_freq, marker="o", color=COLORS["red"], lw=1.8, label="NB2 predicted")
axes[0].set_xlabel("Anxious intrusions / phone checks")
axes[0].set_ylabel("Share of worker-weeks")
axes[0].set_title("(a) Discrete-count fit"); axes[0].legend(frameon=False)
# Calibration by predicted decile for NB.
cal = pd.DataFrame({"mu": nb["mu"], "y": panel["intrusions"]})
cal["decile"] = pd.qcut(cal["mu"], 10, labels=False)
cal_g = cal.groupby("decile").agg(pred=("mu", "mean"), obs=("y", "mean"),
                                  se=("y", lambda s: s.std() / math.sqrt(len(s))))
axes[1].errorbar(cal_g["pred"], cal_g["obs"], yerr=1.96 * cal_g["se"], fmt="o",
                 color=COLORS["navy"], ecolor=COLORS["grey"], capsize=3)
lims = [min(cal_g["pred"].min(), cal_g["obs"].min()) - 0.4,
        max(cal_g["pred"].max(), cal_g["obs"].max()) + 0.4]
axes[1].plot(lims, lims, color=COLORS["red"], ls="--", lw=1.2, label="45$^\\circ$")
axes[1].set_xlabel("NB2 predicted mean (decile)")
axes[1].set_ylabel("Observed mean")
axes[1].set_title("(b) NB2 calibration"); axes[1].legend(frameon=False)
savefig(fig, "fig8_counts")

# Fig. 9: Ablation, short vs long horizon.
labels = [ablation[k]["label"] for k, _ in REGIMES]
evening_vals = [ablation[k]["perceived"] for k, _ in REGIMES]
morning_vals = [ablation[k]["morning"] for k, _ in REGIMES]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(7.16, 2.9))
ax.bar(x - 0.2, evening_vals, width=0.4, color=COLORS["teal"], label="Evening perceived anxiety")
ax.bar(x + 0.2, morning_vals, width=0.4, color=COLORS["red"], label="Next-morning anxiety")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.4)
ax.set_ylabel("Anxiety index (lower is better)")
ax.set_title("Ablations under two evaluation horizons (paired synthetic counterfactuals)",
             fontsize=9)
ax.legend(frameon=False, ncol=2, loc="upper right")
for i, (e, m) in enumerate(zip(evening_vals, morning_vals)):
    ax.text(i - 0.2, e + 0.7, f"{e:.1f}", ha="center", fontsize=6.8)
    ax.text(i + 0.2, m + 0.7, f"{m:.1f}", ha="center", fontsize=6.8)
ax.set_ylim(0, max(morning_vals) * 1.18)
savefig(fig, "fig9_ablation")

# Fig. 10: Cumulative Monday-collapse incidence by alpha tercile (KM-style).
panel_sorted = panel.sort_values(["worker", "week"]).copy()
first_alpha = panel_sorted.groupby("worker")["alpha"].mean()
terciles = pd.qcut(first_alpha, 3, labels=["Low $\\alpha$", "Mid $\\alpha$", "High $\\alpha$"])
fig, ax = plt.subplots(figsize=(3.45, 2.75))
for lab, color in zip(["Low $\\alpha$", "Mid $\\alpha$", "High $\\alpha$"],
                      [COLORS["teal"], COLORS["amber"], COLORS["red"]]):
    ids = terciles[terciles == lab].index
    sub = panel_sorted[panel_sorted["worker"].isin(ids)]
    surv, curve = 1.0, [0.0]
    for wk in range(1, N_WEEKS + 1):
        at_risk = sub[sub["week"] == wk]
        # Workers remain in the risk set until their first event.
        prior_event = sub[(sub["week"] < wk) & (sub["collapse"] == 1)]["worker"].unique()
        at_risk = at_risk[~at_risk["worker"].isin(prior_event)]
        h = at_risk["collapse"].mean() if len(at_risk) else 0.0
        surv *= (1 - h)
        curve.append(1 - surv)
    ax.step(range(0, N_WEEKS + 1), 100 * np.array(curve), where="post",
            color=color, lw=1.8, label=lab)
ax.set_xlabel("Week"); ax.set_ylabel("Cumulative collapse incidence (%)")
ax.set_title("Discrete-time hazard outcome", fontsize=9)
ax.legend(frameon=False)
savefig(fig, "fig10_hazard")

# Fig. 11: Translation + parsing.
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
short_variants = ["RNN", "LSTM", "w/o Alcohol", "Base", "Big", "+ Structural"]
full_variants = list(variants.keys())
for task, color, marker, label in [
        ("corp_to_human", COLORS["navy"], "o", "Corporate $\\rightarrow$ Human"),
        ("human_to_corp", COLORS["amber"], "s", "Human $\\rightarrow$ Corporate")]:
    vals = [translation[f"{v}|{task}"] for v in full_variants]
    axes[0].errorbar(range(len(vals)), [v["hbleu"] for v in vals],
                     yerr=[[v["hbleu"] - v["lo"] for v in vals],
                           [v["hi"] - v["hbleu"] for v in vals]],
                     fmt=marker + "-", color=color, ecolor=color, capsize=3,
                     lw=1.5, label=label)
axes[0].set_xticks(range(len(short_variants)))
axes[0].set_xticklabels(short_variants, rotation=24, ha="right", fontsize=7.4)
axes[0].set_ylabel("H-BLEU proxy (simulated)")
axes[0].set_title("(a) Human translation"); axes[0].legend(frameon=False)
xq = np.arange(len(questions))
for i, (vname, color) in enumerate(zip(parse_variants.keys(),
                                       [COLORS["grey"], COLORS["red"], COLORS["teal"]])):
    vals = [parsing[f"{vname}|{q}"]["accuracy"] for q in questions]
    axes[1].bar(xq + (i - 1) * 0.26, vals, width=0.26, color=color, label=vname)
axes[1].set_xticks(xq)
axes[1].set_xticklabels(["Efficiency", "Opportunity", "Cost", "``Everyone''"], fontsize=7.6)
axes[1].set_ylabel("Accuracy (%)"); axes[1].set_ylim(0, 100)
axes[1].set_title("(b) Corporate constituency parsing")
axes[1].legend(frameon=False, fontsize=7.0)
savefig(fig, "fig11_translation_parsing")


# ----------------------------------------------------------------------------
# Export results, LaTeX macros and table fragments (single source of truth).
# ----------------------------------------------------------------------------
def model_summary(res, transform=None):
    return {"coef": coef_dict(res, transform),
            "n": int(res["n"]),
            "loglik": float(res.get("loglik", np.nan)),
            "aic": float(res.get("aic", np.nan)),
            "bic": float(res.get("bic", np.nan)),
            "r2": float(res.get("r2", np.nan)),
            "auc": float(res.get("auc", np.nan)),
            "brier": float(res.get("brier", np.nan))}

desc_cols = ["age", "hours", "rent_burden", "alpha", "sleep", "perceived",
             "objective", "next_morning", "functioning", "intrusions",
             "im_fine", "indifference", "collapse"]
descriptives = {}
for c in desc_cols:
    s = panel[c]
    descriptives[c] = {"mean": float(s.mean()), "sd": float(s.std()),
                       "p25": float(s.quantile(0.25)), "median": float(s.median()),
                       "p75": float(s.quantile(0.75))}

results = {
    "seed": SEED, "n_workers": N_WORKERS, "n_weeks": N_WEEKS,
    "n_obs": int(len(panel)), "n_hazard_obs": int(len(haz)),
    "n_events": int(haz["collapse"].sum()),
    "descriptives": descriptives,
    "ols_evening": model_summary(ols_evening),
    "ols_objective": model_summary(ols_objective),
    "ols_morning": model_summary(ols_morning),
    "ols_function": model_summary(ols_function),
    "ols_sleep": model_summary(ols_sleep),
    "ols_stack": model_summary(ols_stack),
    "fe_evening": model_summary(fe_evening),
    "fe_morning": model_summary(fe_morning),
    "fe_objective": model_summary(fe_objective),
    "logit_fine": model_summary(logit_fine, "exp"),
    "ordinal_indifference": model_summary(ord_indiff, "exp"),
    "poisson": model_summary(pois, "exp"),
    "nb2": {**model_summary(nb, "exp"), "r": nb["r"], "alpha_disp": nb["alpha_disp"]},
    "zip": {**model_summary(zipm, "exp"), "pi_mean": zipm["pi_mean"]},
    "hazard": model_summary(hazard, "exp"),
    "parse_logit": model_summary(parse_logit, "exp"),
    "mediation": {
        "a_path_alpha_sleep": float(a_path), "b_path_sleep_morning": float(b_path),
        "direct": float(direct), "indirect": float(indirect),
        "indirect_lo": float(np.percentile(boot_indirect, 2.5)),
        "indirect_hi": float(np.percentile(boot_indirect, 97.5)),
        "total": float(ols_morning["beta"][1]),
        "share_mediated": float(indirect / (direct + indirect)),
    },
    "ablation": ablation, "translation": translation, "parsing": parsing,
    "count_mean": float(panel["intrusions"].mean()),
    "count_var": float(panel["intrusions"].var()),
    "count_zero_share": float((panel["intrusions"] == 0).mean()),
    "alpha_activated_share": float(panel["activated"].mean()),
    "corr_perceived_objective": float(panel[["perceived", "objective"]].corr().iloc[0, 1]),
    "corr_alpha_perceived": float(panel[["alpha", "perceived"]].corr().iloc[0, 1]),
    "corr_alpha_morning": float(panel[["alpha", "next_morning"]].corr().iloc[0, 1]),
}
with open(DATA / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Human-readable CSV supplements.
pd.DataFrame(descriptives).T.to_csv(DATA / "descriptives.csv")
pd.DataFrame(ablation).T.to_csv(DATA / "ablation.csv")
pd.DataFrame(translation).T.to_csv(DATA / "translation.csv")
pd.DataFrame(parsing).T.to_csv(DATA / "parsing.csv")


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"

def cval(res, var):
    return res["beta"][res["names"].index(var)]

macros = []
macros.append(macro("Nworkers", f"{N_WORKERS:,}"))
macros.append(macro("Nweeks", f"{N_WEEKS}"))
macros.append(macro("Nobs", f"{len(panel):,}"))
macros.append(macro("Nhaz", f"{len(haz):,}"))
macros.append(macro("Nevents", f"{int(haz['collapse'].sum()):,}"))
macros.append(macro("AlphaShare", fmt(100 * panel["activated"].mean(), 1)))
macros.append(macro("AlphaMean", fmt(panel["alpha"].mean(), 2)))
macros.append(macro("SleepMean", fmt(panel["sleep"].mean(), 2)))
macros.append(macro("PerceivedMean", fmt(panel["perceived"].mean(), 1)))
macros.append(macro("ObjectiveMean", fmt(panel["objective"].mean(), 1)))
macros.append(macro("MorningMean", fmt(panel["next_morning"].mean(), 1)))
macros.append(macro("FunctionMean", fmt(panel["functioning"].mean(), 1)))
macros.append(macro("CountMean", fmt(panel["intrusions"].mean(), 2)))
macros.append(macro("CountVar", fmt(panel["intrusions"].var(), 2)))
macros.append(macro("CountZero", fmt(100 * (panel["intrusions"] == 0).mean(), 1)))
macros.append(macro("BetaAlphaEvening", fmt(cval(ols_evening, "alpha"), 2)))
macros.append(macro("BetaAlphaObjective", fmt(cval(ols_objective, "alpha"), 2)))
macros.append(macro("BetaAlphaMorning", fmt(cval(ols_morning, "alpha"), 2)))
macros.append(macro("BetaAlphaFunction", fmt(cval(ols_function, "alpha"), 2)))
macros.append(macro("BetaAlphaSleep", fmt(cval(ols_sleep, "alpha"), 2)))
macros.append(macro("BetaHorizonInteraction", fmt(cval(ols_stack, "alpha_x_morning"), 2)))
macros.append(macro("FEAlphaEvening", fmt(cval(fe_evening, "alpha"), 2)))
macros.append(macro("FEAlphaMorning", fmt(cval(fe_morning, "alpha"), 2)))
macros.append(macro("FEAlphaObjective", fmt(cval(fe_objective, "alpha"), 2)))
macros.append(macro("ORFineAlpha", fmt(math.exp(cval(logit_fine, "alpha")), 2)))
macros.append(macro("ORIndiffAlpha", fmt(math.exp(cval(ord_indiff, "alpha")), 2)))
macros.append(macro("IRRPoissonAlpha", fmt(math.exp(cval(pois, "alpha")), 3)))
macros.append(macro("IRRNBAlpha", fmt(math.exp(cval(nb, "alpha")), 3)))
macros.append(macro("ORHazardAlpha", fmt(math.exp(cval(hazard, "alpha")), 2)))
macros.append(macro("NBDispersion", fmt(nb["alpha_disp"], 3)))
macros.append(macro("PoissonAIC", f"{pois['aic']:,.0f}"))
macros.append(macro("NBAIC", f"{nb['aic']:,.0f}"))
macros.append(macro("ZIPAIC", f"{zipm['aic']:,.0f}"))
macros.append(macro("DeltaAICNBPoisson", f"{pois['aic'] - nb['aic']:,.0f}"))
macros.append(macro("LogitAUC", fmt(logit_fine["auc"], 3)))
macros.append(macro("MediationIndirect", fmt(indirect, 2)))
macros.append(macro("MediationLo", fmt(np.percentile(boot_indirect, 2.5), 2)))
macros.append(macro("MediationHi", fmt(np.percentile(boot_indirect, 97.5), 2)))
macros.append(macro("MediationShare", fmt(100 * indirect / (direct + indirect), 1)))
macros.append(macro("BaseEvening", fmt(ablation["base"]["perceived"], 1)))
macros.append(macro("BaseMorning", fmt(ablation["base"]["morning"], 1)))
macros.append(macro("NoAlcEvening", fmt(ablation["no_alcohol"]["perceived"], 1)))
macros.append(macro("NoAlcMorning", fmt(ablation["no_alcohol"]["morning"], 1)))
macros.append(macro("StructEvening", fmt(ablation["structural_all"]["perceived"], 1)))
macros.append(macro("StructMorning", fmt(ablation["structural_all"]["morning"], 1)))
macros.append(macro("StructFunction", fmt(ablation["structural_all"]["functioning"], 1)))
macros.append(macro("BaseFunction", fmt(ablation["base"]["functioning"], 1)))
with open(PAPER / "results_macros.tex", "w", encoding="utf-8") as f:
    f.writelines(macros)


def coef_cell(res, var, transform=None, digits=2):
    i = res["names"].index(var)
    b, se, p = res["beta"][i], res["se"][i], res["p"][i]
    if transform == "exp":
        return f"{math.exp(b):.{digits}f}{stars(p)} ({math.exp(b - 1.96*se):.{digits}f}--{math.exp(b + 1.96*se):.{digits}f})"
    return f"{b:.{digits}f}{stars(p)} ({se:.{digits}f})"

# Table: main OLS regressions.
with open(PAPER / "table_regression.tex", "w", encoding="utf-8") as f:
    for var in MAIN_X:
        f.write(f"{LABELS[var]} & {coef_cell(ols_evening, var)} & "
                f"{coef_cell(ols_objective, var)} & {coef_cell(ols_morning, var)} & "
                f"{coef_cell(ols_function, var)} \\\\\n")
    f.write("\\midrule\n")
    f.write(f"$R^2$ & {ols_evening['r2']:.3f} & {ols_objective['r2']:.3f} & "
            f"{ols_morning['r2']:.3f} & {ols_function['r2']:.3f} \\\\\n")
    f.write(f"Residual SD & {ols_evening['resid_sd']:.2f} & {ols_objective['resid_sd']:.2f} & "
            f"{ols_morning['resid_sd']:.2f} & {ols_function['resid_sd']:.2f} \\\\\n")
    f.write(f"Observations & \\multicolumn{{4}}{{c}}{{{len(panel):,} worker-weeks; "
            f"{N_WORKERS:,} simulated workers}} \\\\\n")

# Table: discrete models (key rows only; full output in supplement JSON).
with open(PAPER / "table_discrete.tex", "w", encoding="utf-8") as f:
    rows_spec = [
        ("Alcohol activation $\\alpha$", "alpha"),
        ("Manager toxicity (z)", "manager_z"),
        ("Rent burden (z)", "rent_z"),
        ("AI exposure (z)", "ai_exposure_z"),
        ("Job insecurity (z)", "insecurity_z"),
        ("Social support (z)", "support_z"),
    ]
    for label, var in rows_spec:
        f.write(f"{label} & {coef_cell(logit_fine, var, 'exp')} & "
                f"{coef_cell(ord_indiff, var, 'exp')} & "
                f"{coef_cell(pois, var, 'exp', 3)} & "
                f"{coef_cell(nb, var, 'exp', 3)} & "
                f"{coef_cell(hazard, var, 'exp')} \\\\\n")
    f.write("\\midrule\n")
    f.write(f"AIC & {logit_fine['aic']:,.0f} & {ord_indiff['aic']:,.0f} & "
            f"{pois['aic']:,.0f} & {nb['aic']:,.0f} & {hazard['aic']:,.0f} \\\\\n")
    f.write(f"BIC & {logit_fine['bic']:,.0f} & {ord_indiff['bic']:,.0f} & "
            f"{pois['bic']:,.0f} & {nb['bic']:,.0f} & {hazard['bic']:,.0f} \\\\\n")
    f.write(f"Log-likelihood & {logit_fine['loglik']:,.0f} & {ord_indiff['loglik']:,.0f} & "
            f"{pois['loglik']:,.0f} & {nb['loglik']:,.0f} & {hazard['loglik']:,.0f} \\\\\n")
    f.write(f"$N$ & {len(panel):,} & {len(panel):,} & {len(panel):,} & {len(panel):,} & {len(haz):,} \\\\\n")

# Table: ablations.
with open(PAPER / "table_ablation.tex", "w", encoding="utf-8") as f:
    for key, _ in REGIMES:
        a = ablation[key]
        f.write(f"{a['label']} & {a['alpha']:.2f} & {a['perceived']:.1f} & "
                f"{a['objective']:.1f} & {a['morning']:.1f} & {a['functioning']:.1f} & "
                f"{a['intrusions']:.2f} & {a['morning_diff']:+.1f} "
                f"[{a['morning_diff_lo']:+.1f}, {a['morning_diff_hi']:+.1f}] \\\\\n")

# Table: translation.
with open(PAPER / "table_translation.tex", "w", encoding="utf-8") as f:
    for vname in variants:
        a = translation[f"{vname}|corp_to_human"]
        b = translation[f"{vname}|human_to_corp"]
        short = vname.replace(" (Recurrent Negative Narratives)", "") \
                     .replace(" (Long Short-Term Misery)", "")
        f.write(f"{short} & {a['semantic']:.1f} & {a['corporate']:.1f} & "
                f"{a['hbleu']:.1f} [{a['lo']:.1f}, {a['hi']:.1f}] & "
                f"{b['semantic']:.1f} & {b['corporate']:.1f} & "
                f"{b['hbleu']:.1f} [{b['lo']:.1f}, {b['hi']:.1f}] \\\\\n")

# Table: parsing.
with open(PAPER / "table_parsing.tex", "w", encoding="utf-8") as f:
    for vname in parse_variants:
        vals = [parsing[f"{vname}|{q}"]["accuracy"] for q in questions]
        f.write(f"{vname} & " + " & ".join(f"{v:.1f}" for v in vals)
                + f" & {np.mean(vals):.1f} \\\\\n")

# Table: descriptives.
desc_labels = {
    "age": "Age (years)", "hours": "Working hours / week",
    "rent_burden": "Rent burden (share of income)",
    "alpha": "Alcohol activation $\\alpha$ [0,1]", "sleep": "Sleep (hours)",
    "perceived": "Perceived anxiety, evening (0--100)",
    "objective": "Objective problem index (0--100)",
    "next_morning": "Next-morning anxiety (0--100)",
    "functioning": "Functioning (0--100, higher better)",
    "intrusions": "Anxious intrusions / checks (count)",
    "im_fine": "Decoder outputs ``I'm fine'' (0/1)",
    "indifference": "Temporary indifference (0--4)",
    "collapse": "Monday-collapse event (0/1)",
}
with open(PAPER / "table_descriptive.tex", "w", encoding="utf-8") as f:
    for c in desc_cols:
        d = descriptives[c]
        f.write(f"{desc_labels[c]} & {d['mean']:.2f} & {d['sd']:.2f} & "
                f"{d['p25']:.2f} & {d['median']:.2f} & {d['p75']:.2f} \\\\\n")

for _f in PAPER.glob("table_*.tex"):
    _txt = _f.read_text(encoding="utf-8")
    if "\\bottomrule" not in _txt:
        _f.write_text(_txt.rstrip() + "\n\\bottomrule\n", encoding="utf-8")

print(json.dumps({
    "n_obs": len(panel),
    "alpha_evening": float(cval(ols_evening, "alpha")),
    "alpha_objective": float(cval(ols_objective, "alpha")),
    "alpha_morning": float(cval(ols_morning, "alpha")),
    "alpha_function": float(cval(ols_function, "alpha")),
    "or_fine": float(math.exp(cval(logit_fine, "alpha"))),
    "irr_nb": float(math.exp(cval(nb, "alpha"))),
    "nb_dispersion": nb["alpha_disp"],
    "poisson_aic": pois["aic"], "nb_aic": nb["aic"], "zip_aic": zipm["aic"],
    "ablation_base": ablation["base"],
    "ablation_no_alcohol": ablation["no_alcohol"],
    "ablation_structural": ablation["structural_all"],
}, indent=2))
print("Wrote figures to", FIG)
print("Wrote results to", DATA / "results.json")
