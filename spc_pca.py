"""SPC and PCA monitoring of the Tennessee Eastman process."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

NAMES = [f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)]
ONSET, ALPHA = 160, 0.99   # faults start after sample 160 in the test files

def load(name):
    x = np.loadtxt(f"data/{name}.dat")
    return x.T if x.shape[0] == 52 else x

def imr_limits(x):
    sigma = np.abs(np.diff(x, axis=0)).mean(axis=0) / 1.128
    m = x.mean(axis=0)
    return m - 3 * sigma, m + 3 * sigma

def fit_pca(x, variance=0.85):
    mean, sd = x.mean(0), x.std(0, ddof=1)
    z = (x - mean) / sd
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    lam = s**2 / (len(x) - 1)
    k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), variance) + 1)
    n = len(x)
    t2_lim = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(ALPHA, k, n - k)
    th1, th2, th3 = (np.sum(lam[k:]**i) for i in (1, 2, 3))
    h = 1 - 2 * th1 * th3 / (3 * th2**2)
    c = stats.norm.ppf(ALPHA)
    q_lim = th1 * (c * np.sqrt(2 * th2 * h**2) / th1 + 1 + th2 * h * (h - 1) / th1**2) ** (1 / h)
    return dict(mean=mean, sd=sd, p=vt[:k].T, lam=lam[:k], k=k, t2_lim=t2_lim, q_lim=q_lim)

def monitor(m, x):
    z = (x - m["mean"]) / m["sd"]
    t = z @ m["p"]
    resid = z - t @ m["p"].T
    return (t**2 / m["lam"]).sum(1), (resid**2).sum(1), resid

def delay(alarm, run=3):
    for i in range(ONSET, len(alarm) - run + 1):
        if alarm[i:i + run].all():
            return i + run - ONSET
    return None

if __name__ == "__main__":
    train, normal = load("d00"), load("d00_te")
    model = fit_pca(train)
    lo, hi = imr_limits(train)
    t2, q, _ = monitor(model, normal)
    theory = ((t2 > model["t2_lim"]) | (q > model["q_lim"])).mean()
    # Recalibrate limits on the first half of normal data; measure false alarms on the unseen half.
    half = len(normal) // 2
    model["t2_lim"] = np.quantile(t2[:half], 0.995)
    model["q_lim"] = np.quantile(q[:half], 0.995)
    out = lambda x: ((x < lo) | (x > hi))
    summary = {"components": model["k"],
               "false_alarm_theoretical_limits_%": 100 * theory,
               "false_alarm_calibrated_limits_%": 100 * ((t2[half:] > model["t2_lim"]) | (q[half:] > model["q_lim"])).mean(),
               "any_of_52_ichart_false_alarm_%": 100 * out(normal).any(1).mean()}
    rows = []
    for f in range(1, 22):
        x = load(f"d{f:02d}_te")
        t2, q, _ = monitor(model, x)
        a_t2, a_q = t2 > model["t2_lim"], q > model["q_lim"]
        rows.append({"fault": f, "T2_detect_%": 100 * a_t2[ONSET:].mean(),
                     "Q_detect_%": 100 * a_q[ONSET:].mean(),
                     "either_detect_%": 100 * (a_t2 | a_q)[ONSET:].mean(),
                     "delay_samples": delay(a_t2 | a_q)})
    res = pd.DataFrame(rows).round(1)
    res.to_csv("results/detection.csv", index=False)
    pd.Series(summary).round(1).to_csv("results/summary.csv", header=False)
    print(pd.Series(summary).round(1)); print(res.to_string(index=False))

    # I chart: reactor temperature and pressure, normal then fault 4
    x = load("d04_te")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for a, i, label in zip(ax, (8, 6), ("Reactor temperature (XMEAS9)", "Reactor pressure (XMEAS7)")):
        a.plot(x[:, i], color="#0072B2", lw=.8); a.set_title(label)
        for v, ls in ((lo[i], "--"), (hi[i], "--"), (train[:, i].mean(), "-")):
            a.axhline(v, color="#444", ls=ls, lw=1)
        bad = np.where((x[:, i] < lo[i]) | (x[:, i] > hi[i]))[0]
        a.plot(bad, x[bad, i], "x", color="#D55E00", ms=4)
        a.axvline(ONSET, color="black", ls=":")
    fig.tight_layout(); fig.savefig("figures/i_charts_fault4.png", dpi=120)

    # PCA charts for faults 1, 4 and 5
    fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for row, f in zip(ax, (1, 4, 5)):
        t2, q, _ = monitor(model, load(f"d{f:02d}_te"))
        for a, v, lim, n in ((row[0], t2, model["t2_lim"], "T²"), (row[1], q, model["q_lim"], "Q")):
            a.semilogy(v, color="#0072B2", lw=.8); a.axhline(lim, color="#D55E00", ls="--")
            a.axvline(ONSET, color="black", ls=":"); a.set_title(f"Fault {f}: {n}")
    fig.tight_layout(); fig.savefig("figures/pca_charts.png", dpi=120)

    # Which variables drive Q just after fault 4 starts
    resid = monitor(model, load("d04_te"))[2]
    contrib = (resid[ONSET:ONSET + 50]**2).mean(0)
    top = np.argsort(contrib)[::-1][:8]
    plt.figure(figsize=(8, 4)); plt.bar([NAMES[i] for i in top], contrib[top], color="#0072B2")
    plt.title("Fault 4: largest contributions to Q"); plt.xticks(rotation=45)
    plt.tight_layout(); plt.savefig("figures/contributions_fault4.png", dpi=120)
    print("top contributors", [NAMES[i] for i in top[:3]], contrib[top[:3]].round(1))
