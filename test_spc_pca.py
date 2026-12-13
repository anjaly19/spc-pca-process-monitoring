import numpy as np
from spc_pca import fit_pca, monitor, imr_limits

def data(seed, n=2000):
    r = np.random.default_rng(seed)
    base = r.normal(size=(n, 2))
    return base @ r.normal(size=(2, 6)) + 0.1 * r.normal(size=(n, 6))

def test_imr_limits_surround_the_mean():
    x = data(1); lo, hi = imr_limits(x)
    assert (lo < x.mean(0)).all() and (hi > x.mean(0)).all()

def test_false_alarms_near_one_percent_on_training_data():
    x = data(2); m = fit_pca(x); t2, q, _ = monitor(m, x)
    assert (t2 > m["t2_lim"]).mean() < 0.03 and (q > m["q_lim"]).mean() < 0.03

def test_broken_correlation_raises_q():
    x = data(3); m = fit_pca(x); bad = x.copy(); bad[:, 0] += 5 * x[:, 0].std()
    assert monitor(m, bad)[1].mean() > 10 * monitor(m, x)[1].mean()
