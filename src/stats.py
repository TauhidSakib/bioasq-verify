"""Bootstrap confidence intervals over questions (percentile method)."""
from __future__ import annotations

import numpy as np

N_BOOT = 2000


def boot_ci(values, n_boot: int = N_BOOT, seed: int = 13, stat=np.mean) -> dict:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bs = stat(v[idx], axis=1)
    return {"mean": float(stat(v)), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "n": int(len(v))}


def paired_boot(a, b, n_boot: int = N_BOOT, seed: int = 13) -> dict:
    """CI of mean(a - b) on the same questions; 'significant' if the CI excludes 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = boot_ci(a - b, n_boot, seed)
    d["significant"] = bool(d["lo"] > 0 or d["hi"] < 0)
    d["p_le_0"] = float(np.mean(np.random.default_rng(seed).choice(a - b, (n_boot, len(a))).mean(1) <= 0))
    return d


def boot_macro_f1(preds, golds, f1_fn, n_boot: int = N_BOOT, seed: int = 13) -> dict:
    preds, golds = list(preds), list(golds)
    rng = np.random.default_rng(seed)
    n = len(preds)
    bs = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        bs.append(f1_fn([preds[i] for i in ix], [golds[i] for i in ix]))
    return {"mean": float(f1_fn(preds, golds)), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": n}
