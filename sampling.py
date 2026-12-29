import numpy as np


def extra(n):
    return sorted(
        np.random.default_rng(2718)
        .choice(np.setdiff1d(np.arange(n), testframes(n)), 24, replace=False)
        .tolist()
    )


def testframes(n):
    return [int(n * (i + 0.5) / 40) for i in range(40)]
