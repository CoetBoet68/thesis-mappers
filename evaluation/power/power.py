"""Prospective paired exact sign-test power. Distinct question forms are the units."""
from __future__ import annotations

import csv
from math import isclose, exp, lgamma
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
GRID = np.arange(12, 2401, 12)  # balanced across 3 styles and 4 blocks
TARGET = 0.8


def win_probabilities(delta, rho, k=8, discordance=0.30):
    """Enumerate the Dirichlet-multinomial count outcomes in one form."""
    if not (0 <= rho < 1 and abs(delta) < discordance < 1 and k >= 1):
        raise ValueError("Invalid design parameters")
    probs = ((discordance + delta) / 2, (discordance - delta) / 2, 1 - discordance)
    totals = [0.0, 0.0, 0.0]  # win, loss, same number correct
    for g in range(k + 1):
        for l in range(k - g + 1):
            counts = (g, l, k - g - l)
            logmass = lgamma(k + 1) - sum(lgamma(x + 1) for x in counts)
            if rho:
                concentration = (1 - rho) / rho
                logmass += lgamma(concentration) - lgamma(concentration + k)
                for n, p in zip(counts, probs):
                    logmass += lgamma(concentration * p + n) - lgamma(concentration * p)
                mass = exp(logmass)
            else:
                mass = exp(logmass) * np.prod([p ** n for p, n in zip(probs, counts)])
            totals[0 if g > l else 1 if l > g else 2] += mass
    if not isclose(sum(totals), 1.0, abs_tol=1e-10):
        raise ArithmeticError("Distribution not normalised")
    return totals


def rejection_chances(m, q, alpha):
    """Conditional rejection probability with m informative forms and win rate q."""
    cut = binom.ppf(alpha / 2, m, .5)
    cut -= binom.cdf(cut, m, .5) > alpha / 2 + 1e-14
    return binom.cdf(cut, m, q) + binom.sf(m - cut - 1, m, q)


def power_curve(delta, rho, alpha, grid=GRID, k=8, discordance=.30):
    win, loss, tie = win_probabilities(delta, rho, k, discordance)
    m = np.arange(max(grid) + 1)
    rejection = rejection_chances(m, win / (win + loss), alpha)
    distribution = binom.pmf(m[None, :], np.asarray(grid)[:, None], 1 - tie)
    return distribution @ rejection


def table():
    for alpha in (.05, .05 / 9):
        for rho in (0., .25, .6):
            for discordance, d in ((.30, 0.), (.30, .05), (.30, .10), (.30, .15),
                                   (.10, 0.), (.10, .02), (.10, .05)):
                power = power_curve(d, rho, alpha, discordance=discordance)
                above = GRID[power >= TARGET]
                first = int(above[0]) if len(above) else ""
                if d == 0 and max(power) > alpha + 1e-10:
                    raise ArithmeticError("Test larger than nominal size")
                for f, p in zip(GRID, power):
                    yield dict(alpha=alpha, discordance=discordance, rho=rho, delta=d,
                               variants=8, forms=int(f), requests=int(f) * 8,
                               power=round(float(p), 9), first_grid_80=first)


def check():
    from scipy.stats import binomtest
    for q in (.5, .61, .85):
        for m in (0, 1, 5, 6, 8, 12, 24, 42):
            prob = sum(binom.pmf(a, m, q) for a in range(m + 1)
                       if m and binomtest(a, m).pvalue <= .05)
            assert isclose(prob, rejection_chances(np.array([m]), q, .05)[0], abs_tol=1e-12)
    for rho in (0., .25, .60):
        assert np.allclose(win_probabilities(.10, rho, k=1), [.20, .10, .70])
        assert np.allclose(power_curve(.1, rho, .05, [12, 48, 96]),
                           power_curve(-.1, rho, .05, [12, 48, 96]))


if __name__ == "__main__":
    import sys
    check()
    data = list(table())
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
