"""Small hypervolume helpers for a toy illustration on synthetic data.

Inspired by Wang et al., MOBO-CAPS: Multi-Objective Bayesian Optimization with
Cardinality-Aware Pareto Selection (arXiv:2611.19999).

Everything here is a toy. Both objectives are maximized and the reference
point is (0, 0). The fronts are simple analytic curves f1^a + f2^a = 1.
Standard library only (no numpy), so the demo runs on a bare Python 3.
"""

import itertools
import math


def front_points(thetas, a):
    """Return points (f1, f2) on the toy front f1^a + f2^a = 1 at angles thetas (radians).

    Angle 0 gives (1, 0) and angle pi/2 gives (0, 1). Each point is the place
    where the ray from the origin at that angle meets the front.
    """
    pts = []
    for t in thetas:
        c = max(math.cos(t), 0.0)
        s = max(math.sin(t), 0.0)
        r = (c ** a + s ** a) ** (-1.0 / a)
        pts.append((r * c, r * s))
    return pts


def van_der_corput(n, base=2):
    """First n terms of the van der Corput sequence in [0, 1).

    This is a nested, evenly spreading sequence. Taking the first k terms for
    any k gives a fairly even cover of [0, 1).
    """
    out = []
    for k in range(1, n + 1):
        x, denom, q = 0.0, 1.0, k
        while q > 0:
            denom *= base
            q, rem = divmod(q, base)
            x += rem / denom
        out.append(x)
    return out


def hypervolume(P):
    """Hypervolume of a 2-D point set (maximization, reference point (0, 0)).

    Simple sweep over points sorted by objective 1, largest first. Each new
    height level adds a horizontal slab whose width is the current f1.
    """
    hv, top = 0.0, 0.0
    for x, y in sorted(P, key=lambda p: -p[0]):
        if y > top:
            hv += x * (y - top)
            top = y
    return hv


def _next_layer(prev, x, y, k):
    """One layer of the subset dynamic program (subsets of size k).

    cur[i] = x[i]*y[i] + max_{p < i} (prev[p] - x[p]*y[i]), for i >= k-1, p >= k-2.
    With x ascending and y descending the gain (prev[p] - x[p]*y[i]) satisfies
    the quadrangle inequality, so the best p is non-decreasing in i. That
    allows an exact divide-and-conquer search in O(n log n) per layer.
    """
    n = len(x)
    cur = [-math.inf] * n
    arg = [-1] * n
    stack = [(k - 1, n - 1, k - 2, n - 2)]
    while stack:
        il, ir, pl, pr = stack.pop()
        if il > ir:
            continue
        mid = (il + ir) // 2
        ym = y[mid]
        hi = min(pr, mid - 1)
        bv, bp = -math.inf, pl
        for p in range(pl, hi + 1):
            v = prev[p] - x[p] * ym
            if v > bv:
                bv, bp = v, p
        cur[mid] = bv + x[mid] * ym
        arg[mid] = bp
        stack.append((il, mid - 1, pl, bp))
        stack.append((mid + 1, ir, bp, pr))
    return cur, arg


def best_subset(P, M):
    """Exact maximum-hypervolume subset of size M for mutually non-dominated 2-D points.

    With points sorted by f1 ascending (so f2 descending), the hypervolume of a
    chosen subset i1 < i2 < ... < iM is the sum of (f1[ij] - f1[ij-1]) * f2[ij],
    with f1 of the empty predecessor equal to 0. A layered dynamic program over
    that sum gives the exact optimum.

    Returns (list of indices into P, hypervolume value).
    """
    n = len(P)
    if M >= n:
        return list(range(n)), hypervolume(P)
    order = sorted(range(n), key=lambda i: (P[i][0], -P[i][1]))
    x = [P[i][0] for i in order]
    y = [P[i][1] for i in order]
    best = [xi * yi for xi, yi in zip(x, y)]  # best value with one point, ending at i
    back = []
    for k in range(2, M + 1):
        best, arg = _next_layer(best, x, y, k)
        back.append(arg)
    i = max(range(M - 1, n), key=best.__getitem__)
    value = best[i]
    idx = [i]
    for arg in reversed(back):
        i = arg[i]
        idx.append(i)
    return [order[j] for j in reversed(idx)], value


def best_subset_bruteforce(P, M):
    """Brute-force check of best_subset for small inputs (tries every M-subset)."""
    best_idx, best_hv = None, -1.0
    for combo in itertools.combinations(range(len(P)), M):
        hv = hypervolume([P[i] for i in combo])
        if hv > best_hv:
            best_idx, best_hv = combo, hv
    return list(best_idx), best_hv
