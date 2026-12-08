"""Toy illustration on synthetic data. How many front-covering evaluations does
it take before the best M-point subset is close to the best M-point set?

Inspired by Wang et al., MOBO-CAPS: Multi-Objective Bayesian Optimization with
Cardinality-Aware Pareto Selection (arXiv:2611.19999).

Setup (all choices are this toy's own):
* Two maximized objectives, reference point (0, 0), analytic fronts
  f1^a + f2^a = 1 with a in {2, 1, 0.5}.
* No surrogate model and no noise. Every evaluation lands exactly on the
  front. This isolates the selection step and is a best case for the
  explore-then-select route.
* Two exploration orders, both nested (evaluation n+1 adds one point).
  An even order (van der Corput in angle) and random angles (30 seeds).
* After n evaluations we take the exact best M-subset (2-D dynamic program)
  and divide its hypervolume by the best M-set on a dense grid of the front.

Standard library only (no numpy or matplotlib needed). The figure is written
by a small built-in PNG writer (src/png_plot.py).

Run with: python3 src/run_demo.py   (writes results/ next to src/)
"""

import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hv_tools import (best_subset, best_subset_bruteforce, front_points,  # noqa: E402
                      hypervolume, van_der_corput)
from png_plot import Axes, Canvas  # noqa: E402

ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")

SHAPES = {"bulging": 2.0, "linear": 1.0, "dented": 0.5}
PRIMARY = "bulging"
M_LIST = [3, 5, 8]
N_MAX = 100          # largest number of evaluations considered
N_SEEDS = 30         # seeds for the random exploration order
SEED0 = 2026
DENSE = 1500         # dense grid size used as the stand-in for the true front
TARGET = 0.99        # ratio counted as close enough
FIG_M, FIG_N = 5, 20  # left panel: best 5 out of the first 20 even evaluations

BLACK, MID, LIGHT = 0, 90, 150  # gray levels for the figure


def linspace(lo, hi, num):
    return [lo + (hi - lo) * i / (num - 1) for i in range(num)]


def self_check():
    """Compare the dynamic program against brute force on small random front sets."""
    rng = random.Random(7)
    for a in SHAPES.values():
        P = front_points([rng.uniform(0.0, math.pi / 2) for _ in range(12)], a)
        for M in range(1, 6):
            idx, v = best_subset(P, M)
            _, w = best_subset_bruteforce(P, M)
            assert len(idx) == M and abs(v - w) < 1e-12, (a, M, v, w)
            assert abs(hypervolume([P[i] for i in idx]) - v) < 1e-12


def optimal_set(a, M):
    """Best M-point set on a dense grid of the front (stand-in for the true optimum)."""
    P = front_points(linspace(0.0, math.pi / 2, DENSE), a)
    idx, hv = best_subset(P, M)
    # Sanity check: the dynamic program value matches a direct hypervolume sweep.
    assert abs(hypervolume([P[i] for i in idx]) - hv) < 1e-9
    return [P[i] for i in idx], hv


def ratio_curve(points_seq, M, hv_opt, ns):
    """Ratio of best-M-of-first-n hypervolume to the dense optimum, for each n in ns."""
    return [best_subset(points_seq[:n], M)[1] / hv_opt for n in ns]


def first_reach(ns, ratios, target=TARGET):
    """First n whose ratio reaches the target, or -1 if it never does within N_MAX."""
    for n, r in zip(ns, ratios):
        if r >= target:
            return int(n)
    return -1


def nice_ticks(lo, hi):
    span = hi - lo
    step = 0.25
    for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25):
        if span / s <= 8:
            step = s
            break
    start = math.ceil(lo / step - 1e-9) * step
    vals, k = [], 0
    while start + k * step <= hi + 1e-9:
        vals.append(round(start + k * step, 6))
        k += 1
    return vals


def draw_figure(path, a, even_pts, opt_pts, curves_even, curves_rand):
    cv = Canvas(1440, 690)
    cv.text_centered(720, 12, "Synthetic data, toy illustration: "
                     "picking M points after covering the front")

    # Left panel: the front, first FIG_N even evaluations, best FIG_M of them, dense optimum.
    ax1 = Axes(cv, (100, 80, 620, 600), (0.0, 1.05), (0.0, 1.05))
    dense = front_points(linspace(0.0, math.pi / 2, 400), a)
    ax1.plot(dense, LIGHT, width=2)
    first = even_pts[:FIG_N]
    ax1.markers(first, "x", MID)
    idx, _ = best_subset(first, FIG_M)
    ax1.markers([first[i] for i in idx], "o", BLACK)
    ax1.markers(opt_pts, "s", BLACK)
    ax1.frame()
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    ax1.xticks(ticks, [f"{v:g}" for v in ticks])
    ax1.yticks(ticks, [f"{v:g}" for v in ticks])
    ax1.xlabel("objective 1 (maximize)")
    ax1.ylabel("objective 2 (maximize)")
    ax1.title(f"{PRIMARY} front (a={a:g}), M={FIG_M}")
    ax1.legend([("line", LIGHT, None, "toy front"),
                ("x", MID, None, f"first {FIG_N} even evals"),
                ("o", BLACK, None, f"best {FIG_M} of those {FIG_N}"),
                ("s", BLACK, None, f"best {FIG_M} on whole front")], "lower left")

    # Right panel: ratio versus n (log x), even order in black, random mean in gray.
    lo = min(min(min(curves_even[M][1]), min(curves_rand[M][1])) for M in M_LIST)
    ylim = (max(0.0, lo - 0.02), 1.005)
    ax2 = Axes(cv, (800, 80, 1400, 600), (2.6, 115.0), ylim, logx=True)
    ax2.hline(TARGET, 80, 1)
    dashes = {3: None, 5: (12, 7), 8: (3, 6)}
    entries = []
    for M in M_LIST:
        ns, r = curves_rand[M]
        ax2.plot(list(zip(ns, r)), LIGHT, 3, dashes[M])
        ns, r = curves_even[M]
        ax2.plot(list(zip(ns, r)), BLACK, 3, dashes[M])
        entries.append(("line", BLACK, dashes[M], f"even, M={M}"))
        entries.append(("line", LIGHT, dashes[M], f"random mean, M={M}"))
    ax2.frame()
    xt = [3, 5, 10, 20, 50, 100]
    ax2.xticks(xt, [str(v) for v in xt])
    yt = nice_ticks(*ylim)
    ax2.yticks(yt, [f"{v:.2f}" for v in yt])
    ax2.xlabel("evaluations covering the front (n, log)")
    ax2.ylabel("HV(best M of n) / HV(best M on front)")
    ax2.title(f"Ratio vs n (line at {TARGET})")
    ax2.legend(entries, "lower right")

    cv.save(path)


def main():
    t0 = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    self_check()
    all_n = list(range(1, N_MAX + 1))

    # Synthetic exploration orders, fixed by construction or by seed.
    even_theta = [u * math.pi / 2 for u in van_der_corput(N_MAX)]
    rand_thetas = []
    for s in range(N_SEEDS):
        rng = random.Random(SEED0 + s)
        rand_thetas.append([rng.uniform(0.0, math.pi / 2) for _ in range(N_MAX)])

    # Main shape: every M, both orders.
    a = SHAPES[PRIMARY]
    even_pts = front_points(even_theta, a)
    rand_pts = [front_points(th, a) for th in rand_thetas]
    curves_even, curves_rand, opt_sets = {}, {}, {}
    for M in M_LIST:
        opt_pts, hv_opt = optimal_set(a, M)
        opt_sets[M] = opt_pts
        ns = [n for n in all_n if n >= M]
        curves_even[M] = (ns, ratio_curve(even_pts, M, hv_opt, ns))
        per_seed = [ratio_curve(p, M, hv_opt, ns) for p in rand_pts]
        curves_rand[M] = (ns, [sum(col) / N_SEEDS for col in zip(*per_seed)])

    # Other shapes: M = 5, even order only (a small sensitivity check on shape).
    other_n99 = {}
    for name in ("linear", "dented"):
        b = SHAPES[name]
        _, hv_opt = optimal_set(b, 5)
        ns = [n for n in all_n if n >= 5]
        other_n99[name] = first_reach(ns, ratio_curve(front_points(even_theta, b), 5, hv_opt, ns))

    # Collect a flat results object (12 keys).
    res = {}
    for M in M_LIST:
        res[f"n99_even_M{M}"] = first_reach(*curves_even[M])
    for M in M_LIST:
        res[f"n99_rand_M{M}"] = first_reach(*curves_rand[M])
    res["r_even_n5_M5"] = round(float(curves_even[5][1][0]), 4)
    res["r_rand_n5_M5"] = round(float(curves_rand[5][1][0]), 4)
    res["n99_even_M5_linear"] = other_n99["linear"]
    res["n99_even_M5_dented"] = other_n99["dented"]
    res["n_seeds"] = N_SEEDS
    res["target"] = TARGET
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    # Plain-text summary.
    print("Toy illustration on synthetic data (no model, no noise, exact front points).")
    print(f"Main front: {PRIMARY} (a={a}). Target ratio {TARGET}. -1 means not reached by n={N_MAX}.")
    for M in M_LIST:
        print(f"  M={M}: first n reaching target, even order {res[f'n99_even_M{M}']}, "
              f"random order (mean of {N_SEEDS} seeds) {res[f'n99_rand_M{M}']}")
    print(f"  Ratio when only n=M=5 points are evaluated: even {res['r_even_n5_M5']}, "
          f"random mean {res['r_rand_n5_M5']}")
    print(f"  Other shapes, M=5, even order: linear {other_n99['linear']}, "
          f"dented {other_n99['dented']}")

    draw_figure(os.path.join(RESULTS, "figure.png"), a, even_pts, opt_sets[FIG_M],
                curves_even, curves_rand)
    print(f"Wrote results/results.json and results/figure.png in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
