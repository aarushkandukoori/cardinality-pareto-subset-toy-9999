# How Many Evaluations Before the Best M Points Appear

A toy on synthetic two-objective fronts that measures how many front-covering evaluations it takes before the best M-point subset of them nears the best possible M-point hypervolume.

Inspired by Wang et al., MOBO-CAPS: Multi-Objective Bayesian Optimization with Cardinality-Aware Pareto Selection (arXiv:2611.19999). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/cardinality-pareto-subset-toy-9999/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Evaluations to reach target, even order, M=3 (count) | 3 |
| Evaluations to reach target, even order, M=5 (count) | 6 |
| Evaluations to reach target, even order, M=8 (count) | 8 |
| Evaluations to reach target, random mean, M=3 (count) | 14 |
| Evaluations to reach target, random mean, M=5 (count) | 19 |
| Evaluations to reach target, random mean, M=8 (count) | 22 |
| Hypervolume ratio after 5 points, even order (ratio) | 0.9796 |
| Hypervolume ratio after 5 points, random mean (ratio) | 0.868 |
| Evaluations to target, linear front, M=5 (count) | 7 |
| Evaluations to target, dented front, M=5 (count) | 15 |
| Random seeds averaged (count) | 30 |
| Target hypervolume ratio (fraction of true best) | 0.99 |

- On the bulging front (a=2.0) with the evenly spread order, the best subset reached 0.99 of the true best hypervolume after 3, 6 and 8 evaluations for M = 3, 5 and 8.
- With random angles, averaged over 30 seeds, the same target took 14, 19 and 22 evaluations for M = 3, 5 and 8.
- When only 5 points had been evaluated for M = 5, the ratio was 0.9796 for the even order and 0.868 on average for the random order.
- Front shape mattered in this toy. For M = 5 with the even order, the linear front needed 7 evaluations and the dented front needed 15.

## Limits

- The fronts are simple synthetic curves the code generates. Points land exactly on the front, with no surrogate model and no noise, so this is a best case that looks only at the selection step.
- The even order is one fixed sequence and the random order uses 30 seeds, so the averages come from a small sample.
- This uses none of the paper's data and does not test the paper's method. It is a toy illustration only.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
