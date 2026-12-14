"""Exploratory calibration, using fresh reference samples and initial noise."""
import math
import torch
from experiment import DATA, METHODS, SEEDS, load
from evaluate import (SWEEP, cosine, inputs, kernel_mean, knots, leakage,
                      mmd2, sample, save, spread, summarize)


def main():
    torch.set_num_threads(1)
    rows = []
    for dataset in DATA:
        for seed in SEEDS:
            ref, _, noise = inputs(dataset, seed, offset=3000)
            rr = kernel_mean(ref, ref)
            for method in METHODS:
                model = load(dataset, method, seed)
                for k in SWEEP:
                    grid = knots(k)
                    shrink = math.prod(cosine(method, a, b) for a, b in zip(grid, grid[1:]))
                    for variant in ("none", "end", "step"):
                        x = sample(model, method, noise, k, correction=variant)
                        rows.append(dict(dataset=dataset, seed=seed, method=method,
                                         nfe=k, variant=variant, proxy=shrink,
                                         mmd2=mmd2(x, ref, rr), spread=spread(x),
                                         leak=leakage(x) if dataset == "checker" else ""))
            print(dataset, seed, flush=True)
    save("correction", rows)
    save("correction_summary", summarize(rows, ["dataset", "method", "nfe", "variant"],
                                         ["proxy", "mmd2", "spread", "leak"]))


if __name__ == "__main__":
    main()
