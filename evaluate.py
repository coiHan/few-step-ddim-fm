"""Full-batch, matched-input evaluation. Re-running replaces the local result CSVs."""
import csv
import math
import random
import statistics as stats
import time
from collections import defaultdict

import torch

from experiment import ANGLE, DATA, METHODS, OUT, SEEDS, SIZES, draw, load

N = 2048
BANDWIDTHS = (0.1, 0.25, 0.5, 1., 2.)
GRIDS = {"uniform": 0., "early": -0.75, "late": 0.75}
SWEEP = (4, 8, 16)
REPEATS = 9
DENSE = 128


def inputs(dataset, seed, offset=2000):
    rng = torch.Generator().manual_seed(offset + seed)
    return draw(dataset, N, rng), draw(dataset, N, rng), torch.randn(N, 2, generator=rng)


def knots(k, grid="uniform"):
    u = [i/k for i in range(k+1)]
    return [r + GRIDS[grid]*r*(1-r) for r in u]


def cosine(method, t, s):
    """Cosine between the two coefficient vectors (data weight, noise weight)."""
    if method == "ddim":
        return math.cos(ANGLE*(s-t))
    if method == "fm":
        return (t*s+(1-t)*(1-s))/(math.hypot(t, 1-t)*math.hypot(s, 1-s))
    raise ValueError(method)


@torch.inference_mode()
def sample(model, method, z, k, grid="uniform", trace=False, correction="none"):
    if correction not in ("none", "step", "end") or (correction != "none" and k < 2):
        raise ValueError("Correction is tested only for at least two steps.")
    x = z
    gain = 1.
    steps = knots(k, grid)
    path = [z] if trace else None
    for t, s in zip(steps, steps[1:]):
        pred = model(x, x.new_full((len(x), 1), t))
        if method == "ddim":
            a, b = ANGLE*(1-t), ANGLE*(1-s)
            clean = (x-math.sin(a)*pred)/math.cos(a)
            x = math.cos(b)*clean + math.sin(b)*pred
        elif method == "fm":
            x = x + (s-t)*pred
        else:
            raise ValueError(method)
        if correction == "step":
            x = x / cosine(method, t, s)
        elif correction == "end":
            gain /= cosine(method, t, s)
            if s == 1:
                x = x * gain
        if trace:
            path.append(x)
    return torch.stack(path) if trace else x


def kernel_mean(x, y):
    # Float64 V-statistic, includes the diagonal. Chunking limits peak memory.
    x, y = x.double(), y.double()
    yy = y.square().sum(1)
    total = 0.
    for block in x.split(256):
        d2 = (block.square().sum(1, keepdim=True) + yy - 2*(block @ y.T)).clamp_min_(0.)
        for h in BANDWIDTHS:
            total += (-d2/(2*h*h)).exp_().sum().item()
    return total/(len(x)*len(y)*len(BANDWIDTHS))


def mmd2(x, y, yy=None):
    if yy is None:
        yy = kernel_mean(y, y)
    return kernel_mean(x, x) + yy - 2*kernel_mean(x, y)


def leakage(x):
    ij = (x / (math.sqrt(3)/2) + 2).floor().long()
    inside = ((ij >= 0) & (ij < 4)).all(1)
    allowed = ij.sum(1).remainder(2) == 0
    return (~(inside & allowed)).double().mean().item()


def spread(x):
    return x.var(0, unbiased=False).mean().sqrt().item()


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def benchmark(model, method, z, seed):
    # Interleave budgets to avoid systematically timing large K later.
    times = defaultdict(list)
    for k in SIZES:
        for _ in range(2):
            sample(model, method, z, k)
    order = list(SIZES)*REPEATS
    random.Random(seed).shuffle(order)
    for k in order:
        start = time.perf_counter_ns()
        sample(model, method, z, k)
        times[k].append((time.perf_counter_ns()-start)/1e6)
    return times


def summarize(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in keys)].append(row)
    result = []
    for key, group in groups.items():
        entry = dict(zip(keys, key))
        for f in fields:
            values = [r[f] for r in group if r[f] != ""]
            entry[f+"_mean"] = stats.mean(values) if values else ""
            entry[f+"_sd"] = stats.stdev(values) if values else ""
        result.append(entry)
    return result


def main():
    torch.set_num_threads(1)
    rows, baselines, times = [], [], []
    for dataset in DATA:
        for seed in SEEDS:
            ref, ref2, z = inputs(dataset, seed)
            rr = kernel_mean(ref, ref)
            baselines.append(dict(dataset=dataset, seed=seed, mmd2=mmd2(ref2, ref, rr),
                                  spread=spread(ref), leak=leakage(ref) if dataset=="checker" else ""))
            for method in (METHODS if seed % 2 else METHODS[::-1]):
                model = load(dataset, method, seed)
                base = dict(dataset=dataset, seed=seed, method=method)
                latency = benchmark(model, method, z, seed)
                for k, trials in latency.items():
                    for i, ms in enumerate(trials):
                        times.append(dict(**base, nfe=k, trial=i+1, ms=ms))
                dense = sample(model, method, z, DENSE)
                for grid in GRIDS:
                    for k in (SIZES if grid == "uniform" else SWEEP):
                        x = sample(model, method, z, k, grid)
                        assert torch.isfinite(x).all()
                        rows.append(dict(**base, grid=grid, nfe=k, mmd2=mmd2(x, ref, rr),
                                         ms=stats.median(latency[k]) if grid=="uniform" else "",
                                         spread=spread(x), leak=leakage(x) if dataset=="checker" else "",
                                         rms128=((x-dense).square().sum(1).mean().sqrt().item())))
                print(dataset, seed, method, flush=True)
                save("metrics", rows)
                save("reference", baselines)
                save("timings", times)
    save("summary", summarize(rows, ["dataset", "method", "grid", "nfe"],
                              ["mmd2", "ms", "spread", "leak", "rms128"]))


if __name__ == "__main__":
    main()
