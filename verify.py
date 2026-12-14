"""Audit the recorded results in place, with no writes and no re-timing."""
import csv
from math import isclose
from statistics import mean, median

import torch

from evaluate import (N, REPEATS, SWEEP, inputs, kernel_mean, leakage, mmd2,
                      sample, spread, summarize)
from experiment import DATA, METHODS, OUT, SEEDS, STEPS, load, stem


def rows(name):
    with (OUT / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def close(x, y, eps=1e-7):
    if not isclose(float(x), float(y), rel_tol=1e-5, abs_tol=eps):
        raise AssertionError(f"{x} vs {y}")


def main():
    torch.set_num_threads(1)
    metrics, timings, corr = rows("metrics"), rows("timings"), rows("correction")
    bands, cells = rows("bandwidth"), rows("cells")
    assert (len(metrics), len(corr), len(timings)) == (260, 180, 1260)
    assert (len(bands), len(cells)) == (200, 45)
    for name, observations, keys, fields in (
        ("summary", metrics, ["dataset","method","grid","nfe"], ["mmd2","ms","spread","leak","rms128"]),
        ("correction_summary", corr, ["dataset","method","nfe","variant"], ["proxy","mmd2","spread","leak"]),
        ("bandwidth_summary", bands, ["method","nfe","bandwidth"], ["mmd2"]),
        ("cells_summary", cells, ["method","nfe"], ["white","outside","center_valid"]),
    ):
        data = [{k: float(v) if k in fields and v!="" else v for k, v in t.items()}
                for t in observations]
        expected = summarize(data, keys, fields)
        for a,b in zip(rows(name), expected, strict=True):
            for k,v in b.items():
                if k in keys or v == "":
                    assert a[k]==v
                else:
                    close(a[k], v, 1e-12)
    for d in DATA:
        for s in SEEDS:
            batches = {}
            for offset in (2000, 3000):
                x, _, z = inputs(d, s, offset)
                assert len(x) == len(z) == N
                batches[offset] = x, z, kernel_mean(x, x)
            for m in METHODS:
                model = load(d,m,s)
                log = rows("training/" + stem(d,m,s))
                assert int(log[-1]["step"]) == STEPS
                def group(table):
                    return [r for r in table if r.get("dataset",d)==d and
                            int(r["seed"])==s and r["method"]==m]
                main_rows = group(metrics)
                variants = group(corr)
                assert len({(t["grid"],t["nfe"]) for t in main_rows}) == 13
                assert len({(t["variant"],t["nfe"]) for t in variants}) == 9
                for r in main_rows:
                    k = int(r["nfe"])
                    if r["grid"] != "uniform":
                        continue
                    a = [float(t["ms"]) for t in group(timings) if int(t["nfe"])==k]
                    assert min(a)>0 and len(a)==REPEATS
                    close(median(a),r["ms"])
                    if d=="checker" and k in (4,8,16,64):
                        y = [float(t["mmd2"]) for t in group(bands) if int(t["nfe"])==k]
                        close(mean(y),r["mmd2"],1e-12)
                        b, = [t for t in group(cells) if int(t["nfe"])==k]
                        close(float(b["white"])+float(b["outside"]),r["leak"])
                for offset, group_rows in ((2000,main_rows),(3000,variants)):
                    ref, noise, rr = batches[offset]
                    for r in group_rows:
                        k = int(r["nfe"])
                        if k not in SWEEP:
                            continue
                        y = sample(model,m,noise,k,r.get("grid","uniform"),
                                   correction=r.get("variant","none"))
                        close(mmd2(y,ref,rr),r["mmd2"])
                        close(spread(y),r["spread"])
                        if d=="checker":
                            close(leakage(y),r["leak"])
            print(d,s,"ok",flush=True)
    print("20 checkpoints, 360 regenerated groups at 4/8/16 NFE, all aggregates and timings OK.")


if __name__ == "__main__":
    main()
