"""Paired noise-prediction and flow-matching baselines for 2-D distributions."""
from copy import deepcopy
import csv
from math import acos, pi, sqrt
from pathlib import Path
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ("moons", "checker")
METHODS = ("ddim", "fm")
SEEDS = (11, 22, 33, 44, 55)
STEPS, BATCH, WIDTH = 8000, 256, 128
EMA, LR = 0.995, 0.002
ANGLE = acos(0.05)
SIZES = (1, 2, 4, 8, 16, 32, 64)
FREQ = torch.tensor([1., 2., 4.]) * pi


def draw(dataset, n, rng):
    """Analytically centered and scaled; no statistics shared across splits."""
    r = torch.rand(n, 2, generator=rng)
    if dataset == "moons":
        a = pi * r[:, 0]
        sign = torch.where(r[:, 1] < 0.5, 1., -1.)
        xy = torch.stack((a.cos() - 0.5, a.sin() - 0.25), dim=1) * sign[:, None]
        sd = 0.06
        scale = torch.tensor([0.75 + sd**2, 0.5625 - 1/pi + sd**2]).sqrt()
        return (xy + sd * torch.randn(n, 2, generator=rng)) / scale
    if dataset == "checker":
        cell = torch.randint(8, (n,), generator=rng)
        i = cell // 2
        j = (cell % 2) * 2 + i % 2
        return (torch.stack((i, j), dim=1) + r - 2) * (sqrt(3)/2)
    raise ValueError(dataset)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 2))

    def forward(self, x, t):
        phase = FREQ * t
        return self.net(torch.cat([x, t, phase.sin(), phase.cos()], dim=-1))


def example(method, data, noise, t):
    # t increases from the noisy end to the data end for both models.
    if method == "ddim":
        angle = (1 - t) * ANGLE
        return angle.cos()*data + angle.sin()*noise, noise
    if method == "fm":
        return torch.lerp(noise, data, t), data - noise
    raise ValueError(method)


def stem(dataset, method, seed):
    return f"{dataset}_{method}_{seed}"


def train(dataset, method, seed, steps=STEPS, out=OUT):
    # Reinitializing both streams makes the two methods genuinely paired.
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(1000 + seed)
    model = MLP()
    avg = deepcopy(model).requires_grad_(False)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.0001)
    key = stem(dataset, method, seed)
    (out / "weights").mkdir(exist_ok=True, parents=True)
    (out / "training").mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    with (out / "training" / f"{key}.csv").open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["step", "mean_loss", "last_lr", "elapsed_s"])
        block = []
        for i in range(1, steps+1):
            data = draw(dataset, BATCH, rng)
            noise = torch.randn(BATCH, 2, generator=rng)
            t = torch.rand(BATCH, 1, generator=rng)
            x, label = example(method, data, noise, t)
            loss = (model(x, t) - label).square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            with torch.no_grad():
                for a, p in zip(avg.parameters(), model.parameters()):
                    a.lerp_(p, 1-EMA)
            block.append(loss.item())
            if i % 200 == 0 or i == steps:
                writer.writerow([i, sum(block)/len(block), scheduler.get_last_lr()[0],
                                 time.perf_counter()-start])
                block.clear()
                log.flush()
            scheduler.step()
    torch.save(avg.state_dict(), out / "weights" / f"{key}.pt")
    print(f"{key}: {time.perf_counter()-start:.2f}s", flush=True)


def load(dataset, method, seed, out=OUT):
    model = MLP()
    model.load_state_dict(torch.load(out/"weights"/f"{stem(dataset,method,seed)}.pt",
                                     map_location="cpu", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("Parameters:", sum(p.numel() for p in MLP().parameters()), flush=True)
    for s in SEEDS:
        for d in DATA:
            for m in METHODS:
                train(d, m, s)
