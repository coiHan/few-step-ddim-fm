"""Break the MMD into its individual length scales for the checkerboard."""
import torch
from experiment import METHODS, SEEDS, load
from evaluate import BANDWIDTHS, inputs, sample, save, summarize


def by_scale(x, y):
    # Independent distance implementation to cross-check the aggregated metric.
    x, y = x.double(), y.double()
    def km(a, b):
        d2 = torch.cdist(a, b).square_()
        return torch.tensor([(-d2/(2*h*h)).exp_().mean().item() for h in BANDWIDTHS],
                            dtype=torch.float64)
    return (km(x, x) + km(y, y) - 2*km(x, y)).tolist()


def decompose(x):
    """Cells have unit width in u coordinates. The central half has area 1/4."""
    u = x.double() / (3**0.5/2) + 2
    ij = u.floor().long()
    inside = ((ij >= 0) & (ij < 4)).all(1)
    valid = inside & (ij.sum(1) % 2 == 0)
    center = ((u-ij-0.5).abs() < 0.25).all(1)
    return dict(outside=(~inside).double().mean().item(),
                white=(inside & ~valid).double().mean().item(),
                center_valid=center[valid].double().mean().item())


def main():
    torch.set_num_threads(1)
    rows, cells = [], []
    for seed in SEEDS:
        ref, _, z = inputs("checker", seed)
        cells.append(dict(method="real", seed=seed, nfe=0, **decompose(ref)))
        for m in METHODS:
            model = load("checker", m, seed)
            for k in (4, 8, 16, 64):
                x = sample(model, m, z, k)
                cells.append(dict(method=m, seed=seed, nfe=k, **decompose(x)))
                for h, value in zip(BANDWIDTHS, by_scale(x, ref)):
                    rows.append(dict(method=m, seed=seed, nfe=k, bandwidth=h, mmd2=value))
    save("bandwidth", rows)
    save("bandwidth_summary", summarize(rows, ["method", "nfe", "bandwidth"], ["mmd2"]))
    save("cells", cells)
    save("cells_summary", summarize(cells, ["method", "nfe"], ["white", "outside", "center_valid"]))


if __name__ == "__main__":
    main()
