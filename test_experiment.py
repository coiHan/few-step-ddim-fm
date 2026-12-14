import math
import tempfile
import unittest
from pathlib import Path

import torch

from experiment import ANGLE, DATA, METHODS, MLP, SEEDS, draw, example, train, load
from evaluate import GRIDS, cosine, knots, leakage, mmd2, sample

torch.set_num_threads(1)


class Checks(unittest.TestCase):
    def test_data(self):
        for d in DATA:
            x = draw(d, 100000, torch.Generator().manual_seed(29))
            self.assertLess(x.mean(0).abs().max(), .015)
            self.assertLess((x.std(0)-1).abs().max(), .015)
            if d == "checker":
                self.assertEqual(leakage(x), 0.)
        self.assertEqual(leakage(torch.tensor([[0.3, -0.4], [2.1, 0.3]])), 1.)

    def test_paths_and_labels(self):
        x, z = torch.randn(2, 12, 2)
        t = torch.ones(12, 1)
        for m in METHODS:
            y, target = example(m, x, z, t)
            torch.testing.assert_close(y, x)
            torch.testing.assert_close(target, z if m == "ddim" else x-z)
        torch.testing.assert_close(example("fm", x, z, t*0)[0], z)
        self.assertEqual(sum(p.numel() for p in MLP().parameters()), 34562)

    def test_count_and_oracle(self):
        z = torch.randn(128, 2, dtype=torch.float64)
        for m in METHODS:
            for grid in GRIDS:
                k = 8
                ts = knots(k, grid)
                self.assertEqual((ts[0], ts[-1]), (0., 1.))
                self.assertTrue(all(a < b for a, b in zip(ts, ts[1:])))
                # Exact population minimizers when clean data are N(0, I).
                calls = []
                def field(x, t):
                    calls.append(float(t[0, 0]))
                    if m == "ddim":
                        return torch.sin((1-t)*ANGLE)*x
                    return (2*t-1)/(t**2+(1-t)**2)*x
                factor = math.prod(cosine(m, a, b) for a, b in zip(ts, ts[1:]))
                for corr in ("none", "step", "end"):
                    calls.clear()
                    path = sample(field, m, z, k, grid, trace=True, correction=corr)
                    self.assertEqual(calls, ts[:-1])
                    torch.testing.assert_close(path[0], z)
                    torch.testing.assert_close(path[-1], factor*z if corr=="none" else z,
                                               rtol=1e-10, atol=1e-10)
        with self.assertRaises(ValueError):
            sample(field, "fm", z, 1, correction="step")

    def test_metric(self):
        x = torch.randn(170, 2)
        y = x + 0.5
        self.assertAlmostEqual(mmd2(x, x), 0., places=12)
        self.assertGreater(mmd2(x, y), 0.01)
        self.assertAlmostEqual(mmd2(x, y), mmd2(y, x), places=12)

    def test_smoke_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            for m in METHODS:
                train("moons", m, SEEDS[0], 3, Path(tmp))
                net = load("moons", m, SEEDS[0], Path(tmp))
                x = sample(net, m, torch.randn(12, 2), 4)
                self.assertTrue(torch.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
