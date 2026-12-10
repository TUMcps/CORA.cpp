"""test_linear_learn_conformal - a conformal quantile widens the reachable intervals to cover runs
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   03-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest


try:
    import torch
except ImportError:  # numpy-only build: test_numpy.py covers it
    raise unittest.SkipTest("needs torch") from None

import cora


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


class Conformal(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("torch"))  # torch is never the default

    def test_the_quantile_of_the_scores_gives_the_promised_coverage(self):
        R = MODEL.reach(X0, time_step=0.1, t_final=2.0, taylor_terms=6)
        inf = torch.stack([Z.interval().inf for Z in R.time_point])  # (steps + 1, 2)
        sup = torch.stack([Z.interval().sup for Z in R.time_point])
        calibration = scores(trajectories(100, 1), inf, sup)
        test = scores(trajectories(500, 2), inf, sup)

        alpha = 0.2
        level = math.ceil((len(calibration) + 1) * (1 - alpha)) / len(calibration)
        radius = torch.quantile(calibration, level, interpolation="higher")
        # the linear model is wrong for the pendulum: the intervals alone miss trajectories
        self.assertLess((test <= 0).double().mean(), 0.7)
        # one calibration set varies by about 0.04 around 1 - alpha
        self.assertGreater((test <= radius).double().mean(), 1 - alpha - 0.1)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# the problem on torch, which is never the default
with cora.backend("torch"):
    X0 = cora.sets.Zonotope(cora.Tensor([1.2, 0.0]), 0.2 * cora.Tensor.eye(2))
    PENDULUM = cora.dynamics.NonlinearSys(lambda x: [x[1], -cora.tensor.sin(x[0]) - 0.2 * x[1]], 2)
    MODEL = cora.dynamics.LinearSys(
        cora.Tensor([[0.0, 1.0], [-1.0, -0.2]])
    )  # the linearization at the origin


def trajectories(count, seed):
    run = PENDULUM.simulate(X0.rand_point(count, rng=cora.Rng(seed)), time_step=0.1, t_final=2.0)
    return run


def scores(trajectories, inf, sup):
    """How far every trajectory leaves the intervals at its worst time; x is (N, 1, steps + 1, 2)."""
    x = trajectories.x
    outside = torch.relu(inf - x) + torch.relu(x - sup)
    return outside.amax(dim=(1, 2, 3))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
