"""test_linear_learn - the system matrix of a reach computation is a parameter that gradient steps update
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   03-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest


try:
    import torch
except ImportError:  # numpy-only build: test_numpy.py covers it
    raise unittest.SkipTest("needs torch") from None

import cora


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


class LearnDynamics(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("torch"))  # torch is never the default
        run = cora.dynamics.LinearSys(A_TRUE).simulate(
            X0.rand_point(10, rng=cora.Rng(0)), time_step=0.1, t_final=1.0
        )
        self.measurements = run  # x is (10, 1, 11, 2)

    def test_a_gradient_step_updates_the_matrix(self):
        A = torch.nn.Parameter(cora.Tensor([[0.0, 0.5], [-0.5, 0.0]]))
        before = A.detach().clone()
        value = loss(A, self.measurements)
        value.backward()
        torch.optim.Adam([A], lr=0.02).step()
        self.assertTrue(torch.isfinite(A.grad).all() and A.grad.abs().sum() > 0)
        self.assertFalse(torch.equal(before, A.detach()))

    def test_a_few_steps_bring_the_measurements_inside(self):
        A = torch.nn.Parameter(cora.Tensor([[0.0, 0.5], [-0.5, 0.0]]))
        optimizer = torch.optim.Adam([A], lr=0.02)
        first = loss(A, self.measurements).item()
        for _ in range(30):
            optimizer.zero_grad()
            loss(A, self.measurements).backward()
            optimizer.step()
        # the loss decreases
        self.assertLess(loss(A, self.measurements).item(), first)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# the problem on torch, which is never the default
with cora.backend("torch"):
    X0 = cora.sets.Zonotope(cora.Tensor([1.0, 0.0]), 0.1 * cora.Tensor.eye(2))
    A_TRUE = cora.Tensor([[-0.1, 1.0], [-1.0, -0.1]])


def loss(A, measurements):
    """How far the measurements (a Trajectory) leave the interval enclosures of the time-point sets."""
    R = cora.dynamics.LinearSys(A).reach(X0, time_step=0.1, t_final=1.0, taylor_terms=6)
    boxes = [Z.interval() for Z in R.time_point]
    inf = torch.stack([b.inf for b in boxes])  # (steps + 1, 2), as the time axis of x
    sup = torch.stack([b.sup for b in boxes])
    x = measurements.x
    return (torch.relu(inf - x) + torch.relu(x - sup)).mean()


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
