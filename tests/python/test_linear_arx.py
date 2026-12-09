"""test_linear_arx - the linear ARX model in Python.

The bindings forward: LinearARX simulate, general_output_model and reach on CORA's example (the run in its
set), identify recovering the model, LinearSysDT.linear_arx running as the system, and, with
torch, the gradient of the size of the reachable sets against differences.
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   08-December-2026
# Reviewed:      ---

# CORA authors: Laura Luetzow
# CORA: contDynamics/@linearARX/linearARX.m
# CORA: contDynamics/@linearARX/simulate.m
# CORA: contDynamics/@linearARX/computeGO.m
# CORA: contDynamics/@linearARX/reach.m
# CORA: contDynamics/@linearARX/identify.m
# CORA: contDynamics/@linearSysDT/linearARX.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class LinearArx(unittest.TestCase):
    # simulate, general_output_model and reach on CORA's example
    def test_runs_and_sets(self):
        sys = example()
        y0 = np.array([[1.0, 2.0], [-1.0, 0.5]])
        u = np.array([[0.3], [-0.2], [0.5], [0.1], [-0.4], [0.2], [0.0], [0.6], [-0.1], [0.25]])
        y = np.asarray(sys.simulate(y0, 0.9, u).y)[0, 0]
        np.testing.assert_allclose(y[2], [0.77, -1.46], atol=1e-12)
        G = sys.general_output_model(10, y0=y0[None], u=u[None])
        np.testing.assert_allclose(np.asarray(G.y)[0], y, atol=1e-12)
        self.assertIsInstance(G, cora.dynamics.GeneralOutputModel)
        self.assertIsNone(G.E)
        Y0 = cora.sets.Zonotope(cora.Tensor([1.0, 2.0, -1.0, 0.5]), 0.1 * cora.Tensor.eye(4))
        U = cora.sets.Zonotope(cora.Tensor([0.05]), 0.1 * cora.Tensor.eye(1))
        R = sys.reach(Y0, 0.9, input_set=U, input=u)
        self.assertEqual(len(R.time_point), 10)
        self.assertTrue(np.all(R.time_point[9].contains(y[9][None], tol=1e-9)))
        self.assertEqual((sys.order, sys.output_dim, sys.input_dim, sys.dim), (2, 2, 1, 4))

    # identify recovers the model
    def test_identify(self):
        sys = example()
        rng = np.random.default_rng(1)
        u = rng.uniform(-1, 1, (3, 30, 1))
        y = np.asarray(sys.simulate(rng.uniform(-1, 1, (3, 2, 2)), 2.9, u).y)
        fit = cora.dynamics.LinearARX.identify(
            cora.dynamics.Trajectory(u=u, y=y, time_step=0.1), "opt", order=2
        )
        np.testing.assert_allclose(np.asarray(fit.A_bar), np.asarray(sys.A_bar), atol=1e-9)
        np.testing.assert_allclose(np.asarray(fit.B_bar), np.asarray(sys.B_bar), atol=1e-9)

    # the model of a state-space system runs as the system
    def test_linear_arx_of_a_system(self):
        lin = cora.dynamics.LinearSysDT([[0.9, 0.1], [-0.1, 0.8]], 0.1, B=[[0.0], [1.0]], C=[[1.0, 0.0]],
                               E=np.eye(2), F=[[1.0]])
        rng = np.random.default_rng(3)
        u, w, v = rng.uniform(-1, 1, (2, 10, 1)), rng.uniform(-1, 1, (2, 10, 2)), rng.uniform(
            -1, 1, (2, 10, 1))
        y = np.asarray(lin.simulate(rng.uniform(-1, 1, (2, 2)), 0.9, u=u, w=w[:, :9], v=v).y)[:, 0]
        for method in ("observer", "cayley_hamilton"):
            arx = lin.linear_arx(method)
            p = arx.order
            run = np.asarray(arx.simulate(y[:, :p], 0.9, np.concatenate([u, w, v], 2)).y)[:, 0]
            np.testing.assert_allclose(run, y, atol=1e-9)

    # with torch, the gradient of a reach set against differences
    @unittest.skipUnless(cora.has_torch, "needs torch")
    def test_gradient_of_reach(self):
        import torch

        def size(A):
            with cora.backend("torch"):
                B = torch.tensor([[[0.0], [0.0]], [[0.3], [-0.7]], [[0.1], [0.0]]],
                                 dtype=torch.float64)
                sys = cora.dynamics.LinearARX(A, B, 0.1)
                Y0 = cora.sets.Zonotope(torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float64),
                                   0.1 * torch.eye(4, dtype=torch.float64))
                U = cora.sets.Zonotope(torch.zeros(1, dtype=torch.float64),
                                  torch.ones(1, 1, dtype=torch.float64))
                R = sys.reach(Y0, 0.5, input_set=U)
                return sum(torch.as_tensor(Y.generators).abs().sum() for Y in R.time_point)

        # autograd against central differences
        A = torch.tensor([[[-0.4, 0.6], [0.6, -0.4]], [[0.1, 0.0], [0.2, -0.5]]],
                         dtype=torch.float64, requires_grad=True)
        grad = torch.autograd.grad(size(A), A)[0].numpy().ravel()
        h = 1e-6
        for i in (0, 3, 6):
            Ap, Am = A.detach().clone(), A.detach().clone()
            Ap.view(-1)[i] += h
            Am.view(-1)[i] -= h
            want = (size(Ap).item() - size(Am).item()) / (2 * h)
            self.assertAlmostEqual(grad[i], want, delta=1e-6 * (1 + abs(want)))


def example():
    """CORA's linear ARX example."""
    return cora.dynamics.LinearARX(np.array([[[-0.4, 0.6], [0.6, -0.4]], [[0.1, 0.0], [0.2, -0.5]]]),
                          np.array([[[0.0], [0.0]], [[0.3], [-0.7]], [[0.1], [0.0]]]), 0.1)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
