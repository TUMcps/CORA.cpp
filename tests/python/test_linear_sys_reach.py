"""test_linear_sys_reach - LinearSys.reach in Python: the same call for one set or a batch, on torch

or numpy, with gradients and the options checked.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
# Written:       02-November-2026
# Last update:   23-December-2026
# Reviewed:      ---

# CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
# CORA: contDynamics/@linearSys/linearSys.m
# CORA: contDynamics/@linearSys/reach.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import subprocess
import unittest
from sys import executable

import numpy as np


try:
    import torch
except ImportError:  # numpy-only build: test_numpy.py covers it
    raise unittest.SkipTest("needs torch") from None

import cora


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


class ReachSet(unittest.TestCase):
    def test_the_result_is_two_lists_of_zonotopes(self):
        A, c, G = system()
        R = cora.dynamics.LinearSys(A).reach(cora.sets.Zonotope(c, G), time_step=0.1, t_final=1.0)
        self.assertEqual((len(R.time_interval), len(R.time_point)), (10, 11))
        self.assertIsInstance(R.time_interval[0], cora.sets.Zonotope)
        self.assertEqual(tuple(R.time_interval[0].center.shape), (3,))
        self.assertEqual(R.time_interval[0].generators.shape[-2],
                         2 * 4 + 1 + 3)  # both ends of the step with 2m+1, the box of the errors with n

    def test_numpy_runs_on_eigen_and_agrees_with_torch(self):
        A, c, G = system()
        for lin_alg in ALGORITHMS:
            t = cora.dynamics.LinearSys(A).reach(
                cora.sets.Zonotope(c, G), time_step=0.1, t_final=1.0, alg=lin_alg
            )
            n = cora.dynamics.LinearSys(A.numpy()).reach(
                cora.sets.Zonotope(c.numpy(), G.numpy()), time_step=0.1, t_final=1.0, alg=lin_alg
            )
            self.assertIsInstance(n.time_interval[0].generators, np.ndarray)
            for zt, zn in zip(t.time_interval + t.time_point, n.time_interval + n.time_point, strict=True):
                np.testing.assert_allclose(zt.center.numpy(), zn.center, atol=1e-10)
                np.testing.assert_allclose(zt.generators.numpy(), zn.generators, atol=1e-10)

    def test_a_batch_of_sets_equals_a_loop(self):
        A, _, _ = system()
        c, G = torch.randn(5, 3, **F64), torch.randn(5, 4, 3, **F64)
        sys = cora.dynamics.LinearSys(A)
        for lin_alg in ALGORITHMS:
            both = sys.reach(cora.sets.Zonotope(c, G), time_step=0.1, t_final=1.0, alg=lin_alg)
            # every set of the batch gives the run of the batch of that set alone
            for b in range(5):
                one = sys.reach(cora.sets.Zonotope(c[b:b + 1], G[b:b + 1]), time_step=0.1, t_final=1.0,
                                alg=lin_alg)
                for zb, z1 in zip(both.time_interval + both.time_point, one.time_interval + one.time_point,
                                  strict=True):
                    torch.testing.assert_close(zb.center[b], z1.center[0])
                    torch.testing.assert_close(zb.generators[b], z1.generators[0])

    def test_a_batch_of_systems_and_of_sets_together(self):
        As = torch.stack([system(seed=s)[0] for s in range(3)])
        c, G = torch.randn(3, 3, **F64), torch.randn(3, 2, 3, **F64)
        # a batch of systems on one set
        both = cora.dynamics.LinearSys(As).reach(cora.sets.Zonotope(c, G), time_step=0.1, t_final=0.5)
        systems = cora.dynamics.LinearSys(As).reach(
            cora.sets.Zonotope(c[0], G[0]), time_step=0.1, t_final=0.5
        )
        for b in range(3):
            one = cora.dynamics.LinearSys(As[b:b + 1]).reach(
                cora.sets.Zonotope(c[b:b + 1], G[b:b + 1]), time_step=0.1, t_final=0.5
            )
            torch.testing.assert_close(both.time_interval[-1].generators[b],
                                       one.time_interval[-1].generators[0])
            single = cora.dynamics.LinearSys(As[b:b + 1]).reach(
                cora.sets.Zonotope(c[0], G[0]), time_step=0.1, t_final=0.5
            )
            # the batch equals the batches of one
            torch.testing.assert_close(systems.time_interval[-1].generators[b],
                                       single.time_interval[-1].generators[0])

    def test_a_batch_takes_the_proven_steps(self):
        # as one set does: the same sets with a batch of one, no warning, and they hold the states
        A, c, G = system()
        sys = cora.dynamics.LinearSys(A)
        one = sys.reach(cora.sets.Zonotope(c, G), time_step=0.1, t_final=1.0)
        batch = sys.reach(cora.sets.Zonotope(c[None], G[None]), time_step=0.1, t_final=1.0)
        self.assertEqual((one.proven, batch.proven), (True, True))
        corners = c + torch.cartesian_prod(*[torch.tensor([-1.0, 1.0], **F64)] * len(G)) @ G
        for k, (Z1, Zb) in enumerate(zip(one.time_interval, batch.time_interval, strict=True)):
            torch.testing.assert_close(Zb.center[0], Z1.center, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(Zb.generators[0], Z1.generators, atol=1e-12, rtol=1e-12)
            for t in torch.linspace(0.1 * k, 0.1 * (k + 1), 5, **F64):
                x = corners @ torch.linalg.matrix_exp(A * t).T
                for d in torch.cat([torch.eye(3, **F64), -torch.eye(3, **F64)]):
                    self.assertGreaterEqual(float(Zb.support_function(d).reshape(())),
                                            float((x @ d).max()) - 1e-12)

    def test_a_polynomial_zonotope_is_not_proven_and_says_so(self):
        # a process of its own: the warning comes once in each
        code = ("import numpy as np, cora;"
                "Z = cora.sets.Zonotope(np.zeros(2), np.eye(2));"
                "X = cora.sets.PolyZonotope(Z);"
                "s = cora.dynamics.LinearSys(-np.eye(2));"
                "import warnings; warnings.simplefilter('always');"
                "R = [s.reach(X, time_step=0.1, t_final=0.2) for _ in range(3)];"
                "print(any(r.proven for r in R), s.reach(Z, time_step=0.1, t_final=0.2).proven)")
        run = subprocess.run([executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout.split(), ["False", "True"], run.stderr)
        self.assertEqual(run.stderr.count("the proven steps do not take a polynomial zonotope"), 1,
                         run.stderr)

    def test_the_algorithms_share_their_time_points(self):
        A, c, G = system()
        Z = cora.sets.Zonotope(c, G)
        s = cora.dynamics.LinearSys(A).reach(Z, time_step=0.1, t_final=1.0, alg="standard")
        w = cora.dynamics.LinearSys(A).reach(Z, time_step=0.1, t_final=1.0, alg="wrapping_free")
        for a, b in zip(s.time_point, w.time_point, strict=True):
            # the proven steps of "standard" add the box of the errors behind the generators
            m = len(b.generators)
            torch.testing.assert_close(a.generators[:m], b.generators, atol=1e-9, rtol=1e-9)
            self.assertLess(float(a.generators[m:].abs().sum()), 1e-9)

    def test_the_first_enclosure_matches_matlab_cora(self):
        # Reference: MATLAB CORA R2024b, x' = [-0.2 1; -1 -0.2] x, zonotope([1; 0.5], [0.1 0; 0 0.2]).
        sys = cora.dynamics.LinearSys(torch.tensor([[-0.2, 1.0], [-1.0, -0.2]], **F64))
        X0 = cora.sets.Zonotope(
            torch.tensor([1.0, 0.5], **F64), torch.tensor([[0.1, 0.0], [0.0, 0.2]], **F64)
        )
        R = sys.reach(X0, time_step=0.1, t_final=0.5, taylor_terms=8)
        # the support function in three directions: the proven steps give CORA's values or 1e-3 more
        for d, want in ((torch.tensor([1.0, 0.0], **F64), 1.14551093304521),
                        (torch.tensor([0.0, 1.0], **F64), 0.710682871515058),
                        (torch.tensor([1.0, -2.0], **F64), 0.765085217909499)):
            value = float(R.time_interval[0].support_function(d))
            self.assertTrue(want - 1e-12 <= value <= want + 1e-3, (value, want))

    def test_an_unknown_lin_alg_is_described(self):
        A, c, G = system()
        with self.assertRaises(ValueError) as caught:
            cora.dynamics.LinearSys(A).reach(cora.sets.Zonotope(c, G), time_step=0.1, t_final=1.0, alg="nope")
        self.assertIn("'standard'", str(caught.exception))
        self.assertIn("'wrapping_free'", str(caught.exception))

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_gpu_agrees_with_cpu(self):
        A, c, G = system()
        # the recurrence on both: a batch of one on the CPU, as the GPU does not take the proven steps
        cpu = cora.dynamics.LinearSys(A).reach(
            cora.sets.Zonotope(c[None], G[None]), time_step=0.1, t_final=1.0
        )
        gpu = cora.dynamics.LinearSys(A.cuda()).reach(
            cora.sets.Zonotope(c.cuda(), G.cuda()), time_step=0.1, t_final=1.0
        )
        self.assertEqual(gpu.time_interval[0].generators.device.type, "cuda")
        torch.testing.assert_close(cpu.time_interval[-1].generators[0],
                                   gpu.time_interval[-1].generators.cpu())


# the custom and the autograd derivative of reach must agree for every algorithm
class Gradients(unittest.TestCase):
    def test_gradcheck_through_the_objects(self):
        for lin_alg in ALGORITHMS:
            for custom in (False, True):
                A, c, G = (t.requires_grad_() for t in system(n=2, m=2))

                # the objective: the sum of all generators and centers of the interval sets
                def f(A, c, G, custom=custom, lin_alg=lin_alg):
                    sys = cora.dynamics.LinearSys(A, custom_backward=custom)
                    R = sys.reach(cora.sets.Zonotope(c, G), time_step=0.2, t_final=0.6, taylor_terms=6,
                                  alg=lin_alg)
                    return sum(Z.generators.abs().sum() + Z.center.sum() for Z in R.time_interval)

                self.assertTrue(torch.autograd.gradcheck(f, (A, c, G), atol=1e-5, rtol=1e-4))

    def test_custom_backward_matches_autograd(self):
        grads = []
        for custom in (False, True):
            A, c, G = (t.requires_grad_() for t in system(seed=4))
            R = cora.dynamics.LinearSys(A, custom_backward=custom).reach(
                cora.sets.Zonotope(c, G), time_step=0.1, t_final=1.0
            )
            sum(Z.generators.abs().sum() for Z in R.time_interval).backward()
            grads.append([A.grad, c.grad, G.grad])
        for a, b in zip(*grads, strict=True):
            # the gradients agree
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

F64 = dict(dtype=torch.float64)

ALGORITHMS = ["standard", "wrapping_free"]


def system(n=3, m=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, **F64) * 0.5 - 0.3 * torch.eye(n, **F64)
    return A, torch.randn(n, generator=g, **F64), torch.randn(m, n, generator=g, **F64)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
