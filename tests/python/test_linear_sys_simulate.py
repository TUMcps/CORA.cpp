"""test_linear_sys_simulate - LinearSys.simulate and simulate_random in Python.
"""

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   23-December-2026
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger
# CORA: contDynamics/@contDynamics/simulateRandom.m
# CORA: contDynamics/@linearSys/simulate.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import numpy as np


try:
    import torch
except ImportError:  # numpy-only build: test_numpy.py covers it
    raise unittest.SkipTest("needs torch") from None

import cora


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


class Simulate(unittest.TestCase):
    def test_follows_the_matrix_exponential(self):
        A, c, G = system()
        x0 = cora.sets.Zonotope(c, G).rand_point(5, rng=cora.Rng(1))  # rows (5, 3)
        run = cora.dynamics.LinearSys(A).simulate(x0, time_step=0.1, t_final=1.0)
        self.assertEqual(tuple(run.x.shape), (5, 1, 11, 3))
        for k in range(11):
            expected = x0 @ torch.matrix_exp(A * 0.1 * k).T
            torch.testing.assert_close(run.points_at(k), expected, atol=1e-12, rtol=1e-12)

    def test_dense_output_without_a_time_step(self):
        A, c, G = system()
        x0 = cora.sets.Zonotope(c, G).rand_point(3, rng=cora.Rng(1))
        sys = cora.dynamics.LinearSys(A)
        # without a time_step: a point every max_step (1e-3), ending at t_final
        dense = sys.simulate(x0, t_final=1.0)
        sampled = sys.simulate(x0, time_step=0.1, t_final=1.0)
        self.assertEqual(tuple(dense.x.shape), (3, 1, 1001, 3))
        self.assertGreater(dense.x.shape[2], sampled.x.shape[2])
        self.assertAlmostEqual(float(dense.t[-1]), 1.0, places=12)
        self.assertTrue(np.all(np.diff(np.asarray(dense.t)) > 0))
        # the sampled points are the dense ones at the sampling times
        for k in range(11):
            torch.testing.assert_close(sampled.points_at(k), dense.points_at(100 * k), atol=1e-9, rtol=1e-9)
        self.assertEqual(tuple(sampled.x.shape), (3, 1, 11, 3))
        # simulate_random is dense as well
        problem = cora.dynamics.ReachProblem(initial_set=cora.sets.Zonotope(c, G), t_final=1.0)
        self.assertEqual(sys.simulate_random(problem, num_samples=2, rng=cora.Rng(0)).num_steps, 1001)

    def test_numpy_agrees_with_torch(self):
        A, c, G = system()
        x0 = cora.sets.Zonotope(c, G).rand_point(5, rng=cora.Rng(1))
        on_eigen = (
            cora.dynamics.LinearSys(A.numpy()).simulate(x0.numpy(), time_step=0.1, t_final=1.0).points()
        )
        on_torch = cora.dynamics.LinearSys(A).simulate(x0, time_step=0.1, t_final=1.0).points()
        self.assertIsInstance(on_eigen[0], np.ndarray)
        np.testing.assert_allclose(np.asarray(on_eigen), torch.stack(on_torch).numpy(), atol=1e-12)

    def test_a_batch_of_systems(self):
        A, c, G = system()
        As = torch.stack([A, 0.5 * A, A - 0.1 * torch.eye(3, **F64)])
        x0 = cora.sets.Zonotope(c, G).rand_point(4, rng=cora.Rng(2))
        x = torch.stack(cora.dynamics.LinearSys(As).simulate(x0, time_step=0.1, t_final=0.5).points())
        # a batch of systems: the trajectory holds the runs of each system one after the other
        x = x.reshape(6, 3, 4, 3)
        self.assertEqual(tuple(x.shape), (6, 3, 4, 3))
        for b in range(3):
            one = cora.dynamics.LinearSys(As[b]).simulate(x0, time_step=0.1, t_final=0.5)
            torch.testing.assert_close(x[:, b], torch.stack(one.points()))

    def test_a_batch_of_sets(self):
        A, _, _ = system()
        c, G = torch.randn(4, 3, **F64), torch.randn(4, 2, 3, **F64)
        Z = cora.sets.Zonotope(c, G)
        # the rows (4, 6, 3)
        x0 = Z.rand_point(6, rng=cora.Rng(0))
        x = torch.stack(cora.dynamics.LinearSys(A).simulate(x0, time_step=0.1, t_final=0.5).points())

        # the trajectory holds the 6 runs of each of the 4 sets one after the other
        self.assertEqual(tuple(x.shape), (6, 24, 3))
        x = x.reshape(6, 4, 6, 3)
        one = cora.dynamics.LinearSys(A).simulate(x0[1], time_step=0.1, t_final=0.5)
        torch.testing.assert_close(x[:, 1], torch.stack(one.points()))

    def test_gradient(self):
        A, c, G = system(n=2, m=2)
        x0 = cora.sets.Zonotope(c, G).rand_point(3, rng=cora.Rng(1))

        def energy(M):
            run = cora.dynamics.LinearSys(M).simulate(x0, time_step=0.2, t_final=0.6)
            return run.x.pow(2).sum()

        self.assertTrue(torch.autograd.gradcheck(energy, (A.clone().requires_grad_(),)))

    def test_simulations_stay_in_the_reachable_set(self):
        # The check every reachability tool is measured against, between time points too.
        A, c, G = system(seed=5)
        Z, sys = cora.sets.Zonotope(c, G), cora.dynamics.LinearSys(A)
        refine, dt = 5, 0.2
        for lin_alg in ("standard", "wrapping_free"):
            R = sys.reach(Z, time_step=dt, t_final=2.0, taylor_terms=8, alg=lin_alg)
            for kind in ("standard", "extreme"):
                x0 = Z.rand_point(50, kind, rng=cora.Rng(7))
                x = torch.stack(sys.simulate(x0, time_step=dt / refine, t_final=2.0).points())
                d = torch.randn(30, 3, **F64)
                for j in range(x.shape[0]):
                    step = min(j // refine, len(R.time_interval) - 1)
                    bound = R.time_interval[step].support_function(d)  # (30,)
                    best = (d @ x[j].T).max(-1).values  # (30,)
                    self.assertGreaterEqual(float((bound - best).min()), -1e-9, (lin_alg, kind, j))


class SimulateRandom(unittest.TestCase):
    def test_a_seeded_draw_repeats(self):
        A, c, G = system()
        Z, sys = cora.sets.Zonotope(c, G), cora.dynamics.LinearSys(A)

        def draw(seed):
            run = sys.simulate_random(Z, num_samples=8, time_step=0.1, t_final=1.0, rng=cora.Rng(seed))
            return run.x

        # the same seed draws the same runs, another seed others
        a, b = draw(5), draw(5)
        self.assertEqual(tuple(a.shape), (8, 1, 11, 3))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, draw(6)))

    def test_the_generator_and_the_sampling_step_are_optional(self):
        A, c, G = system()
        Z, sys = cora.sets.Zonotope(c, G), cora.dynamics.LinearSys(A)
        a = sys.simulate_random(Z, num_samples=4, t_final=1.0)
        b = sys.simulate_random(Z, num_samples=4, t_final=1.0)
        # a point every max_step (1e-3) over the horizon; a fresh Rng(0) at every call, so the same runs
        self.assertEqual(tuple(a.x.shape), (4, 1, 1001, 3))
        self.assertTrue(torch.equal(a.x, b.x))
        seeded = sys.simulate_random(Z, num_samples=4, t_final=1.0, rng=cora.Rng(0))
        self.assertTrue(torch.equal(a.x, seeded.x))
        # an own generator continues its stream
        own = cora.Rng(0)
        first = sys.simulate_random(Z, num_samples=4, t_final=1.0, rng=own)
        self.assertFalse(torch.equal(first.x, sys.simulate_random(Z, num_samples=4, t_final=1.0, rng=own).x))

    def test_the_problem_of_reach(self):
        A, c, G = system()
        Z, sys = cora.sets.Zonotope(c, G), cora.dynamics.LinearSys(A)
        flat = sys.simulate_random(Z, t_final=1.0, num_samples=4, time_step=0.1, rng=cora.Rng(3))
        problem = cora.dynamics.ReachProblem(initial_set=Z, t_final=1.0)
        by_problem = sys.simulate_random(problem, num_samples=4, time_step=0.1, rng=cora.Rng(3))
        params = {"initial_set": Z, "t_final": 1.0}
        by_dict = sys.simulate_random(params, num_samples=4, time_step=0.1, rng=cora.Rng(3))
        self.assertTrue(torch.equal(flat.x, by_problem.x))
        self.assertTrue(torch.equal(flat.x, by_dict.x))
        # keywords of the problem belong in the problem; an unknown key is refused with the closest
        with self.assertRaisesRegex(cora.errors.CORAError, "t_final belongs into the problem"):
            sys.simulate_random(problem, t_final=2.0, num_samples=4)
        with self.assertRaisesRegex(cora.errors.CORAError, "did you mean 't_final'"):
            sys.simulate_random({"initial_set": Z, "t_fianl": 1.0}, num_samples=4)
        # a field a simulation does not use is refused, and the number of samples is required
        with self.assertRaises(cora.errors.CORAError):
            sys.simulate_random({"initial_set": Z, "t_final": 1.0, "t_start": 0.5}, num_samples=4)
        with self.assertRaises(cora.errors.CORAError):
            sys.simulate_random(problem)

    def test_any_set_is_a_start(self):
        A, _, _ = system()
        I = cora.sets.Interval(torch.tensor([0.9, -0.1, -0.1], **F64), torch.tensor([1.1, 0.1, 0.1], **F64))
        run = cora.dynamics.LinearSys(A).simulate_random(
            I, num_samples=5, time_step=0.1, t_final=0.5, rng=cora.Rng(1)
        )
        x = torch.stack(run.points())
        self.assertEqual(tuple(x.shape), (6, 5, 3))
        self.assertTrue(np.all(bool(I.contains(x[0][0]))))

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_gpu(self):
        A, c, G = system()
        # simulation on the GPU
        x0 = cora.sets.Zonotope(c.cuda(), G.cuda()).rand_point(5, rng=cora.Rng(1))
        x = cora.dynamics.LinearSys(A.cuda()).simulate(x0, time_step=0.1, t_final=1.0).x
        self.assertEqual(x.device.type, "cuda")
        torch.testing.assert_close(
            x.cpu(), cora.dynamics.LinearSys(A).simulate(x0.cpu(), time_step=0.1, t_final=1.0).x
        )


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

F64 = dict(dtype=torch.float64)


def system(n=3, m=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, **F64) * 0.5 - 0.3 * torch.eye(n, **F64)
    return A, torch.randn(n, generator=g, **F64), torch.randn(m, n, generator=g, **F64)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
