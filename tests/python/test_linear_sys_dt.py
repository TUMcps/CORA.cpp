"""test_linear_sys_dt - LinearSysDT, Trajectory, conformance and identification in Python.

The bindings forward: a run by hand, the reachable sets holding random
runs, conform making a suite conformant and isconform finding a perturbed measurement, identify
recovering a system, linear_sys sampling back to the system, simulate_constrained reaching its
targets, and, with torch, the gradient of the conformance cost against differences.
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   17-December-2026
# Reviewed:      ---

# CORA authors: Matthias Althoff, Laura Luetzow, Niklas Kochdumper
# CORA: contDynamics/@linearSysDT/linearSysDT.m
# CORA: contDynamics/@linearSysDT/simulate.m
# CORA: contDynamics/@linearSysDT/reach.m
# CORA: contDynamics/@linearSysDT/outputSet.m
# CORA: contDynamics/@linearSysDT/computeGO.m
# CORA: contDynamics/@linearSysDT/identify.m
# CORA: contDynamics/@linearSysDT/isconform_dyn.m
# CORA: contDynamics/@contDynamics/conform.m
# CORA: contDynamics/@contDynamics/isconform.m
# CORA: contDynamics/@linearSys/identify.m
# CORA: contDynamics/@linearSys/private/priv_identifyDMD.m
# CORA: contDynamics/@linearSys/private/priv_identifyOpt.m
# CORA: contDynamics/@linearSys/linearSysDT.m
# CORA: contDynamics/@linearSysDT/linearSys.m
# CORA: contDynamics/@linearSysDT/simulateConstrained.m
# PROPERTY: contDynamics/@contDynamics/private/priv_isconform_BF.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Simulate(unittest.TestCase):
    # one step by hand
    def test_one_step_by_hand(self):
        sys = cora.dynamics.LinearSysDT([[0.5, 0.0], [0.1, 1.0]], 0.1, B=[[1.0], [0.0]], c=[0.1, 0.0],
                               C=[[1.0, 1.0]], D=[[2.0]], k=[0.5], E=[[1.0], [1.0]], F=[[1.0]])
        T = sys.simulate([[1.0, 2.0]], 0.2, u=[[1.0], [2.0], [3.0]], w=[0.1], v=[0.01])
        np.testing.assert_allclose(np.asarray(T.x)[0, 0, 1], [1.7, 2.2])
        np.testing.assert_allclose(np.asarray(T.y)[0, 0, :2, 0], [5.51, 8.41])
        self.assertEqual((sys.dim, sys.input_dim, sys.output_dim), (2, 1, 1))

    # wrong calls raise
    def test_wrong_calls_raise(self):
        with self.assertRaises(cora.CORAError):
            cora.dynamics.LinearSysDT([[1.0, 2.0]], 0.1)
        sys = cora.dynamics.LinearSysDT([[0.5]], 1.0)
        with self.assertRaises(cora.CORAError):
            sys.simulate([[1.0]], 0.5)


class Reach(unittest.TestCase):
    # runs lie in the sets
    def test_the_problem_is_the_one_of_every_system(self):
        # the discrete-time systems take the one ReachProblem
        U = cora.sets.Zonotope(cora.Tensor([0.0]), 0.2 * cora.Tensor.eye(1))
        problem = cora.dynamics.ReachProblem(input_set=U, input=[[1.0], [2.0]], t_final=0.3)
        np.testing.assert_allclose(np.asarray(problem.input), [[1.0], [2.0]])
        self.assertIsNone(problem.y0_guess)
        self.assertEqual(problem.t_start, 0.0)

    def test_runs_lie_in_the_sets(self):
        # random runs under U, the nominal input u_nom, lie in the reachable outputs
        sys = cora.dynamics.LinearSysDT([[0.9, 0.2], [-0.2, 0.9]], 0.1, B=[[0.1], [0.2]],
                               C=[[1.0, 0.0]], D=[[0.5]])
        X0 = cora.sets.Zonotope(cora.Tensor([1.0, 0.0]), 0.1 * cora.Tensor.eye(2))
        U = cora.sets.Zonotope(cora.Tensor([0.0]), 0.2 * cora.Tensor.eye(1))
        u_nom = np.array([[1.0], [0.0], [-1.0], [0.5]])
        R = sys.reach(X0, 0.3, input_set=U, input=u_nom)
        Y = sys.output_set(R, input_set=U, input=u_nom)
        rng = np.random.default_rng(1)
        x0 = np.array([1.0, 0.0]) + 0.1 * rng.uniform(-1, 1, (30, 2))
        u = u_nom[None] + 0.2 * rng.uniform(-1, 1, (30, 4, 1))
        y = np.asarray(sys.simulate(x0, 0.3, u=u).y)
        for k in range(4):
            self.assertTrue(np.all(Y.time_point[k].contains(y[:, 0, k], tol=1e-9)))
        G = sys.general_output_model(4, x0=x0, u=u)
        np.testing.assert_allclose(np.asarray(G.y), y[:, 0], atol=1e-12)
        # a class with the maps as fields, not a dict
        self.assertIsInstance(G, cora.dynamics.GeneralOutputModel)
        self.assertEqual(np.asarray(G.C).shape[0], 4)
        self.assertEqual(np.asarray(G.D).shape[:2], (4, 4))
        self.assertIsNone(G.E)


class Conformance(unittest.TestCase):
    # conform holds every measurement
    def test_conform_holds_every_measurement(self):
        suite, sys = pedestrian_suite(np.random.default_rng(2))
        R0, U = estimate()
        for constraints in ("gen", "half", "auto"):
            r = sys.conform(suite, R0, input_set=U, constraints=constraints)
            self.assertTrue(r.feasible)
            sets = r.sets
            check = sys.isconform(suite, sets.initial_set, input_set=sets.input_set, tol=1e-7)
            self.assertTrue(check.conform, constraints)
            # a measurement moved by one is outside
            y = np.array(suite.y)
            y[0, 0, 1, 0] += 1.0
            moved = cora.dynamics.Trajectory(u=suite.u, x=suite.x, y=y, time_step=0.01)
            self.assertFalse(sys.isconform(moved, sets.initial_set, input_set=sets.input_set))

    # the brute-force check flags as dyn does
    def test_brute_force_flags_as_dyn(self):
        suite, sys = pedestrian_suite(np.random.default_rng(2))
        R0, U = estimate()
        sets = sys.conform(suite, R0, input_set=U).sets
        y = np.array(suite.y)
        y[0, 0, 1, 0] += 1.0
        moved = cora.dynamics.Trajectory(u=suite.u, x=suite.x, y=y, time_step=0.01)
        for alg in ("dyn", "brute_force"):
            check = sys.isconform(suite, sets.initial_set, input_set=sets.input_set, tol=1e-7, alg=alg)
            self.assertTrue(check.conform, alg)
            flags = sys.isconform(moved, sets.initial_set, input_set=sets.input_set, alg=alg).inside
            self.assertEqual(np.asarray(flags)[0, 0, 1], 0.0, alg)
        # the options of brute force are keywords
        boxed = sys.isconform(moved, sets.initial_set, input_set=sets.input_set, alg="brute_force",
                              post_processing_order=1)
        self.assertGreaterEqual(np.asarray(boxed.inside).sum(), np.asarray(flags).sum())

    # unknown options raise
    def test_unknown_options_raise(self):
        suite, sys = pedestrian_suite(np.random.default_rng(2))
        R0, U = estimate()
        with self.assertRaises(cora.CORAError):
            sys.conform(suite, R0, input_set=U, constraints="box")
        with self.assertRaises(cora.CORAError):
            sys.conform(suite, R0, input_set=U, nonsense=1)

    @unittest.skipUnless(cora.has_torch, "needs torch")
    # the cost has the gradient of the optimum
    def test_the_cost_has_the_gradient_of_the_optimum(self):
        import torch

        suite, _ = pedestrian_suite(np.random.default_rng(2))
        R0, U = estimate(torch.tensor)
        y = torch.tensor(np.asarray(suite.y), dtype=torch.float64)

        def cost(data):
            # the measurements as a torch tensor: the cost is differentiable in them
            with cora.backend("torch"):
                T = cora.dynamics.Trajectory(u=torch.tensor(np.asarray(suite.u)),
                                    x=torch.tensor(np.asarray(suite.x)), y=data, time_step=0.01)
                return pedestrian(torch.tensor).conform(T, R0, input_set=U).cost

        data = y.clone().requires_grad_(True)
        grad = torch.autograd.grad(cost(data), data)[0].numpy().ravel()
        h = 1e-7
        for at in (0, 5, 17):
            plus, minus = y.clone(), y.clone()
            plus.view(-1)[at] += h
            minus.view(-1)[at] -= h
            want = (float(cost(plus)) - float(cost(minus))) / (2 * h)
            self.assertAlmostEqual(grad[at], want, delta=1e-4 * (1 + abs(want)))


class Identify(unittest.TestCase):
    # recovers a discrete system
    def test_recovers_a_discrete_system(self):
        truth = cora.dynamics.LinearSysDT([[0.9, 0.1], [-0.2, 0.8]], 0.1, B=[[0.1], [0.05]], c=[0.01, -0.02])
        rng = np.random.default_rng(4)
        x0 = rng.uniform(-1, 1, (4, 2))
        u = rng.uniform(-1, 1, (4, 20, 1))
        T = truth.simulate(x0, 1.9, u=u)
        data = cora.dynamics.Trajectory(u=u[:, :19], x=T.x, time_step=0.1)
        for alg in ("dmd", "opt"):
            sys = cora.dynamics.LinearSysDT.identify(data, alg=alg)
            np.testing.assert_allclose(np.asarray(sys.A), [[0.9, 0.1], [-0.2, 0.8]], atol=1e-8)
            np.testing.assert_allclose(np.asarray(sys.c), [0.01, -0.02], atol=1e-8)

    # recovers a continuous system
    def test_recovers_a_continuous_system(self):
        truth = cora.dynamics.LinearSys([[-0.5, 1.0], [-1.0, -0.3]], [[0.0], [1.0]])
        sampled = truth.linear_sys_dt(0.1)
        rng = np.random.default_rng(5)
        u = rng.uniform(-1, 1, (3, 30, 1))
        T = sampled.simulate(rng.uniform(-1, 1, (3, 2)), 2.9, u=u)
        sys = cora.dynamics.LinearSys.identify(cora.dynamics.Trajectory(u=u, x=T.x, t=T.t), alg="opt")
        np.testing.assert_allclose(np.asarray(sys.A), [[-0.5, 1.0], [-1.0, -0.3]], atol=1e-6)
        np.testing.assert_allclose(np.asarray(sys.c), [0.0, 0.0], atol=1e-6)


    # dmd recovers A of a continuous system from its own trajectories (central differences of 0.01)
    def test_dmd_recovers_a_continuous_system(self):
        truth = cora.dynamics.LinearSys([[-0.5, 1.0], [-1.0, -0.3]], [[0.0], [1.0]])
        sampled = truth.linear_sys_dt(0.01)
        rng = np.random.default_rng(4)
        u = np.zeros((5, 60, 1))
        T = sampled.simulate(rng.uniform(-1, 1, (5, 2)), 0.59, u=u)
        sys = cora.dynamics.LinearSys.identify(cora.dynamics.Trajectory(u=u, x=T.x, t=T.t), alg="dmd")
        np.testing.assert_allclose(np.asarray(sys.A), [[-0.5, 1.0], [-1.0, -0.3]], atol=1e-2)
        np.testing.assert_allclose(np.asarray(sys.c), [0.0, 0.0], atol=1e-2)


class Convert(unittest.TestCase):
    # CORA's test_linearSysDT_linearSys: sampled again, the result is the system
    def test_linear_sys_samples_back(self):
        sys = cora.dynamics.LinearSysDT([[0.1, 0.1], [0.3, 0.4]], 0.4, B=[[0.1], [1.0]], C=[[1.0, 0.0]])
        back = sys.linear_sys().linear_sys_dt(0.4)
        np.testing.assert_allclose(np.asarray(back.A), [[0.1, 0.1], [0.3, 0.4]], atol=1e-10)
        np.testing.assert_allclose(np.asarray(back.B), [[0.1], [1.0]], atol=1e-10)
        with self.assertRaises(cora.errors.NotSupported):
            cora.dynamics.LinearSysDT([[-1.0]], 0.1).linear_sys()


class SimulateConstrained(unittest.TestCase):
    # the states reach their targets with inputs of U
    def test_states_in_the_targets(self):
        sys = cora.dynamics.LinearSysDT([[1.0, 0.1], [0.0, 1.0]], 0.1, B=np.eye(2))
        targets = [box([0.5, 0.0], 0.3), box([0.0, 0.0], 0.2)]
        T = sys.simulate_constrained([0.1, -0.1], targets, box([0.0, 0.0], 1.0),
                                     disturbance_set=box([0.0, 0.0], 0.05), rng=cora.Rng(3))
        x = np.asarray(T.x).reshape(3, 2)
        for k, Z in enumerate(targets):
            self.assertTrue(np.all(Z.contains(x[k + 1], tol=1e-9)))
        with self.assertRaises(cora.errors.SpecialError):
            sys.simulate_constrained([0.0, 0.0], [box([100.0, 0.0], 0.1)], box([0.0, 0.0], 1.0))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def pedestrian(array=np.asarray):
    """CORA's pedestrian model: the input is [u; v], D adds the noise v to the output; array makes
    the matrices (numpy, or torch.tensor)."""
    A = np.eye(4) + 0.01 * np.eye(4, k=2)
    B = np.array([[5e-5, 0, 0, 0], [0, 5e-5, 0, 0], [0.01, 0, 0, 0], [0, 0.01, 0, 0]])
    C = np.eye(2, 4)
    D = np.eye(2, 4, k=2)
    return cora.dynamics.LinearSysDT(array(A), 0.01, B=array(B), C=array(C), D=array(D))


def pedestrian_suite(rng):
    """Two test cases of three realizations and four time points from random inputs in U."""
    sys = pedestrian()
    u = rng.normal(size=(2, 4, 4))
    x0 = 0.1 * rng.normal(size=(2, 4))
    ys = [np.asarray(sys.simulate(x0, 0.03, u=u + 0.2 * rng.uniform(-1, 1, u.shape)).y)[:, 0]
          for _ in range(3)]
    return cora.dynamics.Trajectory(u=u, x=x0[:, None, None], y=np.stack(ys, 1), time_step=0.01), sys


def estimate(array=np.asarray):
    """The estimates of CORA's tests: unit generators and a diagonal one."""
    G = np.vstack([np.eye(4), np.ones((1, 4))])
    return (cora.sets.Zonotope(array(np.zeros(4)), array(G)),
            cora.sets.Zonotope(array(np.zeros(4)), array(G)))


def box(c, r):
    """The box of center c and radius r as a zonotope of dimension 2."""
    return cora.sets.Zonotope(np.array(c), r * np.eye(2))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
