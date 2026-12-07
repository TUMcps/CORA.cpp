"""test_identification - identification of nonlinear systems in Python.

The bindings forward: NonlinearSysDT.identify ("dmd", "opt", "sparse", and templates written in
Python) and NonlinearSys.identify ("opt") recover a system in the span of the templates; a wrong
kind of templates raises.
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contDynamics/@nonlinearSysDT/identify.m
# CORA: contDynamics/@nonlinearSys/identify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class NonlinearIdentify(unittest.TestCase):
    # the discrete-time system is recovered
    def test_discrete_time(self):
        truth = cora.dynamics.NonlinearSysDT(lambda x, u: [0.9 * x[0] + 0.1 * x[1] * x[1] + 0.2 * u[0],
                                                  -0.2 * x[0] * x[1] + 0.8 * x[1]], 2, 0.1, inputs=1)
        T = discrete_runs(truth, np.random.default_rng(2))
        p = np.random.default_rng(3).uniform(-1, 1, (10, 2))
        u = np.random.default_rng(4).uniform(-1, 1, (10, 1))
        for alg, options in (("dmd", {}), ("opt", {}), ("sparse", {"threshold": 1e-3})):
            sys = cora.dynamics.NonlinearSysDT.identify(T, alg, basis="quad", **options)
            np.testing.assert_allclose(np.asarray(sys.next_state(p, u)),
                                       np.asarray(truth.next_state(p, u)), atol=1e-7)
        # templates written in Python
        sys = cora.dynamics.NonlinearSysDT.identify(T, phi=templates)
        np.testing.assert_allclose(np.asarray(sys.next_state(p, u)),
                                   np.asarray(truth.next_state(p, u)), atol=1e-7)
        with self.assertRaises(cora.CORAError):
            cora.dynamics.NonlinearSysDT.identify(T, basis="quartic")

    # the continuous-time system is recovered
    def test_continuous_time(self):
        truth = cora.dynamics.NonlinearSys(field, 2, 1)
        T = continuous_runs(field, np.random.default_rng(5))
        sys = cora.dynamics.NonlinearSys.identify(T, "opt", basis="quad")
        self.assertEqual((sys.dim, sys.input_dim), (2, 1))
        x0 = np.array([[0.3, -0.2]])
        a = np.asarray(sys.simulate(initial_state=x0, input=[0.1], t_final=0.2, time_step=0.01).points())
        b = np.asarray(truth.simulate(initial_state=x0, input=[0.1], t_final=0.2, time_step=0.01).points())
        np.testing.assert_allclose(a, b, atol=1e-5)


def templates(x, u):
    """The templates of the terms of the system: phi written in Python."""
    return [x[0], x[1], x[1] * x[1], x[0] * x[1], u[0]]


def field(x, u):
    """x' = (x2, -x1 - 0.5 x2 + 0.2 x1^2 + u)."""
    return [x[1], -x[0] - 0.5 * x[1] + 0.2 * x[0] * x[0] + u[0]]


def discrete_runs(sys, rng, M=5, K=20):
    """Runs of a discrete-time system from random states under random inputs."""
    x0 = rng.uniform(-1, 1, (M, 2))
    u = rng.uniform(-1, 1, (M, K - 1, 1))
    x = np.asarray(sys.simulate(x0, (K - 1) * 0.1, input_signal=list(u.transpose(1, 0, 2))).points())
    return cora.dynamics.Trajectory(u=u, x=x.transpose(1, 0, 2)[:, None], time_step=0.1)


def continuous_runs(f, rng, M=6, K=40, dt=0.02):
    """Runs of x' = f(x, u) sampled every dt: 20 classical Runge-Kutta steps per sample."""
    x = rng.uniform(-1, 1, (M, 2))
    u = rng.uniform(-0.5, 0.5, (M, 1))

    def g(x):
        return np.array(f([x[:, 0], x[:, 1]], [u[:, 0]])).T

    xs, h = [x], dt / 20
    for _ in range(K - 1):
        for _ in range(20):
            k1 = g(x)
            k2 = g(x + h / 2 * k1)
            k3 = g(x + h / 2 * k2)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + g(x + h * k3))
        xs.append(x)
    U = np.repeat(u[:, None], K - 1, 1)
    return cora.dynamics.Trajectory(u=U, x=np.stack(xs, 1)[:, None], time_step=dt)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
