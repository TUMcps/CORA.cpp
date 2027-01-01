"""test_hybrid_automaton_identify - simulate, identify and best_initial_location in Python.

The bindings forward: the bouncing ball simulated exactly over its bounces, a run that leaves its
invariant without a guard stopped, the ball identified from exact runs (one location, its flow and
reset), the start location a run is best simulated from, and the options of identify refused.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       30-November-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Matthias Althoff
# CORA: hybridDynamics/@hybridAutomaton/simulate.m
# CORA: hybridDynamics/@hybridAutomaton/identify.m
# CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTreeLearning.m
# CORA: hybridDynamics/@hybridAutomaton/bestInitialMode.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Simulate(unittest.TestCase):
    # the ball is exact over its bounces
    def test_the_ball(self):
        runs = ball().simulate(np.array([1.0, 0.0]), 2.0, time_step=0.01)
        x = np.asarray(runs.x)[0, 0]
        np.testing.assert_allclose(x, ball_run(1.0, 0.0, 0.01, 201), atol=1e-7)
        self.assertTrue(np.all(np.asarray(runs.locations) == 0))

    # a run without a guard stops
    def test_a_run_stops(self):
        fall = cora.dynamics.Location(
            "fall",
            cora.sets.Polytope(np.array([[-1.0, 0.0]]), np.array([0.0])),
            [],
            cora.dynamics.LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 1))),
            np.array([0.0, -G]),
        )
        runs = cora.dynamics.HybridAutomaton("drop", [fall]).simulate(
            np.array([1.0, 0.0]), 1.0, time_step=0.1)
        self.assertTrue(np.isnan(np.asarray(runs.x)[0, 0, -1]).all())
        self.assertEqual(np.asarray(runs.locations)[0, -1], -1)


class Identify(unittest.TestCase):
    # the ball from exact runs
    def test_the_ball(self):
        x0 = [(1.2, 0.5), (1.5, -0.3), (1.8, 0.8), (1.1, -0.6), (1.6, 0.0), (1.9, 0.4)]
        x = np.stack([ball_run(h, v, 0.01, 201) for h, v in x0])
        HA = cora.dynamics.HybridAutomaton.identify(cora.dynamics.Trajectory(x=x[:, None], time_step=0.01))
        self.assertEqual(len(HA.locations), 1)
        L = HA.locations[0]
        np.testing.assert_allclose(np.asarray(L.flow.A), [[0, 1], [0, 0]], atol=1e-6)
        np.testing.assert_allclose(np.asarray(L.c), [0, -G], atol=1e-6)
        self.assertEqual(HA.best_initial_location(x[0], 0.01), 0)
        with self.assertRaises(cora.CORAError):
            cora.dynamics.HybridAutomaton.identify(cora.dynamics.Trajectory(x=x[:, None], time_step=0.01),
                                          max_locations=0)

    def test_the_decision_tree(self):
        x = np.stack([ball_run(h, v, 0.01, 201) for h, v in ((1.0, 0.0), (1.5, -1.0), (0.8, 1.0))])
        data = cora.dynamics.Trajectory(x=x[:, None], time_step=0.01)
        HA = cora.dynamics.HybridAutomaton.identify(data, surfaces="decision_tree", depth=4, min_gini=0.1)
        self.assertGreaterEqual(len(HA.locations), 1)
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.HybridAutomaton.identify(data, surfaces="tree")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

G = 9.81


def ball():
    """x' = v, v' = -g on x >= 0; at x = 0 with v <= 0 the ball bounces, v := -0.75 v."""
    floor = cora.sets.Polytope(np.array([[-1.0, 0.0]]), np.array([0.0]))
    guard = cora.sets.Polytope(np.array([[0.0, 1.0]]), np.array([0.0]), np.array([[1.0, 0.0]]),
                          np.array([0.0]))
    bounce = cora.dynamics.LinearReset(np.array([[1.0, 0.0], [0.0, -0.75]]))
    flow = cora.dynamics.LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 1)))
    return cora.dynamics.HybridAutomaton("ball", [cora.dynamics.Location("fall", floor,
                                                       [cora.dynamics.Transition(guard, bounce, 0)], flow,
                                                       np.array([0.0, -G]))])


def ball_run(h, v, dt, K):
    """The exact run of the ball from (h, v) at the times k dt, k < K: (K, 2)."""
    out, t0 = [], 0.0
    for k in range(K):
        t = k * dt
        while True:
            th = (v + np.sqrt(v * v + 2 * G * h)) / G      # the time of the next bounce
            if t0 + th > t:
                break
            v, h, t0 = -0.75 * (v - G * th), 0.0, t0 + th
        s = t - t0
        out.append([h + v * s - G / 2 * s * s, v - G * s])
    return np.array(out)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
