"""test_hybrid_automaton - the hybrid automaton classes in Python: a bouncing ball through the bindings.
"""

# Authors:       Claude Opus 5.5
# Written:       09-November-2026
# Last update:   11-December-2026
# Reviewed:      ---

# CORA authors: Mark Wetzlinger, Matthias Althoff, Niklas Kochdumper, Stefan Liu, Viktor Kotsev
# CORA: hybridDynamics/@linearReset/linearReset.m
# CORA: hybridDynamics/@linearReset/evaluate.m
# CORA: hybridDynamics/@transition/transition.m
# CORA: hybridDynamics/@location/location.m
# CORA: hybridDynamics/@hybridAutomaton/hybridAutomaton.m
# CORA: hybridDynamics/@hybridAutomaton/reach.m
# CORA: hybridDynamics/@location/reach.m
# CORA: hybridDynamics/@location/potInt.m
# CORA: hybridDynamics/@location/potOut.m
# CORA: hybridDynamics/@location/guardIntersect.m
# CORA: hybridDynamics/@location/guardIntersect_zonoGirard.m
# CORA: hybridDynamics/@location/guardIntersect_nondetGuard.m
# CORA: hybridDynamics/@location/guardIntersect_conZonotope.m
# CORA: hybridDynamics/@location/guardIntersect_hyperplaneMap.m
# CORA: hybridDynamics/@location/guardIntersect_pancake.m
# CORA: hybridDynamics/@location/guardIntersect_polytope.m
# CORA: hybridDynamics/@location/calcBasis.m
# CORA: hybridDynamics/@location/checkFlow.m
# CORA: contSet/@polytope/and_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest

import cora
import numpy as np


class HybridAutomaton(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_reset_maps_a_box_and_points(self):
        reset = cora.dynamics.LinearReset(np.array([[1.0, 0.0], [0.0, -0.5]]), c=np.array([1.0, 0.0]))
        box = cora.sets.Interval(np.array([0.0, 2.0]), np.array([1.0, 4.0])).zonotope()
        image = reset.evaluate(box).interval()
        np.testing.assert_allclose(image.inf, [1.0, -2.0])
        np.testing.assert_allclose(image.sup, [2.0, -1.0])
        np.testing.assert_allclose(reset.evaluate(np.array([[0.0, 2.0]])), [[1.0, -1.0]])

    def test_the_ball_bounces_with_every_guard_intersection(self):
        HA = ball()
        # each method lets the ball bounce, the first jump between the fastest and slowest drop
        for method, enclose, order in [("zono_girard", ["box"], 0), ("nondet_guard", ["pca"], 0),
                                       ("con_zonotope", ["box", "pca"], 5),
                                       ("polytope", ["box"], 0), ("hyperplane_map", ["box"], 0),
                                       ("pancake", ["box"], 0)]:
            R = HA.reach(DROP, t_final=1.5, time_step=0.01, flow=STANDARD,
                         guard_intersect=method, enclose=enclose, guard_order=order)
            self.assertTrue(R.verified)
            self.assertIsInstance(R.branches[0], cora.dynamics.ReachSetSet)
            self.assertGreaterEqual(len(R.branches), 3, method)
            lo, hi = R.branches[1].time_point_times[0]
            self.assertLessEqual(lo, math.sqrt(2 / G))
            self.assertGreaterEqual(hi, math.sqrt(2 * 1.2 / G))

    def test_an_own_guard_intersection(self):
        # the box of all sets, and what the method is given
        HA, seen = ball(), []

        def whole(sets, guard, crossing):
            seen.append((len(sets), guard.dim, crossing.location.name, crossing.input.dim))
            box = sets[0].interval()
            for S in sets[1:]:
                box = box.unite(S.interval())
            return box.zonotope()
        options = {"t_final": 0.6, "time_step": 0.01, "flow": STANDARD}
        # 1. by its name and as the function itself, not proven, with the name in the result
        cora.register(cora.dynamics.HybridAutomaton.reach, "whole_box", argument="guard_intersect",
                      replace=True)(whole)
        named = HA.reach(DROP, guard_intersect="whole_box", **options)
        given = HA.reach(DROP, guard_intersect=whole, **options)
        self.assertEqual((named.proven, named.trusted), (False, "whole_box"))
        self.assertEqual((given.proven, given.trusted), (False, "whole"))
        self.assertTrue(seen)
        # 2. the box holds what the cut of the library holds
        usual = HA.reach(DROP, guard_intersect="nondet_guard", **options)
        self.assertEqual(usual.trusted, "")
        inner, outer = (R.branches[1].time_point[0].interval() for R in (usual, named))
        self.assertTrue(np.all(outer.inf <= inner.inf + 1e-9) and np.all(inner.sup <= outer.sup + 1e-9))
        # 3. no set: no jump; a wrong result and an unknown name are refused
        self.assertEqual(len(HA.reach(DROP, guard_intersect=lambda sets, guard: None, **options).branches), 1)
        line = cora.sets.Interval([0.0], [1.0])
        for wrong in (lambda sets, guard: 3, lambda sets, guard: line, "wohle_box"):
            with self.assertRaises(cora.errors.WrongValue):
                HA.reach(DROP, guard_intersect=wrong, **options)

    def test_the_options_of_the_maps_and_the_cut_by_the_invariant(self):
        HA = ball()
        options = {"t_final": 0.6, "time_step": 0.01, "flow": STANDARD}
        R = HA.reach(DROP, guard_intersect="hyperplane_map", guard_options={"guard_order": 3},
                     intersect_invariant=True, **options)
        # the falling speed at the floor, sqrt(2 g h), and 0.75 of it upwards
        box = R.branches[1].time_point[0].interval()
        self.assertLessEqual(box.inf[1], 0.75 * math.sqrt(2 * G))
        self.assertGreaterEqual(box.sup[1], 0.75 * math.sqrt(2 * 1.2 * G))
        # the sets of the first fall end at the floor, without the cut they go below it
        self.assertGreaterEqual(R.branches[0].time_interval[-1].interval().inf[0], -1e-9)
        whole = HA.reach(DROP, guard_intersect="hyperplane_map", **options)
        self.assertLess(whole.branches[0].time_interval[-1].interval().inf[0], -1e-3)
        with self.assertRaises(cora.errors.RedundantNameValuePair):
            HA.reach(DROP, guard_intersect="pancake", guard_options={"order": 3}, **options)

    def test_the_cuts_are_boxed_by_passes_or_by_certificates(self):
        HA = ball()
        # a cut is boxed by passes (fm_passes), by certificates (box "cert"), or by both
        for options in [{"fm_passes": 1}, {"fm_passes": 3}, {"box": "cert"},
                        {"box": "both", "fm_passes": 2}]:
            R = HA.reach(DROP, t_final=1.5, time_step=0.01, flow=STANDARD,
                         guard_intersect="nondet_guard", enclose=["pca"], **options)
            self.assertTrue(R.verified)
            self.assertGreaterEqual(len(R.branches), 3, options)

    def test_specifications_stop_reach(self):
        low = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([1.1]))
        )
        R = ball().reach(DROP, t_final=1.5, time_step=0.01, specs=[(low, [0])])
        self.assertFalse(R.verified)
        # a custom predicate is asked with the sets themselves
        seen = []
        custom = cora.specification.Specification.custom(lambda S: seen.append(S.dim) or True)
        self.assertEqual(custom.type, "custom")
        self.assertTrue(ball().reach(DROP, t_final=0.2, time_step=0.01, specs=[custom]).verified)
        self.assertEqual(set(seen), {2})

    def test_a_flow_of_ones_own_goes_step_by_step(self):
        # a user's flow, which yields the sets of init_reach and post one at a time
        HA = ball()
        own = HA.reach(DROP, t_final=1.5, time_step=0.01, alg="standard",
                       flow=stepwise_standard(time_step=0.01))
        self.assertGreaterEqual(len(own.branches), 3)
        # the ball dropped from (1.1, 0): x = 1.1 - g t^2 / 2, then up with 3/4 of the speed
        impact = np.sqrt(2 * 1.1 / G)
        boxes = [S.interval() for b in own.branches for S in b.time_interval]
        for t in np.linspace(0.0, 0.9, 19):
            if t <= impact:
                state = np.array([1.1 - G * t**2 / 2, -G * t])
            else:
                s, v = t - impact, 0.75 * G * impact
                state = np.array([v * s - G * s**2 / 2, v - G * s])
            # the point lies in the box of one of the sets
            self.assertTrue(
                any(np.all(B.inf - 1e-9 <= state) and np.all(state <= B.sup + 1e-9)
                    for B in boxes), f"t = {t}")
        # as reach of the flow alone its steps are collected: the sets of its own steps
        sys = HA.locations[0].flow
        problem = cora.dynamics.ReachProblem(initial_set=DROP, t_final=0.05)
        R = sys.reach(problem, stepwise_standard(time_step=0.01))
        self.assertEqual(len(R.time_interval), 5)
        # the same steps by hand, over five steps
        options = {"time_step": 0.01, "taylor_terms": 6, "zonotope_order": 20}
        step = sys.init_reach(DROP, **options)
        for S in R.time_interval:
            np.testing.assert_array_equal(S.interval().inf, step.time_interval.interval().inf)
            np.testing.assert_array_equal(S.interval().sup, step.time_interval.interval().sup)
            step = sys.post(step.state, **options)

    def test_a_flow_with_run_only_is_refused(self):
        with self.assertRaisesRegex(cora.errors.WrongValue, "run only.*yield"):
            ball().reach(DROP, t_final=1.0, time_step=0.1, flow=at_once())
        with self.assertRaises(cora.errors.WrongValue):
            ball().reach(DROP, t_final=1.0, time_step=0.1, flow="standard")
        with self.assertRaises(cora.errors.WrongValue):
            ball().reach(DROP, t_final=1.0, time_step=0.1, alg="lin")

    def test_wrong_input_is_refused(self):
        with self.assertRaises(cora.errors.WrongValue):
            ball().reach(DROP, t_final=1.0, time_step=[0.1, 0.1])
        with self.assertRaises(cora.errors.WrongValue):
            ball().reach(DROP, t_final=1.0, time_step=0.1, guard_intersect="levelSet")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

G = 9.81


def ball():
    """x' = v, v' = -g on x >= 0; at x = 0 with v <= 0 the ball bounces, v := -0.75 v."""
    floor = cora.sets.Polytope(np.array([[-1.0, 0.0]]), np.array([0.0]))
    guard = cora.sets.Polytope(
        np.array([[0.0, 1.0]]), np.array([0.0]), np.array([[1.0, 0.0]]), np.array([0.0])
    )
    bounce = cora.dynamics.LinearReset(np.array([[1.0, 0.0], [0.0, -0.75]]))
    flow = cora.dynamics.LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 1)))
    fall = cora.dynamics.Location(
        "fall", floor, [cora.dynamics.Transition(guard, bounce, 0)], flow, np.array([0.0, -G])
    )
    return cora.dynamics.HybridAutomaton("ball", [fall])


DROP = cora.sets.Interval(np.array([1.0, 0.0]), np.array([1.2, 0.0])).zonotope()

STANDARD = cora.dynamics.alg.Standard(taylor_terms=6, zonotope_order=20)


@cora.dynamics.register_algorithm(cora.dynamics.LinearSys.reach, "test_stepwise", replace=True)
def stepwise_standard(sys, problem, time_step: cora.dynamics.TimeStep = 0.01):
    """The steps of alg.Standard one at a time, from init_reach and post."""
    options = {"time_step": time_step, "taylor_terms": 6, "zonotope_order": 20}
    # the input set around 0 and its center as the constant input (a location's B U + c)
    U = problem.input_set
    if U is None:
        step = sys.init_reach(problem.initial_set, **options)
    else:
        step = sys.init_reach(problem.initial_set, U + (-U.center), u_trans=U.center, **options)
    for _ in range(int(problem.t_final / time_step + 1e-9)):
        yield cora.dynamics.Step(time_point=step.time_point, time_interval=step.time_interval,
                                 length=time_step)
        step = sys.post(step.state, **options)


@cora.dynamics.register_algorithm(cora.dynamics.LinearSys.reach, "test_at_once", replace=True)
def at_once(sys, problem, time_step: cora.dynamics.TimeStep = 0.01):
    """All sets at once: no flow."""
    return cora.dynamics.ReachSet(time_interval=[problem.initial_set],
                                  time_point=[problem.initial_set])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
