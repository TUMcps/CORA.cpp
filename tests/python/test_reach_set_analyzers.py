"""test_reach_set_analyzers - the analyzers of propositions on reachable sets and simulations in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Benedikt Seidl, Florian Lercher
# CORA: specification/reachSetAnalyzer.m:reachSetAnalyzer
# CORA: specification/reachSetAnalyzer.m:analyzeTimeInterval
# CORA: specification/reachSetAnalyzer.m:signals
# CORA: specification/reachSetAnalyzer.m:analyzeSingle
# CORA: specification/reachSetAnalyzer.m:analyze
# CORA: specification/trajectoryAnalyzer.m:trajectoryAnalyzer
# CORA: specification/trajectoryAnalyzer.m:analyze
# CORA: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
# CORA: specification/onlineReachSetAnalyzer.m:observeSet
# CORA: specification/onlineReachSetAnalyzer.m:getVerdict
# CORA: specification/onlineReachSetAnalyzer.m:forcePropagation
# CORA: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
# CORA: specification/onlineAnalyzerNode.m:addChild
# CORA: specification/onlineAnalyzerNode.m:addParent
# CORA: specification/onlineAnalyzerNode.m:observeSet
# CORA: specification/onlineAnalyzerNode.m:propagate
# CORA: specification/onlineAnalyzerNode.m:setPropagated
# CORA: specification/onlineAnalyzerNode.m:toStr

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest

import cora
import numpy as np


sp = cora.specification
K = sp.Kleene
V = sp.FourValued


def halfspace(a, c):
    """The halfspace a x <= c as a proposition."""
    return sp.AtomicProposition(cora.sets.Polytope(np.array([a], dtype=float), np.array([c], dtype=float)))


# the offline analyzers: reachable sets and trajectories
class ReachSetAnalyzers(unittest.TestCase):
    def test_cora_case(self):
        # cora case
        a = sp.ReachSetAnalyzer({"p1": halfspace([0, 1], 3), "p2": halfspace([1, 1], 5)}, 10)
        for k in range(9):
            lo = 0.5 * k
            a.analyze_time_interval(cora.sets.Interval(np.array([lo, lo]), np.array([lo + 1, lo + 1])), 0,
                                    sp.StlInterval(k, k + 2.0))
        s = a.signals()
        np.testing.assert_allclose(s["p1"].time, [5, 8, 10])
        self.assertEqual(list(s["p1"].value), [K.true_, K.unknown, K.false_])
        self.assertEqual(sorted(a.aps), ["p1", "p2"])
        self.assertEqual(a.masks, {})

    def test_reach_set(self):
        # reach set
        G = 0.1 * np.eye(2)
        sets = [cora.sets.Zonotope(np.array([0.0, float(k)]), G) for k in range(4)]
        R = cora.dynamics.ReachSet(time_interval=sets, time_step=0.5)
        a = sp.ReachSetAnalyzer({"p": halfspace([0, 1], 1.5)}, 2)
        paths = a.analyze([R])
        self.assertEqual(len(paths), 1)
        np.testing.assert_allclose(paths[0]["p"].time, [1, 2])
        a.analyze_single(R)
        self.assertEqual(list(a.signals()["p"].value), [K.true_, K.false_])
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            sp.ReachSetAnalyzer({"p": halfspace([0, 1], 1.5)}, -1)

    def test_trajectory(self):
        # trajectory
        x = np.array([[1.1 * l, float(l)] for l in range(1, 10)]).reshape(1, 1, 9, 2)
        traj = cora.dynamics.Trajectory(x=x, t=list(range(9)))
        a = sp.TrajectoryAnalyzer({"p1": halfspace([0, 1], 7), "p2": halfspace([1, 1], 9)}, traj)
        s = a.analyze()
        np.testing.assert_allclose(s["p1"].time, [7, 8])
        self.assertEqual(list(s["p2"].value), [True, False])
        self.assertEqual(a.trajectory.num_steps, 9)


class OnlineAnalyzers(unittest.TestCase):
    def box(self, c1, c2):
        return cora.sets.Zonotope(np.array([c1, c2]), 0.25 * np.eye(2))

    def test_cora_cases(self):
        # cora cases
        x = sp.StlExpr.variables("x", 2)
        ap1 = x[0] < 6.0
        a = sp.OnlineReachSetAnalyzer(ap1.finally_(sp.StlInterval(0, 1)), 3)
        a.observe_set(self.box(5, 11), sp.StlInterval(0, 1, True, False), 0)
        self.assertEqual(a.get_verdict(), V.inconclusive)
        a.force_propagation()
        self.assertEqual(a.get_verdict(), V.true_)
        self.assertEqual(a.num_observations, 1)
        u = sp.OnlineReachSetAnalyzer(ap1.until((x[1] > 10.0).globally(sp.StlInterval(0, 2, False)),
                                                sp.StlInterval(0, math.inf)))
        for k, (c1, c2) in enumerate([(5, 11), (5, 10), (7, 11), (6, 11)]):
            u.observe_set(self.box(c1, c2), sp.StlInterval(k, k + 1.0, True, False))
        self.assertEqual(u.get_verdict(), V.true_)
        self.assertEqual(u.nodes[0].type, sp.OnlineNodeType.until)
        self.assertGreater(len(u.leaves), 0)

    def test_node(self):
        # node
        n = sp.OnlineAnalyzerNode(sp.OnlineNodeType.not_, 1, [0])
        n.add_child(2)
        n.add_parent(3)
        self.assertEqual(n.children, [2])
        self.assertEqual(n.parents, [0, 3])
        c = n.propagate([sp.FourValuedSignal.uniform_signal(V.true_)], sp.StlInterval())
        self.assertEqual(c.upper, math.inf)
        self.assertEqual(n.signal.at(1.0), V.false_)
        n.set_propagated(0, sp.StlInterval(0, 1))
        self.assertEqual(str(n), "~")
        p = sp.OnlineAnalyzerNode(sp.OnlineNodeType.ap, 1, [0], ap=halfspace([1, 0], 1))
        box = cora.sets.Interval(np.array([0.0, 0.0]), np.array([0.5, 0.5]))
        p.observe_set(box, sp.StlInterval(0, 1), 0, False)
        self.assertEqual(p.signal.at(0.5), V.true_)
        self.assertEqual(p.to_string(), "AP")
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            sp.OnlineAnalyzerNode(sp.OnlineNodeType.until, 0, [-1])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
