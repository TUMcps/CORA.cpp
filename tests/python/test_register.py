"""test_register - cora.register for every kind of own method

Run: python3 -m unittest discover -s tests/python"""

# Authors:       Claude Opus 5.6
# Written:       31-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import LinearSys, ReachProblem, ReachSet
from cora.nn import NeuralNetwork
from cora.sets import Zonotope


class Register(unittest.TestCase):
    def test_a_method_of_a_set(self):
        # the operation as the function or as its name; the guarantee is kept
        for operation, name in [(Zonotope.reduce, "reg_a"), ("Zonotope.reduce", "reg_b")]:
            cora.register(operation, name, guarantee="outer")(lambda Z: Z.interval().zonotope())
            self.assertIn(name, cora.choices(Zonotope.reduce, "method").names())
        # a taken name needs replace=True
        with self.assertRaisesRegex(ValueError, "taken"):
            cora.register(Zonotope.reduce, "reg_a")(lambda Z: Z)
        cora.register(Zonotope.reduce, "reg_a", replace=True)(lambda Z: Z)

    def test_an_algorithm(self):
        @cora.register(LinearSys.reach, "reg_stay", replace=True)
        def reg_stay(sys, problem):
            """The initial set for ever."""
            return ReachSet(time_interval=[problem.initial_set], time_point=[problem.initial_set])

        problem = ReachProblem(initial_set=Zonotope([1.0], [[0.5]]), t_final=1.0)
        R = LinearSys(np.array([[0.0]])).reach(problem, reg_stay())
        self.assertEqual((len(R.time_interval), R.proven), (1, False))
        self.assertIn("reg_stay", cora.choices(LinearSys.reach, "alg").names())

    def test_a_backend(self):
        class Arr(np.ndarray):
            """An array type that no other backend owns."""

        @cora.register(cora.backend, "reg_numpy", replace=True)
        class RegNumpy(cora.ArrayApiBackend):
            """numpy under another type."""
            xp = np
            array_type = Arr

        self.assertIn("reg_numpy", cora.choices("backend", "spec").names())

    def test_a_strategy(self):
        # the option says which kind; without one the error lists them
        cora.register(NeuralNetwork.verify, "reg_none", "falsification_method")(lambda task: None)
        with self.assertRaisesRegex(ValueError, "falsification_method, bounding_method"):
            cora.register(NeuralNetwork.verify, "reg_none")

    def test_refused(self):
        # an operation without a choice, a built-in name
        with self.assertRaises(ValueError):
            cora.register(Zonotope.interval, "reg_x")(lambda Z: Z)
        with self.assertRaisesRegex(ValueError, "built in"):
            cora.register(Zonotope.reduce, "girard", replace=True)(lambda Z: Z)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
