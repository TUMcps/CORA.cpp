"""test_verify_strategies - own attacks, boundings and heuristics of the network verifier

y = x_0 + x_1 on the box [-1, 1]^2: at most 2, reached at the corner (1, 1).
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import unittest

import cora
import numpy as np
from cora.nn import NeuralNetwork, NnVerifyOptions, ReLU


def network():
    """y = max(x_0 + x_1, 0)."""
    return NeuralNetwork([(np.array([[1.0, 1.0]]), np.zeros(1)), ReLU(),
                          (np.array([[1.0]]), np.zeros(1))])


def run(threshold, **options):
    """The verdict on the unsafe set y >= threshold."""
    return network().verify(-np.ones((1, 2)), np.ones((1, 2)), [0], np.array([[[-1.0]]]),
                            np.array([[-float(threshold)]]), 5.0, NnVerifyOptions(**options))


class Strategies(unittest.TestCase):
    def test_every_point_of_an_attack_is_checked(self):
        seen = []

        @cora.register(cora.nn.NeuralNetwork.verify, "py-corner", "falsification_method")
        def corner(task):
            seen.append((task.seconds, np.asarray(task.lo).tolist(), task.poly_case))
            return np.array([[0.0, 0.0], np.asarray(task.hi)[0]])

        out = run(1.5, falsification_method="py-corner")
        self.assertEqual((out["status"], out["x"]), ("sat", [1.0, 1.0]))
        self.assertTrue(0 < seen[0][0] <= 5.0)
        self.assertEqual(seen[0][1:], ([[-1.0, -1.0]], [0]))
        # wrong points: no counterexample, the bounding of the library decides
        out = run(2.5, falsification_method="py-corner")
        self.assertEqual((out["status"], out["trusted"]), ("unsat", ""))

    def test_an_own_bounding_is_named_as_trusted(self):
        cora.register(cora.nn.NeuralNetwork.verify, "py-yes", "bounding_method")(lambda task: "unsat")
        cora.register(cora.nn.NeuralNetwork.verify, "py-none", "falsification_method")(lambda task: None)
        own = {"bounding_method": "py-yes", "falsification_method": "py-none"}
        out = run(2.5, **own)
        self.assertEqual((out["status"], out["trusted"]), ("unsat", "py-yes"))
        # it may be wrong, which is why the result names it
        self.assertEqual(run(1.5, **own)["trusted"], "py-yes")
        cora.register(cora.nn.NeuralNetwork.verify, "py-yes", "bounding_method")(lambda task: "sure")
        with self.assertRaisesRegex(ValueError, "unsat"):
            run(2.5, **own)

    def test_heuristics(self):
        calls = []

        @cora.register(cora.nn.NeuralNetwork.verify, "py-second", "input_split_heuristic")
        def second(lo, hi):
            calls.append(len(lo))
            return [1] * len(lo)

        out = run(2.0001, bounding_method="zonotope", input_split_heuristic="py-second",
                  falsification_method="center")
        self.assertEqual(out["status"], "unsat")

        # one score per neuron, and nothing else
        @cora.register(cora.nn.NeuralNetwork.verify, "py-width", "neuron_split_heuristic")
        def width(l, u, er, sens, grad):
            self.assertIsNone(grad)
            return np.asarray(u) - np.asarray(l)

        out = run(2.0001, bounding_method="conzonotope", neuron_split_heuristic="py-width")
        self.assertEqual(out["status"], "unsat")

    def test_names(self):
        kinds = cora.nn.verify_strategies()
        self.assertIn("pgd", kinds["attacks"])
        # a name of the library is refused
        with self.assertRaisesRegex(ValueError, "library"):
            cora.register(cora.nn.NeuralNetwork.verify, "pgd", "falsification_method")(lambda task: None)
        with self.assertRaisesRegex(ValueError, "library"):
            cora.register(cora.nn.NeuralNetwork.verify, "zonotope", "bounding_method")(lambda task: "unsat")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "the ONNX reader needs torch")
    def test_the_result_of_verify_says_so(self):
        from cora.nn.verify import VerifyResult

        self.assertEqual(VerifyResult("unsat", stats={"trusted": "py-yes"}).trusted, "py-yes")
        self.assertEqual(VerifyResult("unsat").trusted, "")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
