"""test_layer_pairs - a network's list of layers as its pairs (linear map, activation), in Python.

The rules of the normalization as in C++ (tests/nn/layer/test_layer_pairs.cpp): a linear layer and
an activation are one pair, two linear layers get the identity between them, an activation without a
linear layer before it gets the identity map, a softmax adds its pairs; the size of an activation at
the start; the same network as the lowered pairs; the refusals.
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: CORA stores the layers as written; this port stores the pairs (#484)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.nn import Composite, Linear, NeuralNetwork, ReLU, Sigmoid, Softmax, Tanh
from cora.nn.onnx_network import network_of


A = ([[1.0, -1.0], [0.5, 2.0]], [0.25, -0.5])
B = ([[2.0, 1.0], [-1.0, 0.5]], [0.5, 0.0])


class Pairs(unittest.TestCase):
    @unittest.skipUnless(hasattr(NeuralNetwork, "activations"), "the pairs' names need a build with torch")
    def test_the_rules(self):
        # a linear layer and an activation are one pair; two linear layers the identity between
        self.assertEqual(list(NeuralNetwork([A, ReLU(), B]).activations), ["relu", "identity"])
        self.assertEqual(list(NeuralNetwork([A, B]).activations), ["identity", "identity"])
        # an activation without a linear layer before it: the identity map
        self.assertEqual(list(NeuralNetwork([A, ReLU(), Tanh()]).activations), ["relu", "tanh"])
        self.assertEqual(list(NeuralNetwork([Sigmoid(2), A]).activations), ["sigmoid", "identity"])
        # a softmax adds its two pairs after the open pair of A
        self.assertEqual(len(NeuralNetwork([A, Softmax()]).activations), 3)
        # (W, b) is the short form of Linear(W, b)
        x = np.array([0.3, -0.7])
        np.testing.assert_array_equal(NeuralNetwork([Linear(*A), ReLU()]).evaluate(x),
                                      NeuralNetwork([A, ReLU()]).evaluate(x))

    def test_the_same_network_as_the_pairs(self):
        lst = NeuralNetwork([Sigmoid(2), A, ReLU(), B, Tanh(), Tanh()])
        pairs = network_of([(np.eye(2), np.zeros(2)), A, B, (np.eye(2), np.zeros(2))],
                           ["sigmoid", "relu", "tanh", "tanh"])
        x = np.array([[0.3, -0.7], [1.5, 2.0]])
        np.testing.assert_array_equal(lst.evaluate(x), pairs.evaluate(x))
        # a composite: the sum of a ReLU path and the input
        net = NeuralNetwork([Composite([[A, ReLU()], []], "add")])
        W, b = np.array(A[0]), np.array(A[1])
        np.testing.assert_allclose(net.evaluate(x[0]), np.maximum(W @ x[0] + b, 0) + x[0], atol=1e-15)

    def test_wrong_lists_are_refused(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([])
        with self.assertRaisesRegex(ValueError, "size"):
            NeuralNetwork([ReLU()])
        with self.assertRaises(ValueError):
            NeuralNetwork([A, ReLU(3)])
        with self.assertRaises(ValueError):
            Composite([[A]], "mean")
        with self.assertRaises(cora.errors.WrongValue):
            NeuralNetwork([A, "relu"])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
