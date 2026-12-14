"""test_layer_pairs - a network's list of layers, kept as given and evaluated as pairs, in Python.

The network keeps its layers as given (`layers`, each an object of its class, a gather's too) and
evaluates them as the pairs (linear map, activation) of C++ (tests/nn/layer/test_layer_pairs.cpp):
the same network as its pairs written out; the size of an activation at the start; the refusals.
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# CORA.cpp only: CORA stores the layers as written; this port stores the pairs (#484)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.nn import Composite, Gather, Layer, Linear, NeuralNetwork, ReLU, Sigmoid, Softmax, Tanh


A = ([[1.0, -1.0], [0.5, 2.0]], [0.25, -0.5])
B = ([[2.0, 1.0], [-1.0, 0.5]], [0.5, 0.0])


class Pairs(unittest.TestCase):
    def test_the_layers_as_given(self):
        # each layer an object of its class, in the order given; (W, b) is a Linear
        net = NeuralNetwork([A, ReLU(), Linear(*B), Softmax()])
        self.assertEqual([type(layer) for layer in net.layers], [Linear, ReLU, Linear, Softmax])
        np.testing.assert_array_equal(net.layers[0].W, A[0])
        np.testing.assert_array_equal(net.layers[2].b, B[1])
        self.assertEqual([type(layer) for layer in NeuralNetwork([A, B]).layers], [Linear, Linear])
        self.assertEqual(NeuralNetwork([A, Tanh()]).layers[1].name, "tanh")
        self.assertEqual(NeuralNetwork([Sigmoid(2), A]).layers[0].size, 2)
        # a gather has no matrix: its W is None, and the list reads without an error
        gather = NeuralNetwork([Gather([1, 0], 2, [0.0, 0.0]), ReLU()]).layers[0]
        self.assertIsInstance(gather, Gather)
        self.assertIsInstance(gather, Layer)
        self.assertIsNone(gather.W)
        # a network built from its pairs lists each map and its activation
        rand = NeuralNetwork.random(inputs=2, outputs=1, layers=2, hidden=3, activation=Tanh())
        self.assertEqual([type(layer) for layer in rand.layers], [Linear, Tanh, Linear, Tanh])
        # (W, b) is the short form of Linear(W, b)
        x = np.array([0.3, -0.7])
        np.testing.assert_array_equal(NeuralNetwork([Linear(*A), ReLU()]).evaluate(x),
                                      NeuralNetwork([A, ReLU()]).evaluate(x))

    def test_the_same_network_as_the_pairs(self):
        lst = NeuralNetwork([Sigmoid(2), A, ReLU(), B, Tanh(), Tanh()])
        # its pairs written out: an identity map before an activation without a map
        eye = Linear(np.eye(2), np.zeros(2))
        pairs = NeuralNetwork([eye, Sigmoid(), A, ReLU(), B, Tanh(), eye, Tanh()])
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
