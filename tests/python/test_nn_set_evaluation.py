"""test_nn_set_evaluation - the network on Taylor models and constrained zonotopes.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.6, Claude Sonnet 5.6
# Written:       23-November-2026
# Last update:   31-December-2026
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner, Laura Luetzow
# CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateTaylm.m
# CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateConZonotope.m
# CORA: nn/@neuralNetwork/explain.m
# CORA: nn/@neuralNetwork/computeFGSMAttack.m
# CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
# CORA: nn/@neuralNetwork/backpropZonotopeBatch_.m
# CORA: nn/layers/nonlinear/@nnActivationLayer/backpropZonotopeBatch.m
# CORA: nn/@neuralNetwork/generateRandom.m
# CORA: nn/@neuralNetwork/initWeights.m
# CORA: nn/@neuralNetwork/castWeights.m
# CORA: nn/@neuralNetwork/copyNeuralNetwork.m
# CORA: nn/@neuralNetwork/getOrderPattern.m
# CORA: nn/@neuralNetwork/resetApproxOrder.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import copy
import unittest

import cora
import numpy as np
from cora.nn import Linear, NeuralNetwork, ReLU, Tanh


def network(activation):
    """Two inputs, a layer of three with the activation (a layer object), an output of two."""
    return NeuralNetwork([
        Linear([[1.0, -2.0], [0.5, 1.5], [-1.0, 1.0]], [0.1, -0.2, 0.3]),
        activation,
        Linear([[1.0, 1.0, -1.0], [0.5, -1.0, 2.0]], [0.0, 0.2]),
    ])


# the three operations
class SetEvaluation(unittest.TestCase):
    def test_taylm_contains_the_outputs(self):
        # the interval of the inputs as models, and the models of the outputs
        nn = network(Tanh())
        x = cora.sets.Taylm.from_interval(cora.sets.Interval(np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
        y = nn.evaluate_taylm(x, poly_method="regression", orders=[[2], None])
        for a in np.linspace(-1, 1, 5):
            for b in np.linspace(-1, 1, 5):
                out = nn.evaluate(np.array([a, b]))
                for k in range(2):
                    lo, hi = y[k].bounds()
                    self.assertTrue(lo - 1e-12 <= out[k] <= hi + 1e-12)

    # the outputs of points of a constrained set lie in the output set
    def test_con_zonotope_contains_the_outputs(self):
        nn = network(ReLU())
        c = np.array([0.2, -0.1])
        G = np.array([[1.0, 0.5], [-0.5, 1.0], [0.3, 0.2]])
        X = cora.sets.ConZonotope(c, G, np.array([[1.0, 1.0, 0.0]]), np.array([0.5]))
        for approx in (True, False):
            Y = nn.evaluate(X, bound_approx=approx)
            for x1 in np.linspace(-0.5, 1.0, 7):
                p = c + np.array([x1, 0.5 - x1, 0.4]) @ G
                self.assertTrue(Y.contains(nn.evaluate(p)))

    # a polynomial zonotope through a gather or a convolution raises an error
    def test_unknown_keywords_are_refused(self):
        # every function with the options names a wrong keyword, CORA's spelling too
        nn = network(ReLU())
        Z = cora.sets.Zonotope(np.zeros(2), 0.1 * np.eye(2))
        calls = [
            lambda **kw: nn.evaluate(Z, **kw),
            lambda **kw: nn.evaluate(cora.sets.PolyZonotope(Z), **kw),
            lambda **kw: nn.evaluate(np.zeros(2), **kw),
            lambda **kw: nn.evaluate_taylm([], **kw),
            lambda **kw: nn.evaluate_with_input(Z, **kw),
            lambda **kw: nn.approx_errors(cora.sets.PolyZonotope(Z), **kw),
        ]
        for call in calls:
            for keyword in ("add_approx_error_to_GI", "reuse_bounds", "maxpool_type", "poly_metod"):
                with self.assertRaises(cora.errors.RedundantNameValuePair) as caught:
                    call(**{keyword: 1})
                self.assertIn(f"unknown keyword '{keyword}'", str(caught.exception))
                self.assertIn("poly_method, regression_error", str(caught.exception))
        # a known one is taken
        self.assertEqual(nn.evaluate(Z, poly_method="regression", num_generators=20).dim, 2)

    def test_a_poly_zonotope_through_a_plan_is_that_through_its_matrix(self):
        P = cora.sets.PolyZonotope(np.zeros(2), np.eye(2), np.zeros((0, 2)), [[1, 0], [0, 1]], [1, 2])
        gather = cora.nn.Gather([1, 0], 2, np.zeros(2))
        conv = cora.nn.Conv2d(np.ones((1, 1, 1, 1)), np.zeros(2), [1, 1, 2])
        for layer, W in ((gather, np.eye(2)[::-1]), (conv, np.eye(2))):
            Y = NeuralNetwork([layer, ReLU()]).evaluate(P)
            V = NeuralNetwork([(W, np.zeros(2)), ReLU()]).evaluate(P)
            np.testing.assert_allclose(Y.center, V.center)

    # the explanation of a linear classifier, and the attack that moves each input by epsilon
    def test_explain(self):
        nn = cora.nn.NeuralNetwork([([[3.0, 0.5, 0.1], [0.0, 0.0, 0.0]], [0.0, 0.0])])
        x = np.array([1.0, 1.0, 1.0])
        freed, order, times = nn.explain(x, 0, 1.2)
        self.assertEqual((list(freed), list(order)), ([2, 1], [2, 1, 0]))
        self.assertEqual(len(times), 3)
        freed, _, _ = nn.explain(x, 0, 1.2, method="abstract+refine", refine_steps=[1.0])
        self.assertEqual(list(freed), [2, 1])
        z = nn.compute_fgsm_attack([[1.0, 1.0, 1.0]], [[1.0, 0.0]], 0.25, mask=[1.0, 0.0, 1.0])
        np.testing.assert_allclose(z, [[0.75, 1.0, 0.75]])
        with self.assertRaisesRegex(Exception, "class below"):
            nn.explain(x, 5, 1.2)

    # the gradients of a loss at batched zonotopes, a random network, drawn weights and a cast
    def test_batch_backprop_and_utilities(self):
        nn = cora.nn.NeuralNetwork.random(inputs=3, outputs=2, layers=2, hidden=4, activation=cora.nn.Tanh())
        self.assertEqual(len(nn.order_pattern()), 2)
        c = np.array([[0.1, -0.2, 0.3]])
        G = 0.05 * np.ones((1, 3, 3))
        yc, yG, _ = nn.evaluate_zonotope_batch(c, G)
        gc, gG = nn.backprop_zonotope_batch(c, G, np.ones_like(yc), np.ones_like(yG), exact=True)
        self.assertEqual((np.asarray(gc).shape, np.asarray(gG).shape), ((1, 3), (1, 3, 3)))
        fresh = nn.init_weights("glorot", 2)
        self.assertEqual(fresh.input_dim, nn.input_dim)
        self.assertFalse(np.allclose(fresh.evaluate(c), nn.evaluate(c)))
        copied = copy.copy(nn)
        np.testing.assert_allclose(copied.evaluate(c), nn.evaluate(c))
        single = nn.to("float32")
        self.assertEqual(single.input_dim, nn.input_dim)
        with self.assertRaisesRegex(Exception, "dtype"):
            nn.to("float16")


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
