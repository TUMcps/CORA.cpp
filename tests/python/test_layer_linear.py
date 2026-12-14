"""test_layer_linear - the linear layer classes of cora.nn (CORA's linear layers), in Python.
"""

# Authors:       Claude Sonnet 5.5
# Written:       23-November-2026
# Last update:   14-December-2026
# Reviewed:      ---

# CORA authors: Tobias Ladner, Lukas Koller
# CORA: nn/layers/nnLayer.m
# CORA: nn/layers/linear/nnConvTranspose2DLayer.m
# CORA: nn/layers/other/nnReshapeLayer.m
# CORA: nn/layers/linear/nnLinearLayer.m
# CORA: nn/layers/linear/nnIdentityLayer.m
# CORA: nn/layers/linear/nnElementwiseAffineLayer.m
# CORA: nn/layers/linear/nnBatchNormLayer.m
# CORA: nn/layers/linear/nnAvgPool2DLayer.m
# CORA: nn/layers/linear/nnLipConstrLinearLayer.m
# CORA: nn/@neuralNetwork/getNumNeurons.m
# CORA: nn/@neuralNetwork/getNumParams.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest

import cora
import numpy as np


def run(layer, x):
    """The network of one layer without activation on the point x."""
    net = cora.nn.NeuralNetwork([layer])
    return np.asarray(net.evaluate(np.asarray(x, dtype=float)))


# the layers on points, by the definitions of CORA's layers
class LinearLayers(unittest.TestCase):
    # a ConvTranspose of a 2 x 2 input of ones by a 2 x 2 kernel of ones overlaps in the middle
    def test_conv_transpose_and_reshape(self):
        layer = cora.nn.ConvTranspose2d(np.ones((1, 1, 2, 2)), np.zeros(9), [1, 3, 3])
        np.testing.assert_allclose(run(layer, np.ones(4)), [1, 2, 1, 2, 4, 2, 1, 2, 1])
        # a reshape of a 2 x 3 matrix to its transpose is a gather
        reshape = cora.nn.Gather([0, 3, 1, 4, 2, 5], 6, np.zeros(6))
        np.testing.assert_allclose(run(reshape, np.arange(6.0)), [0, 3, 1, 4, 2, 5])

    def test_identity_and_elementwise_affine(self):
        np.testing.assert_allclose(run(cora.nn.Identity(3), [1.0, -2.0, 3.0]), [1.0, -2.0, 3.0])
        layer = cora.nn.ElementwiseAffine([2.0, -1.0, 0.5], [1.0], 3)
        np.testing.assert_allclose(run(layer, [1.0, -2.0, 3.0]), [3.0, 3.0, 2.5])

    def test_batch_norm_inference(self):
        # two channels of two pixels, the folded map against the three steps
        eps = 1e-5
        layer = cora.nn.BatchNorm([2.0, 1.0], [0.5, -1.0], [1.0, 0.0], [3.0, 1.0], [2, 1, 2], epsilon=eps)
        f0, f1 = 2.0 / math.sqrt(3.0 + eps), 1.0 / math.sqrt(1.0 + eps)
        want = [0.5, 3.0 * f0 + 0.5, 2.0 * f1 - 1.0, -2.0 * f1 - 1.0]
        np.testing.assert_allclose(run(layer, [1.0, 4.0, 2.0, -2.0]), want, atol=1e-12)

    def test_average_pooling(self):
        layer = cora.nn.AvgPool2d((2, 2), [1, 2, 4])
        np.testing.assert_allclose(run(layer, [1, 2, 5, 6, 3, 4, 7, 8]), [2.5, 6.5])

    def test_lipschitz_constrained_layer_and_counts(self):
        # row 0 has the absolute sum 4 above lambda 2: halved
        layer = cora.nn.LipConstrLinear([[3.0, -1.0], [0.25, 0.25]], [4.0, 1.0], lambda_=2.0)
        np.testing.assert_allclose(run(layer, [1.0, 1.0]), [3.0, 1.5])
        net = cora.nn.NeuralNetwork([cora.nn.Linear([[3.0, -1.0], [0.25, 0.25]], [4.0, 1.0]), cora.nn.ReLU(),
                                     ([[1.0, 2.0]], [0.0])])
        self.assertEqual(list(net.num_neurons()), [2, 2, 1])
        self.assertEqual(net.num_params(), 9)

    def test_wrong_input_is_refused(self):
        with self.assertRaisesRegex(Exception, "pool size"):
            run(cora.nn.AvgPool2d((0, 2), [1, 2, 4]), [0.0] * 8)
        with self.assertRaisesRegex(Exception, "bias"):
            cora.nn.Linear(np.ones((2, 2)), np.zeros(3))

    def test_a_convolution_takes_the_attributes_by_keyword(self):
        # a 2 x 2 kernel of ones with stride 2 sums each window of a 1 x 4 x 4 image
        conv = cora.nn.Conv2d(np.ones((1, 1, 2, 2)), np.zeros(4), [1, 4, 4], stride=(2, 2))
        img = np.arange(16.0)
        want = img.reshape(2, 2, 2, 2).sum(axis=(1, 3)).reshape(-1)
        np.testing.assert_allclose(run(conv, img), want)
        # the padding widens the output: a 1 x 1 kernel of a 1 x 2 x 2 image padded by one is 4 x 4
        padded = cora.nn.Conv2d(np.ones((1, 1, 1, 1)), np.zeros(16), [1, 2, 2], pads=(1, 1, 1, 1))
        self.assertEqual(run(padded, np.ones(4)).shape, (16,))
        self.assertEqual(conv.outputs(), 4)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
