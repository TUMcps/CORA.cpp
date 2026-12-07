"""test_tensor - cora.Tensor: constructors and elementwise functions as static methods.
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   03-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest

import numpy as np


try:
    import torch
except ImportError:  # numpy-only build: test_numpy.py covers it
    raise unittest.SkipTest("needs torch") from None

import cora
import cora.tensor as tensor_module


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


class Constructors(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("torch"))  # torch is never the default

    def test_a_tensor_is_made_from_data_and_stays_callable(self):
        t = cora.Tensor([[1, 2], [3, 4]])
        self.assertIsInstance(t, torch.Tensor)
        self.assertEqual(t.dtype, torch.float64)
        self.assertEqual(cora.Tensor([1, 2], dtype="float32").dtype, torch.float32)

    def test_ones_zeros_eye_and_randn_are_static_methods_and_functions(self):
        torch.testing.assert_close(cora.Tensor.ones(2, 3), torch.ones(2, 3, dtype=torch.float64))
        torch.testing.assert_close(cora.Tensor.zeros((2, 2)), torch.zeros(2, 2, dtype=torch.float64))
        torch.testing.assert_close(cora.Tensor.eye(3), torch.eye(3, dtype=torch.float64))
        self.assertEqual(tuple(cora.Tensor.randn(4, 2, seed=1).shape), (4, 2))
        torch.testing.assert_close(cora.Tensor.ones(2), cora.Tensor.ones(2))
        torch.testing.assert_close(cora.Tensor.eye(2), cora.Tensor.eye(2))

    def test_the_constructors_follow_the_backend(self):
        self.enterContext(cora.backend("eigen"))
        self.assertIsInstance(cora.Tensor.ones(2, 2), np.ndarray)
        self.assertIsInstance(cora.Tensor.eye(2), np.ndarray)
        self.assertIsInstance(cora.Tensor([1.0, 2.0]), np.ndarray)

    def test_the_device_is_the_one_of_the_backend(self):
        # no GPU needed: the resolved device of a constructor, as the backend names it
        self.assertEqual(cora.current_device(), "cpu")
        with cora.backend("torch:cuda"):
            self.assertEqual(cora.current_device(), "cuda")
            self.assertEqual(tensor_module._device(None), "cuda")
            self.assertEqual(tensor_module._device("cpu"), "cpu")  # an explicit device wins
        with cora.backend("torch:cuda:1"):
            self.assertEqual(cora.current_device(), "cuda:1")
        self.assertEqual(cora.current_device(), "cpu")  # the scope has ended
        self.assertEqual(cora.Tensor.eye(2).device.type, "cpu")
        with cora.backend("eigen"):
            self.assertEqual(cora.current_device(), "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_constructors_create_on_the_device_of_a_cuda_backend(self):
        with cora.backend("torch:cuda"):
            for t in (
                cora.Tensor([1.0]),
                cora.Tensor.eye(2),
                cora.Tensor.zeros(2),
                cora.Tensor.ones(2),
                cora.Tensor.randn(2),
            ):
                self.assertEqual(t.device.type, "cuda")
            self.assertEqual(cora.Tensor.eye(2, device="cpu").device.type, "cpu")
        self.assertEqual(cora.Tensor([1.0]).device.type, "cpu")
        self.assertEqual(cora.Tensor.eye(2).device.type, "cpu")

    def test_a_wrong_dtype_is_described(self):
        with self.assertRaises(ValueError) as caught:
            # an unknown dtype
            cora.Tensor.ones(2, dtype="int8")
        self.assertIn("unknown dtype", str(caught.exception))


class Functions(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("torch"))  # torch is never the default

    def test_functions_of_numbers_and_arrays_need_no_math_or_numpy(self):
        self.assertAlmostEqual(float(cora.Tensor.cos(0.2)), math.cos(0.2))
        self.assertAlmostEqual(float(cora.Tensor.sin(0.2)), math.sin(0.2))
        x = [0.5, 1.0, 2.0]
        for name, f in (("tan", math.tan), ("exp", math.exp), ("log", math.log), ("sqrt", math.sqrt)):
            np.testing.assert_allclose(getattr(cora.Tensor, name)(x).numpy(), [f(v) for v in x])

    def test_a_rotation_matrix_is_built_from_them(self):
        phi = 0.2
        A = cora.Tensor([[cora.Tensor.cos(phi), cora.Tensor.sin(phi)],
                         [-cora.Tensor.sin(phi), cora.Tensor.cos(phi)]])
        np.testing.assert_allclose(A.numpy(), [[math.cos(phi), math.sin(phi)],
                                               [-math.sin(phi), math.cos(phi)]])

    def test_functions_of_the_package_also_take_symbolic_states(self):
        x = cora.tensor.Expr.var(0)
        self.assertAlmostEqual(cora.tensor.sin(x).eval([0.3]), math.sin(0.3))
        self.assertAlmostEqual(float(cora.tensor.sin(0.3)), math.sin(0.3))
        # the inverse and hyperbolic functions too, and numbers still follow the backend
        for name, f in [("tan", math.tan), ("log", math.log), ("asin", math.asin),
                        ("acos", math.acos), ("atan", math.atan), ("sinh", math.sinh),
                        ("cosh", math.cosh), ("tanh", math.tanh), ("asinh", math.asinh),
                        ("acosh", lambda v: math.acosh(v + 1)), ("atanh", math.atanh)]:
            arg = 0.3 + (1 if name == "acosh" else 0)
            self.assertAlmostEqual(getattr(cora.tensor, name)(x).eval([arg]), f(0.3), places=12)
            self.assertAlmostEqual(float(getattr(cora.tensor, name)(arg)), f(0.3), places=12)

    def test_functions_follow_the_backend(self):
        self.enterContext(cora.backend("eigen"))
        self.assertIsInstance(cora.Tensor.cos([0.0, 1.0]), np.ndarray)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
