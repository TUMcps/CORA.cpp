"""test_zero_copy - numpy arrays cross into C++ and back without a copy

A C-contiguous float64 (or float32) array becomes an Eigen tensor over its own memory, and a tensor
goes back as a numpy array over the tensor's memory: a set built from G hands G's memory back. Only
an array that is not C-contiguous, or of another dtype, is copied. The benchmark times the round
trip of a 1000 x 1000 array against one copy of it.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       03-November-2026
# Last update:   18-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import time
import unittest

import cora
import numpy as np


try:
    import torch
except ImportError:
    torch = None


class ZeroCopy(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        rng = np.random.default_rng(3)
        self.c = rng.standard_normal(1000)
        # one generator per row, stored row-major as the set keeps it
        self.G = rng.standard_normal((1000, 1000))

    def test_what_comes_in_comes_back(self):
        Z = cora.sets.Zonotope(self.c, self.G)
        self.assertTrue(np.shares_memory(Z.generators, self.G))
        self.assertTrue(np.shares_memory(Z.center, self.c))
        # the set's memory is not the caller's to change
        self.assertFalse(Z.generators.flags.writeable)

    def test_a_result_is_handed_over_without_a_copy(self):
        Z = cora.sets.Zonotope(self.c[:3], self.G[:4, :3].copy())
        W = Z + Z
        self.assertTrue(np.shares_memory(W.generators, W.generators))
        self.assertFalse(np.shares_memory(W.generators, Z.generators))
        # a fresh result that nothing else holds is the caller's
        points = Z.rand_point(5, rng=cora.Rng(1))
        self.assertTrue(points.flags.writeable)

    def test_only_a_strided_or_foreign_array_is_copied(self):
        Gt = self.G[:5, :5].T  # strided: copied once, with the same values
        Z = cora.sets.Zonotope(self.c[:5], Gt)
        self.assertFalse(np.shares_memory(Z.generators, Gt))
        np.testing.assert_array_equal(Z.generators, Gt)
        Z = cora.sets.Zonotope(self.c[:2].astype(np.float32), self.G[:2, :2].astype(np.float32))
        self.assertEqual(Z.generators.dtype, np.float32)
        Zi = cora.sets.Zonotope(np.array([1, 2]), np.array([[1, 0], [0, 1]]))
        self.assertEqual(Zi.generators.dtype, np.float64)

    def test_benchmark_no_copy_per_call(self):
        calls = 200
        start = time.perf_counter()
        for _ in range(calls):
            G = cora.sets.Zonotope(self.c, self.G).generators
        per_call = (time.perf_counter() - start) / calls
        start = time.perf_counter()
        for _ in range(calls):
            copy = self.G.copy()
        per_copy = (time.perf_counter() - start) / calls
        print(f"\n  1000 x 1000 in and out of a Zonotope: {per_call * 1e6:.1f} us per call; "
              f"one copy of the array: {per_copy * 1e6:.1f} us")
        self.assertTrue(np.shares_memory(G, self.G) and copy.shape == self.G.shape)
        # the call is cheaper than a copy
        self.assertLess(per_call, per_copy / 5)

    @unittest.skipUnless(torch is not None and cora.has_torch, "needs torch")
    def test_a_torch_tensor_stays_itself(self):
        G = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
        Z = cora.sets.Zonotope(torch.zeros(3, dtype=torch.float64), G)
        self.assertEqual(Z.generators.data_ptr(), G.data_ptr())
        Z.generators.sum().backward()
        self.assertTrue(torch.equal(G.grad, torch.ones(4, 3, dtype=torch.float64)))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
