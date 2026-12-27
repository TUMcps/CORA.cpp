"""test_interval_entries - the entries of an interval in Python: indexing, assign, reshape, sizes
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
# CORA: contSet/@interval/subsref.m
# CORA: contSet/@interval/subsasgn.m
# CORA: contSet/@interval/reshape.m
# CORA: contSet/@interval/size.m
# CORA: contSet/@interval/length.m
# CORA: contSet/@interval/isscalar.m
# CORA: contSet/@interval/affine.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class IntervalEntries(unittest.TestCase):
    def test_indexing_assigning_and_reshaping(self):
        interval = cora.sets.Interval(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        np.testing.assert_allclose(interval[1].inf, [2.0])
        np.testing.assert_allclose(interval[-1].sup, [6.0])
        np.testing.assert_allclose(interval[0:2].sup, [4.0, 5.0])
        np.testing.assert_allclose(interval[[2, 0]].inf, [3.0, 1.0])
        other = interval.assign([0], cora.sets.Interval(np.array([0.0]), np.array([0.5])))
        np.testing.assert_allclose(other.sup, [0.5, 5.0, 6.0])
        self.assertEqual(len(interval), 3)
        self.assertEqual(interval.length(), 3)
        self.assertEqual(list(interval.elem_shape), [3])
        self.assertFalse(interval.is_scalar())
        self.assertEqual(len(interval.affine()), 3)
        self.assertEqual(len(interval.affine(opt_method="int")), 3)
        with self.assertRaises(cora.errors.NotSupported):
            interval.affine(opt_method="bnb")
        with self.assertRaises(cora.errors.WrongValue):
            interval.take([3])

    # rows and single entries of a matrix
    def test_matrices(self):
        matrix = cora.sets.Interval.matrix(np.array([[1.0, 2.0], [3.0, 4.0]]),
                                           np.array([[1.0, 2.0], [3.0, 4.0]]))
        np.testing.assert_allclose(matrix[1].inf, [[3.0, 4.0]])
        np.testing.assert_allclose(matrix[0, 1].inf, [[2.0]])
        np.testing.assert_allclose(matrix.reshape([4]).inf, [1.0, 2.0, 3.0, 4.0])


# ----------------------------------------  END OF CODE  ----------------------------------------- #
