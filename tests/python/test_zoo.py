"""test_zoo - the Zoo class in Python: several enclosures of one value, their range intersected.

The methods, the arithmetic with zoos, numbers and intervals, expressions and the errors.
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
# CORA: contSet/@zoo/zoo.m
# CORA: contSet/@zoo/uplus.m
# CORA: contSet/@zoo/interval.m
# CORA: contSet/@zoo/plus.m
# CORA: contSet/@zoo/minus.m
# CORA: contSet/@zoo/uminus.m
# CORA: contSet/@zoo/times.m
# CORA: contSet/@zoo/mtimes.m
# CORA: contSet/@zoo/rdivide.m
# CORA: contSet/@zoo/mrdivide.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Values(unittest.TestCase):
    # one zoo per coordinate, the methods sorted
    def test_members(self):
        x = zoos(["taylm(bnb)", "interval"])
        self.assertEqual(x[0].methods, ["interval", "taylm(bnb)"])
        self.assertIsInstance(x[0].members["interval"], cora.sets.Interval)
        self.assertIsInstance(x[0].members["taylm(bnb)"], cora.sets.Taylm)
        self.assertEqual(x[0].eps, 1e-3)

    # x (x - y) + x y = x^2 on [0, 2]: the model cancels x y, the interval does not
    def test_arithmetic(self):
        x, y = zoos(["taylm(int)", "affine(bnb)", "interval"])
        f = x * (x - y) + x * y
        self.assertLess(bounds(f)[1], 6.0)
        self.assertLessEqual(bounds(f)[0], 0.0)
        self.assertEqual(bounds(x - x), (0.0, 0.0))
        self.assertEqual(bounds(-y), (-4.0, -1.0))
        self.assertAlmostEqual(bounds(1.0 / y)[1], 1.0)
        self.assertAlmostEqual(bounds(cora.sets.Zoo.rdivide_of(1.0, y))[0], 0.25)

    # numbers and intervals as operands, on either side for numbers
    def test_operands(self):
        x, y = zoos(["interval"])
        box = cora.sets.Interval(np.array([1.0]), np.array([2.0]))
        self.assertEqual(bounds(3.0 - x), (1.0, 3.0))
        self.assertEqual(bounds(2.0 * x + 1.0), (1.0, 5.0))
        self.assertEqual(bounds(x + box), (1.0, 4.0))
        self.assertEqual(bounds(y / box), (0.5, 4.0))
        self.assertEqual(bounds(y / 2.0), (0.5, 2.0))
        self.assertEqual(bounds(y**2), (1.0, 16.0))

    # a function on zoos encloses its values
    def test_functions(self):
        x = cora.sets.Zoo.from_interval(
            cora.sets.Interval(np.array([-1.0]), np.array([1.0])), ["interval", "taylm(int)"], 3
        )[0]
        lo, hi = bounds(x.sin() * (x + 1.0))
        values = [np.sin(t) * (t + 1.0) for t in np.linspace(-1, 1, 101)]
        self.assertLessEqual(lo, min(values))
        self.assertGreaterEqual(hi, max(values))
        self.assertLess(hi, 1.9)

    # what is refused
    def test_errors(self):
        with self.assertRaises(cora.errors.WrongValue):
            zoos(["taylm(box)"])
        with self.assertRaises(cora.errors.OutOfDomain):
            zoos(["interval"])[1].rdivide(0.0)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def zoos(methods):
    """The coordinates of [0, 2] x [1, 4]."""
    return cora.sets.Zoo.from_interval(
        cora.sets.Interval(np.array([0.0, 1.0]), np.array([2.0, 4.0])), methods
    )


def bounds(z):
    """The range of a zoo as two numbers."""
    box = z.interval()
    return float(box.inf[0]), float(box.sup[0])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
