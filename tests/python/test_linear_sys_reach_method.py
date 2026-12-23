"""test_linear_sys_reach_method - the options method and curvature of alg.Standard"""

# Authors:       Claude Opus 5.6
# Written:       22-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp: coracpp/linearSys/reach_standard_sound

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import LinearSys, alg
from cora.errors import NotSupported, WrongValue
from cora.sets import PolyZonotope, Zonotope


class Method(unittest.TestCase):
    def test_the_backend_of_the_data_chooses_the_steps(self):
        cases = (("lean", "auto"), ("eigen", "auto"), ("eigen", "sound"), ("eigen", "cora"))
        sets = {(backend, method): reach(backend, method=method) for backend, method in cases}
        # lean takes the sound steps, eigen those of CORA, and sound gives lean's sets on eigen
        self.assertTrue(same(sets["lean", "auto"], sets["eigen", "sound"]))
        self.assertTrue(same(sets["eigen", "auto"], sets["eigen", "cora"]))
        self.assertFalse(same(sets["eigen", "auto"], sets["eigen", "sound"]))
        # the default is auto
        self.assertTrue(same(reach("eigen"), sets["eigen", "auto"]))

    def test_the_option_is_shown_and_checked(self):
        self.assertIn("method='auto'", repr(alg.Standard(time_step=0.1)))
        self.assertIn("method='sound'", repr(alg.Standard(time_step=0.1, method="sound")))
        with self.assertRaisesRegex(WrongValue, "method must be 'auto', 'sound' or 'cora', got 'fast'"):
            reach("eigen", method="fast")

    def test_the_curvature_of_the_sound_steps(self):
        # without an input the default bounds the curvature from the state
        sets = {c: reach("lean", curvature=c) for c in ("auto", "matrix", "speed")}
        self.assertTrue(same(sets["auto"], sets["matrix"]))
        self.assertFalse(same(sets["speed"], sets["matrix"]))
        self.assertIn("curvature='speed'", repr(alg.Standard(time_step=0.1, curvature="speed")))
        with self.assertRaisesRegex(WrongValue, "curvature must be 'auto', 'matrix' or 'speed'"):
            reach("lean", curvature="tight")

    def test_what_the_steps_cannot_serve_is_refused(self):
        with self.assertRaisesRegex(cora.errors.CORAError, "the lean backend has no expm"):
            reach("lean", method="cora")
        with self.assertRaisesRegex(WrongValue, "linear_step = coralean chooses the steps itself"):
            reach("eigen", method="sound", linear_step="coralean")
        # sets that the steps cannot read: a batch, a polynomial zonotope, single precision
        with cora.backend("eigen"):
            sys = LinearSys(A)
            batch = Zonotope(np.zeros((2, 2)), np.ones((2, 1, 2)))
            with self.assertRaisesRegex(NotSupported, "not a batch"):
                sys.reach(batch, t_final=0.2, time_step=0.1, method="sound")
            with self.assertRaisesRegex(NotSupported, "propagates zonotopes only"):
                sys.reach(initial_set=PolyZonotope(start()), t_final=0.2, time_step=0.1, method="sound")
            single = Zonotope(np.zeros(2, np.float32), np.eye(2, dtype=np.float32))
            with self.assertRaisesRegex(NotSupported, "double precision on the CPU"):
                LinearSys(A.astype(np.float32)).reach(single, t_final=0.2, time_step=0.1, method="sound")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

A = np.array([[-0.2, 1.0], [-1.0, -0.2]])


def start():
    return Zonotope(np.array([1.0, 0.5]), np.array([[0.1, 0.0], [0.0, 0.2]]))


def reach(backend, **options):
    """The sets of x' = A x on a backend."""
    with cora.backend(backend):
        return LinearSys(A).reach(start(), t_final=0.5, time_step=0.1, **options)


def same(a, b):
    """Whether two runs have the same sets, bit for bit."""
    pairs = list(zip(a.time_interval + a.time_point, b.time_interval + b.time_point, strict=True))
    return all(np.array_equal(x.center, y.center) and np.array_equal(x.generators, y.generators)
               for x, y in pairs)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
