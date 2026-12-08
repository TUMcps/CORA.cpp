"""test_errors - the error classes of cora.errors and their messages
"""

# Authors:       Claude Sonnet 5.5
# Written:       08-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the message in Python names the identifier by its class (#492)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Errors(unittest.TestCase):
    def test_the_message_has_no_identifier_prefix(self):
        # C++ what() starts with CORA:wrongValue: ; Python names the identifier by the class
        with self.assertRaises(cora.errors.DimensionMismatch) as caught:
            cora.sets.Zonotope(np.zeros(2), np.eye(2)).contains(np.zeros(3))
        self.assertNotIn("CORA:dimensionMismatch", str(caught.exception))
        self.assertIn("contains", str(caught.exception))
        self.assertEqual(caught.exception.identifier, "CORA:dimensionMismatch")

    def test_the_identifiers_of_the_verifier_have_classes(self):
        self.assertTrue(issubclass(cora.errors.Deadline, TimeoutError))
        self.assertEqual(cora.errors.OutOfFloatRange.identifier, "CORA:outOfFloatRange")


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
