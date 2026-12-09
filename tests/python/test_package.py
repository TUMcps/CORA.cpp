"""test_package - the package that the tests import is the whole package
"""

# Authors:       Claude Sonnet 5.5
# Written:       08-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the package the tests import has its Python files, not only the module (#482)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import unittest

import cora


class Package(unittest.TestCase):
    def test_the_package_has_its_files(self):
        self.assertIsNotNone(cora.__file__, "cora is a namespace package: the Python files are missing")
        folder = os.path.dirname(cora.__file__)
        for name in ("__init__.py", "sets.py", "errors.py"):
            self.assertTrue(os.path.exists(os.path.join(folder, name)), name)
        modules = [f for f in os.listdir(folder) if f.startswith("_cora") and f.endswith((".so", ".pyd"))]
        self.assertTrue(modules)


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
