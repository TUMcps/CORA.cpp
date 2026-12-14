"""test_version - the version has one source, CORACPP_VERSION of CMakeLists.txt

C++ reads it (cora.version()), the package (cora.__version__, without the "v"), and the wheel
(pyproject.toml reads it with a regex); project() takes its three numbers.
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# CORA authors: Tobias Ladner
# CORA: global/macros/CORAVERSION.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import re
import unittest

import cora


class Version(unittest.TestCase):
    def test_the_three_agree(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "..", "CMakeLists.txt")) as f:
            text = f.read()
        source = re.search(r'set\(CORACPP_VERSION "([^"]+)"\)', text).group(1)
        self.assertEqual(cora.__version__, source)
        self.assertEqual(cora.version(), "v" + source)
        # project() takes the numbers through a variable, not a second copy
        self.assertIn("project(CORA VERSION ${coracpp_version_numbers}", text)

    def test_it_is_cora_s_pattern(self):
        # vYEAR.MAJOR.MINOR, as CORA's CORAVERSION, and .devN before the release (PEP 440)
        self.assertRegex(cora.version(), r"^v\d{4}\.\d+\.\d+(\.dev\d+)?$")

    def test_pyproject_reads_the_one_source(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "..", "pyproject.toml")) as f:
            pyproject = f.read()
        self.assertIn('input = "CMakeLists.txt"', pyproject)
        self.assertIn("CORACPP_VERSION", pyproject)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
