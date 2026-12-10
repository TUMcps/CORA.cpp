"""test_version - the version has one source, project() of CMakeLists.txt

C++ reads it (cora.version()), and the package (cora.__version__, without the "v").
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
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
            project = re.search(r"project\(CORA VERSION (\S+)", f.read()).group(1)
        self.assertEqual(cora.__version__, project)
        self.assertEqual(cora.version(), "v" + project)

    def test_it_is_cora_s_pattern(self):
        # vYEAR.MAJOR.MINOR, as CORA's CORAVERSION
        self.assertRegex(cora.version(), r"^v\d{4}\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
