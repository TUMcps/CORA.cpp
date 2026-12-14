"""test_agents_guide - AGENTS.md is the text scripts/gen_agents_guide.py writes from the help registry

The guide for AI assistants is generated from cora.help_json; a change of a docstring, a registry or
a guarantee that changes the guide fails here until the guide is written again. The package carries
the guide beside its modules.
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has no guide for AI assistants.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import os
import unittest

import cora


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def _generator():
    """The module scripts/gen_agents_guide.py."""
    path = os.path.join(ROOT, "scripts", "gen_agents_guide.py")
    spec = importlib.util.spec_from_file_location("gen_agents_guide", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The guide ---------------------------------------------------------------------------------------

class Guide(unittest.TestCase):
    def test_the_committed_guide_is_the_generated_one(self):
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as handle:
            committed = handle.read()
        self.assertEqual(committed, _generator().render(),
                         "AGENTS.md is stale: PYTHONPATH=build/python python scripts/gen_agents_guide.py")

    def test_the_package_carries_the_guide(self):
        packaged = os.path.join(os.path.dirname(cora.__file__), "AGENTS.md")
        self.assertTrue(os.path.isfile(packaged), packaged)

    def test_every_example_of_the_guide_has_calls(self):
        generator = _generator()
        for module, function in generator.EXAMPLES.items():
            with self.subTest(module=module):
                self.assertTrue(cora.help_json(function).get("syntax"), function)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
