"""test_docstrings - the help() of a bound class and method is the comment of its header (#384)

Syntax:
          python tests/python/test_docstrings.py

Checks:
          every binding that documents itself with a generated constant (`docs::<key>`) has a non-empty
          `__doc__` that holds the text of src/global/python/docstrings.h; the author block never appears in
          a docstring. That no binding of a name with a header comment keeps a text of its own is checked by
          `python scripts/gen_docstrings.py --check` (CI, job tidy).

Exit code:
          0 if all pass.
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import glob
import json
import os
import re
import sys
import unittest

import cora
import cora._cora as compiled


class Docstrings(unittest.TestCase):
    def test_every_generated_docstring_reaches_help(self):
        # every binding that uses a generated constant: its object has the text as its __doc__
        checked = 0
        for path, item in bound():
            key = bind_scan.key_of_doc(item["doc"])
            if key is None:
                continue
            # the object in the module has the generated text in its docstring
            obj = find(item)
            where = f"{item['pyclass']}.{item['pyname']}"
            self.assertIsNotNone(obj, f"{os.path.basename(path)}: {where} is not in the module")
            text = DOCS[key]
            self.assertTrue(text and text in (obj.__doc__ or ""), f"{where}: {key} is not its __doc__")
            checked += 1
        self.assertGreater(checked, 500)

    # the help of a method and a class is its header comment
    def test_the_header_comment_is_the_help_text(self):
        self.assertIn(DOCS["Zonotope__plus"], cora.Zonotope.plus.__doc__)
        self.assertIn(DOCS["Zonotope"], cora.Zonotope.__doc__)

    def test_no_docstring_holds_an_author_block(self):
        for key, text in DOCS.items():
            self.assertIsNone(re.search(r"(Authors|Written|Last update|Reviewed|CORA):", text), key)

    # and every bound class and method has one
    def test_every_bound_class_and_method_has_a_docstring(self):
        for name in dir(compiled):
            obj = getattr(compiled, name)
            if isinstance(obj, type) and obj.__module__ == compiled.__name__:
                self.assertTrue(obj.__doc__, f"{name} has no docstring")
                for method, value in vars(obj).items():
                    if not method.startswith("_") and callable(value):
                        self.assertTrue(getattr(value, "__doc__", None), f"{name}.{method} has no docstring")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import bind_scan  # noqa: E402


def read_docs():
    """{key: text} of src/global/python/docstrings.h."""
    with open(os.path.join(ROOT, "src", "global", "python", "docstrings.h"), encoding="utf-8") as f:
        found = re.findall(r"inline constexpr const char \*(\w+) =\n(.*?);\n", f.read(), re.S)
    # the text is the adjacent string literals, one per line
    return {key: "".join(json.loads(line.strip()) for line in body.split("\n")) for key, body in found}


def bound():
    """(path, item) of every documentation argument of the binding files."""
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "src", "global", "python", "bindings", "bind_*.cpp"))):
        with open(path, encoding="utf-8") as f:
            out += [(path, item) for item in bind_scan.documented(f.read())]
    return out


def find(item):
    """The Python object that an item documents: a class, a method or a function of the package."""
    owner = cora
    if item["pyclass"]:
        owner = getattr(cora, item["pyclass"], None) or getattr(compiled, item["pyclass"], None)
        if owner is None or item["pyname"] is None:
            return owner
    elif item["pyname"] is None:
        return None
    return getattr(owner, item["pyname"], None) or getattr(compiled, item["pyname"], None)


DOCS = read_docs()

if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
