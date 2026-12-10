"""test_docstrings - the help() of a bound class and method is the comment of its header (#384)

Syntax:
          python tests/python/test_docstrings.py

Checks:
          every binding that documents itself with a generated constant (`docs::<key>`) has a non-empty
          `__doc__` that holds the text of src/global/docstrings.cpp; the author block never appears in
          a docstring. That no binding of a name with a header comment keeps a text of its own is checked by
          `python scripts/gen_docstrings.py --check` (CI, job tidy).

Exit code:
          0 if all pass.
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   09-December-2026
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
            # the learning bindings exist only in a package built with torch
            torch_only = os.path.basename(path) in ("bind_rl.cpp", "bind_train.cpp")
            if key is None or (torch_only and not compiled.has_torch):
                continue
            # the object in the module has the generated text in its docstring
            found = find(item, key)
            where = f"{item['pyclass']}.{item['pyname']}"
            self.assertTrue(found, f"{os.path.basename(path)}: {where} is not in the module")
            text = DOCS[key]
            self.assertTrue(text and any(text in (obj.__doc__ or "") for obj in found),
                            f"{where}: {key} is not its __doc__")
            checked += 1
        self.assertGreater(checked, 500)

    # the help of a method and a class is its header comment
    def test_the_header_comment_is_the_help_text(self):
        self.assertIn(DOCS["Zonotope_plus"], cora.sets.Zonotope.plus.__doc__)
        self.assertIn(DOCS["Zonotope"], cora.sets.Zonotope.__doc__)

    def test_no_docstring_holds_an_author_block(self):
        for key, text in DOCS.items():
            self.assertIsNone(re.search(r"^(Authors|Written|Last update|Reviewed|CORA):", text, re.M), key)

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
    """{key: text} of src/global/docstrings.cpp (docstrings.h declares them)."""
    with open(os.path.join(ROOT, "src", "global", "docstrings.cpp"), encoding="utf-8") as f:
        found = re.findall(r"^const char \*const (\w+) =\s*(.*?);\n", f.read(), re.S | re.M)
    # the text is the adjacent string literals
    literal = re.compile(r'"((?:[^"\\]|\\.)*)"')
    return {key: "".join(json.loads('"' + part + '"') for part in literal.findall(body))
            for key, body in found}


def bound():
    """(path, item) of every documentation argument of the binding files."""
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "src", "global", "python", "bindings", "bind_*.cpp"))):
        with open(path, encoding="utf-8") as f:
            out += [(path, item) for item in bind_scan.documented(f.read())]
    return out


def find(item, key):
    """The Python objects that an item may document: a class, a method or a function (the name can be in
    the package, the compiled module or one of its submodules)."""
    places = [cora, compiled, compiled.lean, compiled.mat_exp]
    if key.startswith("lean_"):
        places.insert(0, compiled.lean)
    owners = [getattr(m, item["pyclass"]) for m in places if hasattr(m, item["pyclass"] or "")] \
        if item["pyclass"] else places
    if item["pyname"] is None:
        return owners
    found = [getattr(o, item["pyname"]) for o in owners if hasattr(o, item["pyname"])]
    if found or item["pyclass"]:
        return found
    # a method bound through a variable of the class (the scan cannot tell which): any class has it
    classes = [c for m in places for c in vars(m).values() if isinstance(c, type)]
    return [getattr(c, item["pyname"]) for c in classes if hasattr(c, item["pyname"])]


DOCS = read_docs()

if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
