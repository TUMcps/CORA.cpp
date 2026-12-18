"""test_docstrings - the help() of a bound class and method is the comment of its header (#384)

Syntax:
          python tests/python/test_docstrings.py

Checks:
          every binding that documents itself with a generated constant (`docs::<key>`) has a non-empty
          `__doc__` that holds the text that scripts/gen_docs.cpp wrote into the build directory
          (generated/global/python/docstrings.cpp); the author block never appears in a docstring; no binding
          keeps a text of its own where a header has a comment for the name.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   15-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import glob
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
        self.assertIn(DOCS["Zonotope_plus_Zonotope"], cora.sets.Zonotope.plus.__doc__)
        self.assertIn(DOCS["Zonotope"], cora.sets.Zonotope.__doc__)

    # a constructor shows the text of its own overload (#593)
    def test_a_constructor_shows_the_comment_of_its_overload(self):
        self.assertIn(DOCS["PolyZonotope_PolyZonotope_Zonotope"], cora.sets.PolyZonotope.__init__.__doc__)
        self.assertIn(DOCS["PolyZonotope_PolyZonotope_Interval"], cora.sets.PolyZonotope.__init__.__doc__)

    def test_no_docstring_holds_an_author_block(self):
        for key, text in DOCS.items():
            self.assertIsNone(re.search(r"^(Authors|Written|Last update|Reviewed|CORA):", text, re.M), key)

    # a binding never repeats what a header says
    def test_no_binding_keeps_a_text_where_a_header_has_a_comment(self):
        with open(os.path.join(GENERATED, "documented_names.txt"), encoding="utf-8") as f:
            documented = set(f.read().split())
        repeated = [f"{os.path.basename(path)}: {item['qualified']}" for path, item in bound()
                    if item["qualified"] and not item["doc"].startswith("docs::")
                    and item["qualified"].replace("lean::", "lean.") in documented]
        self.assertEqual(repeated, [], "use docs::<Class>_<name> for the comment of the header")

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


# the files scripts/gen_docs.cpp wrote during the build of the module under test: <build>/generated
GENERATED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(compiled.__file__))), "generated")


def read_docs():
    """{key: text} of the generated docstrings.cpp (docstrings.h declares them)."""
    with open(os.path.join(GENERATED, "global", "python", "docstrings.cpp"), encoding="utf-8") as f:
        found = re.findall(r"^const char \*const (\w+) =\s*(.*?);\n", f.read(), re.S | re.M)
    # the text is the adjacent string literals
    literal = re.compile(r'"((?:[^"\\]|\\.)*)"')
    return {key: decode("".join(literal.findall(body))) for key, body in found}


def decode(body):
    """The text of adjacent C++ string literals: backslash escapes; the octal ones are the bytes of UTF-8."""
    raw = bytearray()
    k = 0
    while k < len(body):
        octal = re.match(r"[0-7]{3}", body[k + 1:k + 4]) if body[k] == "\\" else None
        if octal:
            raw.append(int(octal.group(0), 8))
            k += 4
        elif body[k] == "\\":
            raw += {"n": b"\n", "\\": b"\\", '"': b'"'}[body[k + 1]]
            k += 2
        else:
            raw += body[k].encode("utf-8")
            k += 1
    return raw.decode("utf-8")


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
    places = [cora, compiled, compiled.lean, compiled.mat_exp, compiled.mcp, compiled.krylov_subspace]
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
