"""test_gen_docs - scripts/gen_docs.cpp, the program that writes the help and the docstrings from the headers

Syntax:
          python tests/global/test_gen_docs.py [path of gen_docs]

Checks:
          on a small fake repository with one header, one source file and one binding: a documented class, constructor,
          method with two overloads, property, enum, free function and class of namespace lean give their records
          (name, parent, kind, module, bases, comment, block, marks, signature, bound); a docstring constant is named
          <Class>_<name>, ending with the parameter types for an overloaded name; a binding that spells an overload
          (py::init, py::overload_cast) with the constant of another one is refused; a `///<` comment wins over the
          one above and continues over the lines below; the comment of a private member is not read; a binding
          that names a constant without a commented declaration is refused; an unchanged file is not written again; each
          record has its header, the lines of its comment and declaration, and the files that implement it.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       10-December-2026
# Last update:   15-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest


class GenDocs(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.root.name, "out")
        self.write("include/cora/sets/foo/foo.h", HEADER)
        self.write("src/sets/foo/plus.cpp", "// plus - adds\n//\n// Syntax:\n//           y = plus(x);\n\nint x;\n")
        self.write("src/global/python/bindings/bind_foo.cpp", BINDING)

    def tearDown(self):
        self.root.cleanup()

    def write(self, name, text):
        path = os.path.join(self.root.name, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def run_program(self):
        return subprocess.run([GEN_DOCS, self.root.name, self.out], capture_output=True, text=True)

    def generated(self, name):
        with open(os.path.join(self.out, name), encoding="utf-8") as f:
            return f.read()

    def records(self):
        """{"name (kind)": [[the thirteen text fields, the two lines and the flag of a record] ...]}."""
        text = self.generated("global/doc_records.cpp")
        found = {}
        for name, body in re.findall(r"    // (.+? \(\w+\))\n    \{\n(.*?)\},\n", text, re.S):
            fields, current, flag = [], [], ""
            for line in body.split("\n"):
                if line.strip() in ("true", "false"):
                    flag = line.strip()
                    continue
                if re.fullmatch(r" *-?[0-9]+,", line):
                    fields.append(int(line.strip()[:-1]))
                    continue
                current.append(line)
                if line.endswith('",'):
                    fields.append(literal("\n".join(current)))
                    current = []
            found.setdefault(name, []).append(fields + [flag])
        return found

    def test_the_records_of_a_class_and_its_members(self):
        self.assertEqual(self.run_program().returncode, 0)
        records = self.records()
        # name, parent, kind, module, group, bases, comment, block, marks, signature, json, ..., bound
        self.assertEqual(records["Foo (class)"][0][:7], ["Foo", "", "class", "sets", "", "Base,Other", "A foo."])
        self.assertEqual(records["Foo.Foo (constructor)"][0][6], "A foo of a size.")
        self.assertEqual(records["Foo.Foo (constructor)"][0][9], "(int64_t)")
        plus = records["Foo.plus (method)"]
        self.assertEqual([p[6] for p in plus], ["The sum with an integer.", "The sum with a double."])
        self.assertEqual([p[9] for p in plus], ["(int)", "(double, std::string)"])
        self.assertIn("Syntax:", plus[0][7])
        # the block of a file is on the first overload only; the binding names Foo_plus_int, so the name is bound
        self.assertEqual(plus[1][7], "")
        self.assertEqual(plus[0][15], "true")
        # the parts of the block as JSON, on the first overload only
        self.assertEqual(json.loads(plus[0][10]), {"summary": "adds", "description": "", "syntax": ["y = plus(x);"]})
        self.assertEqual(plus[1][10], "")
        # the marks of the block: the name code, the label of a section bold, one line of marks per line
        self.assertTrue(plus[0][8].startswith("k0-"))
        self.assertIn("\nb0-7\n", plus[0][8])
        self.assertEqual(plus[0][8].count("\n"), plus[0][7].count("\n"))
        # a ///< comment goes on over the lines of ///< below it
        size = "The size, on the line after the comment that continues it."
        self.assertEqual(records["Foo.size (property)"][0][6], size)
        self.assertEqual(records["Foo.Kind (class)"][0][6], "The kinds.")
        # the free function has the types of its parameters, without const and &
        self.assertEqual(records["free_fn (function)"][0][9], "(Foo, int)")
        self.assertEqual(records["lean.Vertices (class)"][0][6], "The vertices of a set.")
        self.assertEqual(records["Foo.operator+ (operator)"][0][9], "(int)")

    def test_where_a_declaration_is_written_and_implemented(self):
        # the constructor in a shared file, the free function in a file of another name; decoys around
        self.write("src/sets/foo/basic.cpp", "Foo::Foo(int64_t n) : size(n) {}\nFooBar::Foo(int x) {}\n")
        self.write("src/sets/foo/helpers.cpp", "void free_fn(const Foo &f,\n             int n) {}\n")
        self.write("src/sets/foo/decoy.cpp", "void free_fn(const Foo &f, int n);\nvoid other_free_fn() {}\n"
                   "    free_fn(f, 1) {\n// free_fn(f) {\n")
        self.assertEqual(self.run_program().returncode, 0)
        records = self.records()
        lines = HEADER.split("\n")
        plus = records["Foo.plus (method)"]
        # the header below include/, the lines of the comment and the declaration
        self.assertEqual(plus[0][11], "cora/sets/foo/foo.h")
        first = lines.index("    /// The sum with an integer.") + 1
        self.assertEqual(plus[0][13:15], [first, first + 1])
        # a ///< comment after the declaration: its lines; an inline body: through its brace
        size = lines.index("    int64_t size = 0; ///< The size,") + 1
        self.assertEqual(records["Foo.size (property)"][0][13:15], [size, size + 1])
        plus_op = lines.index("    Foo operator+(int x) const { return plus(x); }") + 1
        self.assertEqual(records["Foo.operator+ (operator)"][0][13:15], [plus_op - 1, plus_op])
        # the files: of its own name, the one that defines it, none for a class or a property
        self.assertEqual([p[12] for p in plus], ["src/sets/foo/plus.cpp"] * 2)
        self.assertEqual(records["Foo.Foo (constructor)"][0][12], "src/sets/foo/basic.cpp")
        self.assertEqual(records["free_fn (function)"][0][12], "src/sets/foo/helpers.cpp")
        self.assertEqual(records["Foo (class)"][0][12], "")
        self.assertEqual(records["Foo.size (property)"][0][12], "")
        self.assertEqual(records["Foo.operator+ (operator)"][0][12], "")

    def test_nothing_private_is_a_record(self):
        # the private method of the fake class is in no record
        self.run_program()
        text = self.generated("global/doc_records.cpp")
        self.assertNotIn("hidden", text)

    def test_the_docstring_constants_are_named_after_the_declaration(self):
        # an overloaded name ends with the types of the parameters, without const, references and namespaces
        self.run_program()
        header = self.generated("global/python/docstrings.h")
        self.assertIn("extern const char *const Foo_plus_double_string;", header)
        self.assertIn("extern const char *const Foo;", header)
        source = self.generated("global/python/docstrings.cpp")
        self.assertIn("The sum with a double.", source)
        self.assertEqual(self.generated("documented_names.txt").split().count("Foo::plus"), 1)

    def test_a_constant_without_a_declaration_stops_the_build(self):
        # a binding that uses docs::Foo_missing, which no header declares
        self.write("src/global/python/bindings/bind_foo.cpp", BINDING + "// docs::Foo_missing\n")
        done = self.run_program()
        self.assertEqual(done.returncode, 1)
        self.assertIn("Foo_missing", done.stderr)

    def test_the_constant_of_another_overload_stops_the_build(self):
        # py::overload_cast<int> with the docstring of plus(double, std::string)
        self.write("src/global/python/bindings/bind_foo.cpp", BINDING + """
    .def("plus", py::overload_cast<int>(&Foo::plus, py::const_), docs::Foo_plus_double_string);
""")
        done = self.run_program()
        self.assertEqual(done.returncode, 1)
        self.assertIn("py::overload_cast<int> uses docs::Foo_plus_double_string", done.stderr)

    def test_an_overloaded_name_needs_its_parameter_types(self):
        # docs::Foo_plus names no declaration: the first one is not the default
        self.write("src/global/python/bindings/bind_foo.cpp", BINDING + "// docs::Foo_plus\n")
        done = self.run_program()
        self.assertEqual(done.returncode, 1)
        self.assertIn("docs::Foo_plus has no declaration", done.stderr)

    def test_a_file_that_did_not_change_is_not_written(self):
        # run twice, with a source file in between that no record reads
        self.run_program()
        path = os.path.join(self.out, "global", "doc_records.cpp")
        before = os.stat(path).st_mtime_ns
        self.write("src/sets/foo/other.cpp", "// not read\n")
        self.run_program()
        self.assertEqual(os.stat(path).st_mtime_ns, before)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# the header of the fake repository, in parts
HEADER = "".join([
    "// foo - a fake header\n\n#pragma once\n\nnamespace cora::sets {\n\nclass Other;\n\n",
    # a class with bases, an enum and a constructor
    """/// A foo.
class Foo : public Base, public Other {
  public:
    /// The kinds.
    enum class Kind {
        /// One.
        one,
    };

    /// A foo of a size.
    explicit Foo(int64_t n);

""",
    # two overloads, and an operator with a body
    """    /// The sum with an integer.
    Foo plus(int x) const;

    /// The sum with a double.
    Foo plus(double d, const std::string &how = "a") const;

    /// The sum with an integer, as an operator.
    Foo operator+(int x) const { return plus(x); }

""",
    # a property with a ///< comment that continues, and a private member
    """    int64_t size = 0; ///< The size,
                      ///< on the line after the comment that continues it.

  private:
    /// The hidden method.
    int hidden() const;
};

""",
    # a free function, and a struct of the namespace lean
    """/// The free function of a foo.
void free_fn(const Foo &f, int n = 3);

} // namespace cora::sets

namespace cora::lean {

/// The vertices of a set.
struct Vertices {
    /// The number.
    int n;
};

} // namespace cora::lean
""",
])

BINDING = """class_<Foo>(m, "Foo", docs::Foo)
    .def("plus", py::overload_cast<int>(&Foo::plus, py::const_), docs::Foo_plus_int)
    .def("plus", &Foo::plus, docs::Foo_plus_double_string);
"""


def literal(text):
    """The text of adjacent C++ string literals as written by the generator (octal escapes for UTF-8 bytes)."""
    raw = bytearray()
    for body in re.findall(r'"((?:[^"\\]|\\.)*)"', text):
        k = 0
        while k < len(body):
            if body[k] != "\\":
                raw += body[k].encode("utf-8")
                k += 1
            elif body[k + 1] in "01234567":
                raw.append(int(body[k + 1:k + 4], 8))
                k += 4
            else:
                raw += {"n": b"\n", "\\": b"\\", '"': b'"'}[body[k + 1]]
                k += 2
    return raw.decode("utf-8")


def find_program():
    """The path of gen_docs: the first argument, $GEN_DOCS, or the program of a build under build/."""
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv.pop(1)
    if os.environ.get("GEN_DOCS"):
        return os.environ["GEN_DOCS"]
    found = glob.glob(os.path.join(ROOT, "build", "*", "gen_docs*"))
    return next((p for p in found if os.access(p, os.X_OK) and not p.endswith(".d")), "gen_docs")


GEN_DOCS = find_program()

if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
