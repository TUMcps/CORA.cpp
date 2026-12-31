"""test_coding_conventions - checks the coding conventions of CORA.cpp, as CORA's test of that name.

Syntax:
          python tests/global/test_coding_conventions.py

Checks:
          the layout of every file (scripts/ci/layout.py): docstring, author block, markers,
          comment limits; the naming of files, functions, variables and types; the CORA tag and
          the Syntax, Inputs, Outputs and See also blocks of every operation; the guard and the
          checks of a public operation (no raw throw, an option switch ends in an error); a test
          of every operation with an invalid input and with the checks off; one code path (no
          branch on the backend, no duplicated code); no tensor from raw numbers outside the
          marked entry points; no tolerance literal outside tolerance.h; every NOLINT with its
          checks and reason; a gradcheck and a docs/tensor.md row for every ops.def operation; a test
          with a long tier (test::long_tier()) keeps a short test of its main path.

Exit code:
          0 if all conventions hold, else 1, with the files and what is wrong.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   01-December-2026
#                07-December-2026 (the modules of the Python package)
#                09-December-2026 (the long tier)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import ast
import glob
import os
import re
import subprocess
import sys


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

sys.path.insert(0, os.path.join(ROOT, "scripts", "ci"))

import docstring_rules  # noqa: E402  (the docstring rules and the list of the files not converted yet)
import layout  # noqa: E402  (the layout rules: docstring, author block, markers, comments)
from layout import BEGIN_MARKER, END_MARKER, MAIN_MARKER, SECTION  # noqa: E402


def main():
    # the library files first, then the tests, examples and scripts
    issues_by_file = {}
    for path in files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h"):
        if rel(path).startswith("src/global/python/"):
            found = []
            lines = read_lines(path)
            found.extend(layout.check_file(rel(path), lines))
            check_file_name(path, found)
            code_lines = code_only("\n".join(lines)).split("\n")
            waiving("naming", check_naming, path, lines, code_lines, found)
            check_checks(path, code_lines, found)
            waiving("backend", check_one_code_path, path, lines, code_lines, found)
            waiving("backend", check_factories, path, lines, code_lines, found)
            waiving("tolerance", check_tolerance_literals, path, lines, lines, found)
            check_bindings(path, lines, found)
            # the solver of the linear programs has one caller
            check_solver_calls(path, code_lines, found)
        else:
            found = check_source(path)
        if found:
            issues_by_file[rel(path)] = found
    check_backend_rule(issues_by_file)
    check_tests_exist(issues_by_file)
    check_test_files(issues_by_file)
    # shell, CMake and .def files
    check_layout_of_other_files(issues_by_file)
    # the Python files, their tests, clones, build jobs and portable types
    check_python_files(issues_by_file)
    check_python_classes(issues_by_file)
    check_python_modules(issues_by_file)
    check_python_tests_cover_the_api(issues_by_file)
    check_clones(issues_by_file)
    check_build_jobs(issues_by_file)
    check_portable_types(issues_by_file)
    check_nolint(issues_by_file)
    check_tensor_ops(issues_by_file)
    check_namespaces_match_python(issues_by_file)
    check_collecting_headers(issues_by_file)
    check_one_struct_per_header(issues_by_file)
    check_algorithms_registered(issues_by_file)
    check_algorithm_homes(issues_by_file)
    check_algorithms_by_name(issues_by_file)
    check_message_names(issues_by_file)
    check_id_descriptions(issues_by_file)
    check_call_classes(issues_by_file)
    check_colour_literals(issues_by_file)
    # the build: every test labelled, the oracle tests bit-exact
    check_test_labels(issues_by_file)
    check_oracle_tests_are_exact(issues_by_file)
    check_long_tier(issues_by_file)
    for path in files("examples/**/example_*.cpp") + files("examples/**/example_*.py"):
        found = check_example(path)
        if found:
            issues_by_file.setdefault(rel(path), []).extend(found)
    check_layout_of_the_rest(issues_by_file)
    check_docstring_list(issues_by_file)
    check_steps_list(issues_by_file)
    check_documented_values(issues_by_file)

    print("Checking the coding conventions of CORA.cpp ..")
    for path in sorted(issues_by_file):
        print(f"  {path}")
        for issue in issues_by_file[path]:
            print(f"    - {issue}")
    if issues_by_file:
        print(f"{sum(len(v) for v in issues_by_file.values())} issues in {len(issues_by_file)} files")
        return 1
    # no issue was collected: exit status 0 tells CI that the tree conforms
    print("all conventions hold")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

MAX_LINE_LENGTH = 100
LONG_TAG = re.compile(r"^(?://|#) (?:CORA|PROPERTY|ORACLE): \S+$")

CLONE_TOKENS = 100  # this many tokens repeated (literals abstracted) is duplicated code

# Structs with a static name that are no alg of an operation, with what chooses them instead.
NOT_AN_ALG = {
    "ConZonotopeGuard": "a guard intersection of HybridStandard (its option guard_intersect)",
    "NondetGuard": "a guard intersection of HybridStandard (its option guard_intersect)",
    "PolytopeGuard": "a guard intersection of HybridStandard (its option guard_intersect)",
    "HyperplaneMap": "a guard intersection of HybridStandard (its option guard_intersect)",
    "OwnGuard": "a guard intersection of HybridStandard (its option guard_intersect)",
    "Pancake": "a guard intersection of HybridStandard (its option guard_intersect)",
    "ZonoGirard": "a guard intersection of HybridStandard (its option guard_intersect)",
}

# Directories whose .cpp files are operations, each in a folder named after its class.
OPERATION_ROOTS = ("src/sets/", "src/matrix_set/", "src/dynamics/", "src/specification/",
                   "src/nn/")

# Folders under OPERATION_ROOTS that are no class: the hybrid automaton, with its parts in folders below it
NO_CLASS_FOLDERS = ("src/dynamics/hybrid_automaton/",)

# The groups whose class folders stand one level deeper (src/nn/rl/<class>/, as CORA's nn/rl/@class).
NESTED_GROUPS = ("src/nn/rl/",)


def in_class_folder(parts):
    """Whether a path (split at /) is a file directly in a class folder: src/<group>/<class>/<file>,
    or src/<group>/<subgroup>/<class>/<file> for a nested group."""
    nested = "/".join(parts[:3]) + "/" in NESTED_GROUPS
    return len(parts) == (5 if nested else 4)

# Folders of the public headers of the set classes, systems and specifications (CORA tag).
CLASS_HEADER_ROOTS = ("include/cora/sets/", "include/cora/matrix_set/",
                      "include/cora/dynamics/", "include/cora/specification/",
                      "include/cora/nn/")

# The class folders without a Python test of their own, each with its reason.
WITHOUT_PYTHON_TEST = {"dynamics": "the abstract class Dynamics: the tests of every system cover it"}

CORA_TAG = re.compile(r"^// (CORA: \S+\.m\b|CORA\.cpp only: \S|CORA\.cpp: coracpp/\S+)")

# Where code may ask which backend, device or dtype a tensor has: folders named backend and tensor.
BACKEND_FOLDER = re.compile(r"(^|/)(backend|tensor)/")

# The namespaces of the libraries the code calls: a camelCase name behind one is theirs, not ours.
FOREIGN_NAMESPACES = ("Eigen", "std", "py", "pybind11", "torch", "at", "c10", "omp")


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n").split("\n")


def files(pattern):
    """The files of the pattern."""
    return sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True))


def header_comment(lines):
    """The comment lines of the header: the docstring, the author block and the CORA block."""
    blocks = layout.read_header(lines, "//")
    return [line for line in lines[:blocks[-1].end] if line.startswith("//")] if blocks else []


# Files that hold several members of a class and are no single operation, each with its reason.
MEMBER_GROUPS = {
    "src/nn/layer/linear_map.cpp": "the members of Layer that apply its linear map: rows, rows_t, abs_rows, dense, "
                                   "conv_windows, gather_windows",
}


def is_operation_file(r):
    """Whether a file, given by its path relative to the repository, is a public operation."""
    parts = r.split("/")
    # basic.cpp, conversions.cpp and operators.cpp hold members, no operation of their own
    return r.endswith(".cpp") and r.startswith(OPERATION_ROOTS) and "/private/" not in r and r not in MEMBER_GROUPS \
        and not r.startswith(NO_CLASS_FOLDERS) and in_class_folder(parts) \
        and os.path.splitext(parts[-1])[0] != parts[-2] and not layout.constructor_class(r) \
        and os.path.splitext(parts[-1])[0] not in MEMBER_FILES


def needs_cora_tag_file(r):
    """Whether a file (relative path) names its CORA file: an operation or a class header."""
    return is_operation_file(r) or (r.startswith(CLASS_HEADER_ROOTS) and r.endswith(".h"))


def is_operation(path):
    return is_operation_file(rel(path))


def needs_cora_tag(path):
    return needs_cora_tag_file(rel(path))


def code_only(text):
    """The text with comments and string and character literals blanked (lines are kept)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif c == '"' or (c == "'" and not (i > 0 and text[i - 1].isalnum())):
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * max(0, min(j, n) - i - 1) + (c if j < n else ""))
            i = j + 1
        else:
            # other characters pass through
            out.append(c)
            i += 1
    return "".join(out)


def functions(code_lines):
    """The functions defined at namespace level: (name, first line, last line) with lines
    0-based; a definition starts at column 0 and its body closes with '}' at column 0."""
    found, i = [], 0
    while i < len(code_lines):
        line = code_lines[i]
        m = re.match(r"^[A-Za-z].*?([~\w]+)\s*\(", line)
        if m and not re.match(r"^(namespace|struct|class|enum|using|template|typedef|return|if|for|while)\b", line):
            # the body opens on this line or a following signature line
            j = i
            while j < len(code_lines) and "{" not in code_lines[j] and not code_lines[j].rstrip().endswith(";"):
                j += 1
            if j < len(code_lines) and "{" in code_lines[j]:
                one_line = code_lines[j].count("{") == code_lines[j].count("}")
                if code_lines[j].rstrip().endswith("}") and j == i and one_line:
                    found.append((m.group(1), i, j))
                    i = j + 1
                    continue
                k = j + 1
                while k < len(code_lines) and not code_lines[k].startswith("}"):
                    k += 1
                found.append((m.group(1), i, k))
                i = k + 1
                continue
        i += 1
    return found


# ---------------------------------------------------------------- the checks of a source file

def check_operation_docstring(path, lines, issues):
    """An operation has Syntax, Inputs, Outputs and See also blocks, and names its CORA file
    (a class header too); the layout of the docstring is checked for every file by layout.py."""
    stem = os.path.splitext(os.path.basename(path))[0]
    block = header_comment(lines)
    text = "\n".join(block)
    if is_operation(path):
        for label in ("Syntax:", "Inputs:", "Outputs:", "See also:"):
            if label not in text:
                issues.append(f"the {label[:-1]} block is missing from the docstring")
        syntax = re.search(r"Syntax:(.*?)(?=\n// [A-Z][a-z]+( [a-z]+)?:|\Z)", text, re.S)
        # stl_expr_plus.cpp holds StlExpr::plus, a member of the second class of its folder: the call is a.plus(b)
        members = [name for owner, name in re.findall(r"\b([A-Z]\w*)::(\w+)\(", "\n".join(lines))
                   if re.sub(r"(?<!^)(?=[A-Z])", "_", owner).lower() + "_" + name == stem]
        if syntax and not any(re.search(rf"\b{re.escape(name)}\(", syntax.group(1)) for name in [stem, *members]):
            issues.append(f"the Syntax block should show a call of {stem}")
    if needs_cora_tag(path) and not any(CORA_TAG.match(line) for line in block):
        issues.append("the docstring should name the CORA file, '// CORA: <path>.m', or say "
                      "'// CORA.cpp only: <reason>'")


# The files of a class that hold its members (#379): they have no Syntax block and no test of their own.
MEMBER_FILES = ("basic", "conversions", "operators")

# Folders of the classes (CORA's @class folders): a file named as its folder is the class's main file.
CLASS_ROOTS = ("src/",)

# The folders of src/ that the one-purpose rule does not cover, each with its reason (the one list).
CLASS_EXEMPT = (
    ("src/global/backend/", "a backend implements the whole tensor interface of one library, one file each"),
    ("src/global/oracle/", "the oracle files serialize one set class each: one request or reply per file"),
    ("src/global/plot/", "the plot files are algorithms of the figure, not members of a class"),
    ("src/global/python/", "the bindings have their own rule: bindings.cpp holds the module and its calls only"),
)

# The very small functions of basic.cpp and operators.cpp: a few statements, no loop (layout.py checks each one).
FUNCTION_START = re.compile(r"([~\w:]*operator\s*[^\s\w(]+|[~\w:]+)\s*\(")


def definitions(lines):
    """[(name, head, first line, last line, code lines)] of the definitions below the MAIN marker: a
    definition starts at a line without indentation and ends where its braces close."""
    at = layout.marker_lines(lines, "cpp")
    if not at["MAIN"] or not at["END"]:
        return []
    code = code_only("\n".join(lines)).split("\n")
    found, depth, current = [], 0, None
    # a definition starts at a line without indentation and ends where its braces close
    for i in range(at["MAIN"][0] + 1, at["END"][0]):
        text = code[i]
        opening = re.match(r"^(namespace\b.*\{|\} *//? *namespace)", text)
        if not text.strip() or (depth == 0 and current is None and opening):
            continue
        if current is None:
            if text.startswith((" ", "\t", "}")):
                continue
            current = [None, [], i, i]
        current[1].append(text)
        depth += text.count("{") - text.count("}")
        current[3] = i
        if depth == 0 and text.rstrip().endswith(("}", ";")):
            head = " ".join(current[1])
            m = FUNCTION_START.search(head)
            if m:
                found.append((m.group(1), head, current[2], current[3], current[1]))
            current = None
    return found


def is_class_header(r):
    """Whether a public header is that of a class of the folders of CLASS_ROOTS: a src folder is named as it."""
    parts = r.split("/")
    folder = "src/" + "/".join(parts[2:-1]) + ("/" if len(parts) > 3 else "") + os.path.splitext(parts[-1])[0]
    stem = os.path.splitext(parts[-1])[0]
    return os.path.exists(os.path.join(ROOT, folder, stem + ".cpp")) or (
        len(parts) > 4 and parts[-2] == stem and os.path.exists(os.path.join(ROOT, "src", *parts[2:-1], stem + ".cpp")))


def check_bindings(path, lines, issues):
    """The bindings (#379): bindings.cpp holds PYBIND11_MODULE and the calls of the binders, the folder
    bindings/ one bind_<x>.cpp per class or module that defines `bind_<x>`, bindings.h what they share."""
    r = rel(path)
    if r == "src/global/python/bindings.cpp":
        for name, _, first, _, _ in definitions(lines):
            if name != "PYBIND11_MODULE":
                issues.append(f"line {first + 1}: {name} in bindings.cpp; it holds the module and the calls "
                              "of the binders: a binding goes into bindings/bind_<x>.cpp")
    elif r.startswith("src/global/python/bindings/bind_") and r.endswith(".cpp"):
        base = os.path.splitext(os.path.basename(r))[0]
        if not any(name == base for name, _, _, _, _ in definitions(lines)):
            issues.append(f"it defines no {base}(py::module_ &): one file per class or module, named as its binder")
    elif r.startswith("src/global/python/bindings") and r.endswith(".cpp"):
        issues.append("a binding file stands in src/global/python/bindings/ and is named bind_<x>.cpp")


# Public classes of the Python package: a module holds one, except these (a family is one purpose).
PY_MULTI_CLASS = {
    "errors.py": "the exception and warning classes of the package are one family",
    "verify.py": "VerifyResult and Instance are the two ends of one verification run",
    "onnx_attack.py": "IntegerCells is the cell search that OnnxAttack runs",
    "onnx_intervals.py": "Iv and Undecided are the interval and the refusal of OnnxIntervals",
    "vnnlib.py": "Case, NetworkInfo and Property are the parts of one parsed vnnlib file",
    "extend.py": "Algorithm and Configured are one's own algorithm and it with its options",
    "options.py": "Option and the common options derived from it are the types of the options",
}


def check_python_classes(issues_by_file):
    """One module per class or purpose (#379): a module of the package holds at most one public class."""
    for path in files("src/global/python/cora/**/*.py"):
        name = os.path.basename(path)
        classes = [m.group(1) for m in re.finditer(r"^class ([A-Za-z]\w*)", "\n".join(read_lines(path)), re.M)]
        if len(classes) > 1 and name not in PY_MULTI_CLASS:
            issues_by_file.setdefault(rel(path), []).append(
                f"it holds the classes {', '.join(classes)}: one module per class or purpose")
        if len(classes) <= 1 and name in PY_MULTI_CLASS:
            issues_by_file.setdefault(rel(path), []).append("it holds one class now: remove it from PY_MULTI_CLASS")


# The modules of the Python package (#435): every public name has one home, and nothing writes the old form.
PY_MODULE_FILES = {
    "cora": "__init__.py", "cora.sets": "sets.py", "cora.dynamics": "dynamics/__init__.py",
    "cora.nn": "nn/__init__.py", "cora.nn.rl": "nn/rl/__init__.py", "cora.tensor": "tensor.py",
    "cora.specification": "specification.py", "cora.plotting": "plotting/__init__.py",
}

# the only name with two homes, and the files that name the old form on purpose
PY_TWO_HOMES = {"Tensor"}

PY_OLD_FORM_EXEMPT = ("tests/global/test_coding_conventions.py", "tests/python/test_modules.py",
                      "scripts/ci/convert_python_layout.py")


def python_all(path):
    """The names of the literal `__all__` of a module (`=` and `+=` of a list), read without importing it."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    # the statements of the module and of its try blocks (the names that need libtorch stand there)
    statements = tree.body + [n for b in tree.body if isinstance(b, ast.Try) for n in b.body]
    names = []
    for node in statements:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(x, ast.Name) and x.id == "__all__" for x in targets) and isinstance(node.value, ast.List):
            names += [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
    return names


def python_homes():
    """{module: its `__all__`} of the public modules, e.g. {"cora.sets": ["Zonotope", ...], ...}."""
    root = os.path.join(ROOT, "src", "global", "python", "cora")
    return {module: python_all(os.path.join(root, name)) for module, name in PY_MODULE_FILES.items()}


def check_python_modules(issues_by_file):
    """Every public name has exactly one home (Tensor is the exception), the base module holds no set,
    system or network, and examples, tests, scripts and docs write the names of their modules: a name
    is read as `cora.<module>.<name>` or imported with `from cora.<module> import <name>`."""
    homes = python_homes()
    owner, found = {}, []
    submodules = {module.split(".")[1] for module in homes if module != "cora" and "." in module}
    for module, names in homes.items():
        for name in names:
            if name in owner and name not in PY_TWO_HOMES and name not in submodules:
                found.append(f"{name} is in {owner[name]} and in {module}: a name has one home")
            owner.setdefault(name, module)
    if found:
        issues_by_file["src/global/python/cora"] = found
    # the names of the other modules: reading one from `cora` itself is the old form
    stale = {n: m for m, names in homes.items() if m != "cora" for n in names
             if n not in PY_TWO_HOMES and n not in submodules and n != "rl"}
    for path in files("examples/**/*.py") + files("tests/**/*.py") + files("scripts/**/*.py") + files("docs/*.md") \
            + files("README.md") + files("src/global/python/cora/**/*.py"):
        if rel(path) in PY_OLD_FORM_EXEMPT:
            continue
        found = []
        for number, line in enumerate(read_lines(path), 1):
            for m in re.finditer(r"(?<![\w.])cora\.([A-Za-z_]\w*)", line):
                if m.group(1) in stale:
                    # a name of another module read from `cora` itself is the old form
                    found.append(f"line {number}: cora.{m.group(1)} is cora.{stale[m.group(1)][5:]}.{m.group(1)}")
            m = re.match(r"\s*from cora import (.*)", line)
            if m and "(" not in m.group(1):
                for name in re.findall(r"[A-Za-z_]\w*", re.sub(r"\bas \w+", "", m.group(1))):
                    if name in stale:
                        found.append(f"line {number}: {name} is in {stale[name]}: from {stale[name]} import {name}")
            if re.match(r"\s*from cora(\.\w+)* import \*", line) and "examples/" in path.replace(os.sep, "/"):
                found.append(f"line {number}: an example imports its names, never `import *`")
        if found:
            issues_by_file.setdefault(rel(path), []).extend(found)


def check_one_purpose(path, lines, issues):
    """One purpose per file (#379): the main file of a class holds its constructors, operators.cpp the
    operators, conversions.cpp the conversions that only forward, basic.cpp the small functions; an
    operator is defined in operators.cpp, nowhere else."""
    r = rel(path)
    parts = r.split("/")
    # the header of a class declares its operators, operators.cpp defines them
    if r.endswith(".h") and r.startswith("include/cora/") and is_class_header(r):
        for i, line in enumerate(code_only("\n".join(lines)).split("\n")):
            if re.match(r"^inline\b.*\boperator\s*[^\s\w(]+\s*\(", line):
                issues.append(f"line {i + 1}: an operator is declared in the header and defined in operators.cpp")
        return
    if not r.endswith(".cpp") or not r.startswith(CLASS_ROOTS) or "/private/" in r \
            or r.startswith(tuple(f for f, _ in CLASS_EXEMPT)):
        return
    base = os.path.splitext(parts[-1])[0]
    # the class main file: only constructors (and named constructors, declared static)
    cls = parts[-2]
    # a folder whose main file defines no constructor holds functions, no class
    classy = any(len(n.split("::")) >= 2 and n.split("::")[-1].lstrip("~") == n.split("::")[-2]
                 for n, _, _, _, _ in definitions(lines))
    if (base == cls and in_class_folder(parts) or layout.constructor_class(r)) and classy:
        # the class header stands in its folder or beside it (include/cora/specification/stl.h)
        candidates = ["include/cora/" + "/".join(parts[1:-1]) + "/" + base + ".h",
                      "include/cora/" + "/".join(parts[1:-2]) + "/" + base + ".h"]
        header_file = next((os.path.join(ROOT, c) for c in candidates if os.path.exists(os.path.join(ROOT, c))), "")
        header_text = open(header_file, encoding="utf-8").read() if header_file else ""
        for name, head, first, _, _ in definitions(lines):
            names = name.split("::")
            constructor = len(names) >= 2 and names[-1].lstrip("~") == names[-2]
            named = len(names) == 2 and re.match(rf"^{names[0]}\s+{re.escape(name)}\b", head) \
                and re.search(rf"\bstatic\b[^;{{]*\b{names[1]}\s*\(", header_text)
            if not (constructor or named or names[-1] == "operator="):
                issues.append(f"line {first + 1}: {name} in the main file of the class; the main file holds only "
                              "the constructors: a small function goes into basic.cpp, an operator into "
                              "operators.cpp, a conversion that only forwards into conversions.cpp, any other "
                              "function into its own file named as the function")
    # an operator lives in operators.cpp
    if base != "operators":
        for name, _, first, _, _ in definitions(lines):
            if "operator" in name and name.split("::")[-1] != "operator=":
                issues.append(f"line {first + 1}: {name.split('::')[-1]} belongs into operators.cpp of the class")
    # conversions.cpp only forwards: a statement or two, no loop
    if base == "conversions":
        for name, _, first, _, code in definitions(lines):
            body = "\n".join(code)
            if re.search(r"\b(for|while|if)\b", body) or body.count(";") > 2:
                issues.append(f"line {first + 1}: {name} does more than forward to the other representation: "
                              "it gets its own file, named as the function")


def check_auxiliary_names(lines, issues):
    """The anonymous namespace of a library file is its auxiliary code: functions named aux_...,
    defined above MAIN (the markers themselves are checked by layout.py)."""
    at = layout.marker_lines(lines, "cpp")
    aux = at["AUXILIARY"][0] if at["AUXILIARY"] else None
    main = at["MAIN"][0] if at["MAIN"] else None
    in_anon = False
    for i, line in enumerate(lines):
        if line == "namespace {":
            in_anon = True
        elif line.rstrip() == "} // namespace" and in_anon:
            in_anon = False
        elif in_anon and line and not line.startswith((" ", "//", "}", "using", "struct", "class", "enum", "#")):
            m = re.match(r"^(?:[\w:<>,*&]+\s+)+[*&]?(\w+)\(", line)
            if not m or not line.rstrip().endswith(("{", ";", ",", "(")):
                continue
            # the end of the signature, which may run over several lines
            j = i
            while j + 1 < len(lines) and not lines[j].rstrip().endswith(("{", ";")):
                j += 1
            if not m.group(1).startswith("aux_"):
                issues.append(f"line {i + 1}: a function in an anonymous namespace should be called aux_{m.group(1)}")
            elif not lines[j].rstrip().endswith("{"):
                issues.append(f"line {i + 1}: auxiliary functions are defined above MAIN, not declared ahead")
    if aux is not None and main is not None and not any(line == "namespace {" for line in lines):
        issues.append("an AUXILIARY marker without an anonymous namespace: auxiliary code of a library "
                      "file is in one")


def check_sections(path, lines, issues):
    """The code of 120 lines or more (without the header) is split by section lines ('// Title
    ------...'): one more than it has hundreds of lines."""
    blocks = layout.read_header(lines, "//")
    # no code of its own: a line of closing brackets (the braces of every branch, #444) and an include (#452)
    size = sum(1 for line in lines[blocks[-1].end if blocks else 0:]
               if not layout.CLOSER.match(line) and not re.match(r"\s*#\s*include\b", line))
    # a banner per function is the section line of a basic.cpp
    if size < 120 or layout.is_per_function_file(rel(path)):
        return
    sections = sum(1 for line in lines if SECTION.match(line))
    needed = 1 + size // 100
    if sections < needed:
        issues.append(f"{size} lines of code need at least {needed} section lines "
                      f"('// Title ---...' up to column 100), found {sections}")


def check_not_empty(path, lines, issues):
    """A source file holds code below MAIN: a file whose MAIN section has none is deleted (#402); a
    header has no MAIN."""
    at = layout.marker_lines(lines, "cpp")
    if len(at["MAIN"]) != 1 or len(at["END"]) != 1:
        return
    body = lines[at["MAIN"][0] + 1:at["END"][0]]
    if not any(line.strip() and not layout.CLOSER.match(line) and not line.startswith(("namespace", "}"))
               for line in body):
        issues.append("no code under MAIN: delete the file (an inline constructor needs no main file)")


def check_line_length(path, lines, issues, limit=MAX_LINE_LENGTH):
    for i, line in enumerate(lines):
        # a tag of a CORA file cannot be wrapped: coverage.py reads it from one line
        if len(line) > limit and not LONG_TAG.match(line):
            issues.append(f"line {i + 1}: {len(line)} characters, at most {limit}")


def check_naming(path, code_lines, issues):
    """Types PascalCase; functions, variables and members snake_case (constants kName)."""
    for i, code in enumerate(code_lines):
        for m in re.finditer(r"\b(?:struct|class|enum class|enum)\s+(\w+)\s*[:{;]", code):
            if not re.match(r"^[A-Z][A-Za-z0-9]*$", m.group(1)):
                issues.append(f"line {i + 1}: the type '{m.group(1)}' is not PascalCase")
        # a camelCase name that the code defines or calls itself (not a member of another library)
        for m in re.finditer(r"(?<![\w.>~])(?:([A-Za-z_]\w*)::)?([a-z][a-z0-9]*[A-Z]\w*)\b", code):
            scope, name = m.group(1), m.group(2)
            foreign_scope = scope in FOREIGN_NAMESPACES or (scope and scope[0].islower()
                                                            and scope not in ("cora", "detail"))
            if code[:m.start()].rstrip().endswith("template"):  # obj.template member<...>(): a member
                continue
            if re.match(r"^k[A-Z]", name) or foreign_scope:
                continue
            if m.start() > 0 and code[m.start() - 1] == ":":  # a::b::name, the scope is a library
                continue
            issues.append(f"line {i + 1}: '{name}' is not snake_case")
        for m in re.finditer(r"\benum class (\w+)[^{]*\{([^}]*)\}", code):
            for value in re.findall(r"\b([A-Za-z]\w*)\b", m.group(2)):
                if value != value.lower():
                    issues.append(f"line {i + 1}: the enumerator '{value}' is not snake_case")


def check_file_name(path, issues):
    stem = os.path.splitext(os.path.basename(path))[0]
    if not re.match(r"^[a-z0-9_]+$", stem):
        issues.append(f"the file name '{stem}' is not snake_case")


def check_checks(path, code_lines, issues):
    """The guard of a public operation, checks.on() only in guarded functions, no raw throw."""
    r = rel(path)
    text = "\n".join(code_lines)
    if r != "src/global/error.cpp" and re.search(r"\bthrow\b", text):
        issues.append("a raw throw: use CORA_FAIL, in a check helper for an input")
    if "/private/" in r and "checks.on()" in text:
        issues.append("checks.on() under private/: the public entry point checks, private code never")
    for name, first, last in functions(code_lines):
        body = code_lines[first:last + 1]
        has_check = any("checks.on()" in l for l in body)
        guarded = any(re.search(r"\b(InputChecks|Validation)\s+checks\b", l) for l in body)
        if has_check and name.endswith("_impl"):
            issues.append(f"line {first + 1}: checks.on() in {name}: an _impl is unchecked")
        elif has_check and not guarded:
            issues.append(f"line {first + 1}: checks.on() in {name}, which has no guard "
                          "'InputChecks checks;'")
    if not is_operation_file(r) or cpp_only(path):
        return
    # below MAIN, every function but an _impl starts with the guard
    main = next((i for i, l in enumerate(read_lines(path)) if l == MAIN_MARKER), None)
    if main is None:
        return
    internal = set()  # `namespace detail { ... }` holds internals, not operations
    start = None
    for i, line in enumerate(code_lines):
        if line.startswith("namespace detail {"):
            start = i
        elif start is not None and line.startswith("}"):
            internal.update(range(start, i + 1))
            start = None
    for name, first, last in functions(code_lines):
        if first < main or first in internal or name.endswith("_impl") or name.startswith("operator"):
            continue
        body = [l.strip() for l in code_lines[first:last + 1]]
        opened = next(k for k, l in enumerate(body) if "{" in l)
        rest = [l for l in body[opened + 1:] if l]
        if not rest or not re.match(r"^(const )?(InputChecks|Validation) checks;\s*$", rest[0]):
            if body[opened].rstrip().endswith("}"):
                continue  # a one-line forwarding body
            if len(rest) == 2 and re.match(r"^return (detail::\w+|aux_\w+)\(.*\);$", rest[0]):
                continue  # forwards to a guarded entry (detail::dispatch) or to the aux_ that holds it
            issues.append(f"line {first + 1}: {name} should begin with 'InputChecks checks;'")


def check_options(path, lines, issues):
    text = "\n".join(lines)
    # an option is a string compared or a switch without a default (the default handles the rest)
    code = code_only(text)
    option = re.search(r'==\s*"[^"]+"', code) or (re.search(r"\bswitch\s*\(", code) and "default:" not in code)
    if option and not path.endswith(".h"):
        if "CORA_FAIL" not in text and "priv_check_" not in text:  # a shared helper refuses the option
            issues.append("it tests an option but never fails: an unknown option should raise an error")
    code = "\n".join(l for l in lines if not l.lstrip().startswith("//"))
    for m in re.finditer(r'CORA_FAIL\(\s*[\w:]+,\s*"((?:[^"\\]|\\.)*)"\s*\)|'
                         r'\[[&=]?\]\s*\{\s*return std::string\("((?:[^"\\]|\\.)*)"\)', code):
        message = m.group(1) or m.group(2)
        if len(message) < 20:
            issues.append(f"the error message '{message}' is not descriptive")


# The files that may name the solver behind linprog: the wrapper, its declaration and the solver.
SOLVER_FILES = ("src/global/linprog.cpp", "src/global/priv_linprog.h",
                "src/global/priv_linprog_simplex.cpp")


def check_solver_calls(path, code_lines, issues):
    """The solver of the linear programs is suggestion code: only linprog calls it."""
    if rel(path) in SOLVER_FILES:
        return
    for i, code in enumerate(code_lines):
        if re.search(r"\bpriv_linprog_simplex\b", code):
            issues.append(f"line {i + 1}: only linprog calls the solver; call linprog (check = false "
                          "for a candidate)")


# A question for the backend or the dtype; printing the backend's name is none.
BACKEND_QUESTION = re.compile(r"\bis_(torch|eigen|lean|host)\s*\(|\.backend_name\s*\(|\bDType::"
                              r"|\bbackend\s*\(\s*\)\s*\.\s*name\s*\(\s*\)\s*[!=]="
                              r"|[!=]=\s*backend\s*\(\s*\)\s*\.\s*name\s*\(\s*\)")


def check_backend_rule(issues_by_file):
    """The rule of check_one_code_path on samples: a comparison of the backend's name is a branch
    on the backend, its printing is not."""
    found, allowed = [], []
    check_one_code_path("src/sample.cpp", ['return backend().name() == "lean";',
                                           'if ("eigen" != backend().name()) {'], found)
    check_one_code_path("src/sample.cpp", ['text += " backend " + backend().name();',
                                           'return backend().name();'], allowed)
    if len(found) != 2 or allowed:
        issues_by_file["tests/global/test_coding_conventions.py"] = [
            "the rule on branches on the backend misses its samples"]


def check_one_code_path(path, code_lines, issues):
    r = rel(path)
    if BACKEND_FOLDER.search(r):
        return
    for i, code in enumerate(code_lines):
        if re.search(r"#\s*if(def|ndef)?\s.*CORACPP_(TORCH|PYTHON_TORCH)\b", code) or \
                BACKEND_QUESTION.search(code):
            # a branch on the backend
            issues.append(f"line {i + 1}: a branch on the backend or dtype; the data decides "
                          "(only global/backend and global/tensor ask)")


# A tensor made from raw numbers on the current backend, not like an operand.
FACTORY = re.compile(r"\bTensor::(zeros|ones|eye|from_data)\s*\(|\bTensor\s*\(\s*\{"
                     r"|\bTensor\s+\w+\s*[({]\s*\{|\bbackend\s*\(\s*\)\s*\.\s*make\s*\(")

# The attribute of a raw-number entry point (random sets, constants without a context).
FROM_NUMBERS = "CORA_FROM_NUMBERS"


def check_factories(path, code_lines, issues):
    """Library code makes tensors like an operand; only a function marked CORA_FROM_NUMBERS (and
    the tensor, backend and binding folders) makes them from raw numbers."""
    if BACKEND_FOLDER.search(rel(path)):
        return
    marked = set()
    for _, first, last in functions(code_lines):
        if code_lines[first].startswith(FROM_NUMBERS):
            marked.update(range(first, last + 1))
    for i, code in enumerate(code_lines):
        if FACTORY.search(code) and i not in marked:
            issues.append(f"line {i + 1}: a tensor from raw numbers on the current backend; make it "
                          f"like an operand (zeros_like, Tensor::like) or mark the function {FROM_NUMBERS}")


# A floating-point literal with a negative exponent (1e-8, 2.2e-16), or the machine epsilon.
SMALL_LITERAL = re.compile(r"(?<![\w.])\d+(?:\.\d*)?[eE]-(?:[4-9]|\d\d+)\b|\b(?:DBL|FLT)_EPSILON\b"
                           r"|numeric_limits\s*<[^>]*>\s*::\s*epsilon\s*\(")

# A tolerance or epsilon named thing set from an expression with a nonzero floating-point literal.
NAMED_LITERAL = re.compile(r"\b\w*(?:[Tt]ol|[Ee]ps)\w*\s*(?:=|\{)\s*([^;,]*)")

FLOAT_LITERAL = re.compile(r"(?<![\w.])(?:\d+\.\d*|\.\d+|\d+[eE][-+]?\d+)(?:[fF])?(?![\w.])")

# The Python default of a tol argument: py::arg("tol") = ..., "tol"_a = ..., def f(tol=...).
TOL_DEFAULT = re.compile(r"\"\w*tol\w*\"\s*(?:\)\s*|_a\s*)=\s*(py::none\(\)|[^,;)]+)"
                         r"|\bdef\b[^#]*?\b\w*tol\w*\s*=\s*([^,)]+)")


def is_zero_literal(text):
    return re.fullmatch(r"\s*-?0(?:\.0*)?\s*", text) is not None


def check_tolerance_literals(path, lines, issues):
    """No tolerance is a number of its own: the repository tolerance and the numerical thresholds
    live in tolerance.h, and a `tol` argument defaults to unset (None)."""
    code = code_only("\n".join(lines)).split("\n") if path.endswith((".h", ".cpp")) else []
    for i, line in enumerate(code):
        if SMALL_LITERAL.search(line):
            issues.append(f"line {i + 1}: a tolerance literal or the machine epsilon; use "
                          "default_tol, machine_eps or a numerics:: threshold (tolerance.h)")
            continue
        for m in NAMED_LITERAL.finditer(line):
            if any(not is_zero_literal(f) for f in FLOAT_LITERAL.findall(m.group(1))):
                issues.append(f"line {i + 1}: a tolerance set from a number; take it from "
                              "tolerance.h (default_tol, a numerics:: threshold) or leave it unset")
                break
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("//", "#")):
            continue
        for m in TOL_DEFAULT.finditer(line):
            value = (m.group(1) or m.group(2) or "").strip()
            if value not in ("py::none()", "None", "std::nullopt") and not is_zero_literal(value):
                issues.append(f"line {i + 1}: the tol argument defaults to {value}; it defaults "
                              "to unset (None), the repository tolerance")


def waiving(rule, check, path, lines, data, issues):
    """Runs check(path, data, found) and keeps the findings on lines that no
    `NOLINT(rule): reason` comment waives."""
    found = []
    check(path, data, found)
    # the findings that no waiver covers
    skip = layout.waived(lines, rule)
    for issue in found:
        m = re.match(r"line (\d+):", issue)
        if not (m and int(m.group(1)) - 1 in skip):
            issues.append(issue)


def check_source(path):
    lines = read_lines(path)
    code_lines = code_only("\n".join(lines)).split("\n")
    issues = []
    issues.extend(layout.check_file(rel(path), lines))
    check_operation_docstring(path, lines, issues)
    check_auxiliary_names(lines, issues)
    check_sections(path, lines, issues)
    check_not_empty(path, lines, issues)
    check_one_purpose(path, lines, issues)
    check_line_length(path, lines, issues)
    check_file_name(path, issues)
    waiving("naming", check_naming, path, lines, code_lines, issues)
    check_checks(path, code_lines, issues)
    check_options(path, lines, issues)
    # the waivers of the rules
    waiving("backend", check_one_code_path, path, lines, code_lines, issues)
    waiving("backend", check_factories, path, lines, code_lines, issues)
    waiving("tolerance", check_tolerance_literals, path, lines, lines, issues)
    return issues


# --------------------------------------------------------------- tests and examples

def operation_tests(path):
    """The class, the operation and the test files of an operation file."""
    parts = rel(path).split("/")
    op, cls, area = os.path.splitext(parts[-1])[0], parts[-2], "/".join(parts[1:-2])
    pattern = f"tests/{area}/{cls}/test_{cls}_{op}*.cpp" if area else f"tests/{cls}/test_{cls}_{op}*.cpp"
    return pattern, files(pattern)


def enum_classes():
    """The names of the `enum class` types of the public headers: every value of one is valid."""
    names = set()
    for header in files("include/**/*.h"):
        names.update(re.findall(r"\benum class (\w+)", "\n".join(read_lines(header))))
    return names


def has_no_wrong_value(parameter, enums):
    """Whether a parameter of a definition cannot be wrong: it has no name (`const std::string &`,
    `Tol`: the function ignores it), or its type is an `enum class` (every value is valid)."""
    if re.search(r"[&*>]\s*$", parameter) or len(parameter.split()) <= 1:
        return True
    words = re.sub(r"[&*]", " ", parameter).replace("const ", " ").split()
    return len(words) >= 2 and words[-2].split("::")[-1] in enums


def takes_no_input(path):
    """Whether every definition of the operation in its file has no parameter that can be wrong:
    none, or only unnamed or enum ones (`Zonotope Zonotope::abs() const`): no input to refuse."""
    stem = os.path.splitext(os.path.basename(path))[0]
    code = code_only("\n".join(read_lines(path)))
    # a second class of the folder prefixes its files (td3_agent_target_values: Td3Agent::target_values)
    words = stem.split("_")
    signatures = []
    for op in ("_".join(words[k:]) for k in range(len(words))):
        signatures = re.findall(rf"::{re.escape(op)}(?:_impl)?\s*\(([^)]*)\)\s*(?:const)?\s*(?:noexcept)?"
                                r"\s*(?:override)?\s*\{", code)
        if signatures:
            break
    enums = enum_classes()
    return bool(signatures) and all(
        all(has_no_wrong_value(p.strip(), enums) for p in sig.split(",") if p.strip()) for sig in signatures)


# Tests owed: #385; the list may only shrink: a new file without a test fails.
TESTS_OWED = (
    # src/dynamics/nonlin_das_sys
    "src/dynamics/nonlin_das_sys/constraints.cpp",
    "src/dynamics/nonlin_das_sys/constraints_columns.cpp",
    "src/dynamics/nonlin_das_sys/dynamics_columns.cpp",
    "src/dynamics/nonlin_das_sys/hessian_enclosure.cpp",
    "src/dynamics/nonlin_das_sys/jacobian.cpp",
    "src/dynamics/nonlin_das_sys/jacobian_columns.cpp",
    "src/dynamics/nonlin_das_sys/newton_algebraic.cpp",
    "src/dynamics/nonlin_das_sys/priv_validate_points.cpp",
    "src/dynamics/nonlin_das_sys/validate_state.cpp",
    "src/dynamics/nonlin_das_sys/variables.cpp",
    # src/dynamics/nonlinear_sys
    "src/dynamics/nonlinear_sys/dynamics_columns.cpp",
    "src/dynamics/nonlinear_sys/enclosure.cpp",
    "src/dynamics/nonlinear_sys/hessian.cpp",
    "src/dynamics/nonlinear_sys/hessian_enclosure.cpp",
    "src/dynamics/nonlinear_sys/jacobian.cpp",
    "src/dynamics/nonlinear_sys/jacobian_columns.cpp",
    "src/dynamics/nonlinear_sys/third_order_enclosure.cpp",
    "src/dynamics/nonlinear_sys/validate_point.cpp",
    "src/dynamics/nonlinear_sys/validate_vectors.cpp",
    "src/dynamics/nonlinear_sys/variables.cpp",
    # src/dynamics/trajectory
    "src/dynamics/trajectory/initial_state.cpp",
    # src/sets/con_poly_zono
    "src/sets/con_poly_zono/empty.cpp",
    "src/sets/con_poly_zono/isequal.cpp",
    "src/sets/con_poly_zono/origin.cpp",
    "src/sets/con_poly_zono/representsa.cpp",
    # src/sets/con_zonotope
    "src/sets/con_zonotope/factor_polytope_of.cpp",
    "src/sets/con_zonotope/factor_programs.cpp",
    # src/sets/interval
    "src/sets/interval/from_matrix_bounds.cpp",
    # src/sets/level_set
    "src/sets/level_set/fun_han.cpp",
    "src/sets/level_set/gradient.cpp",
    # src/sets/taylm
    "src/sets/taylm/from_interval.cpp",
    "src/sets/taylm/from_zonotope_and_box.cpp",
    "src/sets/taylm/priv_check_order.cpp",
    # src/specification/stl
    "src/specification/stl/and_.cpp",
    "src/specification/stl/from.cpp",
    "src/specification/stl/interval.cpp",
    "src/specification/stl/isequal.cpp",
    "src/specification/stl/stl_cmp_dual.cpp",
    "src/specification/stl/stl_cmp_negate.cpp",
    "src/specification/stl/stl_expr_is_linear.cpp",
    "src/specification/stl/stl_expr_isequal.cpp",
    "src/specification/stl/stl_expr_minus.cpp",
    "src/specification/stl/stl_expr_plus.cpp",
    "src/specification/stl/stl_expr_times.cpp",
    "src/specification/stl/stl_expr_to_string.cpp",
    "src/specification/stl/stl_expr_variable_names.cpp",
    "src/specification/stl/stl_expr_variables.cpp",
    "src/specification/stl/stl_sort_names.cpp",
)


def cpp_only(path):
    """Whether the file says `CORA.cpp only: <reason>`: a member of the C++ class that CORA has no file
    for; the tests of the operations that call it cover it, it needs no test of its own."""
    return any(line.startswith("// CORA.cpp only:") for line in header_comment(read_lines(path)))


def check_tests_exist(issues_by_file):
    owed = set(TESTS_OWED)
    for path in files("src/**/*.cpp"):
        if not is_operation(path):
            continue
        pattern, found = operation_tests(path)
        issues = issues_by_file.setdefault(rel(path), [])
        if rel(path) in owed:
            # a file that has its test now leaves the list: the list may only shrink
            if found:
                issues.append("it has a test now: remove it from TESTS_OWED")
            # only the test is owed: the findings of the other rules stay
            if not issues:
                del issues_by_file[rel(path)]
            continue
        if not found:
            issues.append(f"no test: expected {pattern}")
            continue
        # comments do not count: a real call is required
        text = code_only("\n".join("\n".join(read_lines(f)) for f in found))
        if not takes_no_input(path) and not re.search(r"\braises\(", text):
            issues.append(f"its tests ({pattern}) call it with no invalid input: "
                          "test::raises(f, Error::<identifier>)")
        # the checks-off test is required
        if "ChecksScope" not in text:
            issues.append(f"its tests ({pattern}) never call it with the checks off: ChecksScope")
        if not issues:
            del issues_by_file[rel(path)]


def check_example(path):
    """An example named example_* is split into sections ('// Parameters ----...'); the markers
    and the docstring are checked for every file by layout.py."""
    lines = read_lines(path)
    issues = []
    comment = "//" if path.endswith(".cpp") else "#"
    if sum(1 for line in lines if SECTION.match(line)) < 2:
        issues.append(f"the example should be split into sections ('{comment} Parameters ----...')")
    check_file_name(path, issues)
    if path.endswith(".cpp"):
        check_naming(path, code_only("\n".join(lines)).split("\n"), issues)
    return issues


def check_test_files(issues_by_file):
    for path in files("tests/**/test_*.cpp") + files("tests/**/*.h"):
        lines = read_lines(path)
        found = []
        check_line_length(path, lines, found, limit=110)
        check_file_name(path, found)
        check_naming(path, code_only("\n".join(lines)).split("\n"), found)
        if found:
            issues_by_file.setdefault(rel(path), []).extend(found)


def python_naming(path, lines):
    """Functions snake_case, classes PascalCase; a method of a class that derives from a library
    class (`unittest.TestCase`) keeps the library's names (setUp). `NOLINTBEGIN(naming): reason`
    waives a stretch (a bridge that keeps CORA's names)."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError as error:
        return [f"line {error.lineno}: syntax error"]
    skip, found = layout.waived(lines, "naming"), []
    foreign = {id(item) for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
               and any(isinstance(b, ast.Attribute) for b in node.bases) for item in node.body}
    for node in ast.walk(tree):
        if node.__class__ not in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef) \
                or node.lineno - 1 in skip or id(node) in foreign:
            continue
        pattern = r"^_?[A-Z][A-Za-z0-9]*$" if isinstance(node, ast.ClassDef) else r"^_?_?[a-z0-9_]+$"
        if not re.match(pattern, node.name):
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            found.append(f"line {node.lineno}: the {kind} '{node.name}' is not "
                         f"{'PascalCase' if kind == 'class' else 'snake_case'}")
    return found


def check_python_files(issues_by_file):
    """The Python package, its tests and examples: a docstring naming the file, line lengths,
    snake_case functions."""
    for path in (files("src/global/python/cora/**/*.py") + files("tests/python/test_*.py")
                 + files("examples/python/**/*.py") + files("examples/vnncomp/**/*.py")
                 + files("scripts/**/*.py")):
        lines = read_lines(path)
        found = []
        stem = os.path.splitext(os.path.basename(path))[0]
        is_test = "/tests/" in path.replace("\\", "/")
        if "/src/" in path.replace("\\", "/"):
            check_line_length(path, lines, found)
            check_tolerance_literals(path, lines, found)
        elif is_test:
            check_line_length(path, lines, found, limit=110)
        if not stem.startswith("_"):
            check_file_name(path, found)
        found.extend(python_naming(path, lines))
        if found:
            issues_by_file.setdefault(rel(path), []).extend(found)


def check_python_tests_cover_the_api(issues_by_file):
    """Every class with a header of its own (include/cora/<area>/<class>/<class>.h) has a Python
    test file: tests/python/test_<class>*.py."""
    for header in [h for root in CLASS_HEADER_ROOTS for h in files(root + "*/*.h")]:
        folder = os.path.basename(os.path.dirname(header))
        if folder in WITHOUT_PYTHON_TEST:
            continue
        if os.path.splitext(os.path.basename(header))[0] == folder and not files(f"tests/python/test_{folder}*.py"):
            issues_by_file.setdefault(rel(header), []).append(
                f"no Python test for {folder}: expected tests/python/test_{folder}*.py")


# --------------------------------------------------------------- tensor operations

OPS_DEF = "include/cora/global/tensor/ops.def"

OP_ROW = re.compile(r'^CORA_TENSOR_OP\((\w+), (\w+), (\w+), (\w+), (\d+), "(.*)"\)$')

GRADCHECK_TEST = "tests/global/tensor/test_tensor_gradcheck_torch.cpp"

TENSOR_DOC = "docs/tensor.md"

DOC_ROW = re.compile(r"^\| `(\w+)` \| (\w+) \| (\w+) \| (\w+)(?: (\d+))? \|")


def tensor_ops():
    """The rows of ops.def: name, kind, gradient, agreement, k."""
    rows = []
    for line in read_lines(os.path.join(ROOT, OPS_DEF)):
        m = OP_ROW.match(line)
        if m:
            rows.append(m.groups()[:5])
    return rows


def check_tensor_ops(issues_by_file):
    """A gradcheck per operation that passes gradients; docs/tensor.md lists every operation with
    the kind, gradient tag and agreement of ops.def, and no other."""
    rows = tensor_ops()
    test = "\n".join(read_lines(os.path.join(ROOT, GRADCHECK_TEST)))
    for name, _, gradient, _, _ in rows:
        if gradient != "not_differentiable" and f'gradcheck("{name}"' not in test:
            issues_by_file.setdefault(GRADCHECK_TEST, []).append(
                f"no gradcheck(\"{name}\", ...): {name} is {gradient} in ops.def")
    doc = {}
    for line in read_lines(os.path.join(ROOT, TENSOR_DOC)):
        m = DOC_ROW.match(line)
        if m:
            name, kind, gradient, agreement, k = m.groups()
            doc[name] = (kind, gradient, agreement, k or "0")
    for name, kind, gradient, agreement, k in rows:
        if doc.pop(name, None) != (kind, gradient, agreement, k):
            issues_by_file.setdefault(TENSOR_DOC, []).append(
                f"the row of `{name}` should read: | `{name}` | {kind} | {gradient} | "
                f"{agreement}{'' if agreement == 'exact' else ' ' + k} |")
    for name in doc:
        issues_by_file.setdefault(TENSOR_DOC, []).append(f"`{name}` is not an operation of ops.def")


# --------------------------------------------------------------- duplicated code

TOKEN = re.compile(r"[A-Za-z_]\w*|\d[\w.]*|::|->|[^\s\w]")


DECLARATION_START = re.compile(r"^\s+(?:static\s+|virtual\s+|explicit\s+)*[\w:<>,*&\s]+?[\w~]+\(")


def declaration_lines(code, begin, end):
    """The lines of a header's member function declarations that have no body: from a line that
    opens `type name(` to the line that ends the statement with `;`, with no `{` and no `return`
    on the way."""
    out, i = set(), begin + 1
    while i < end:
        if DECLARATION_START.match(code[i]):
            j = i
            while j < end and not code[j].rstrip().endswith((";", "{", "}")):
                j += 1
            block = code[i:j + 1]
            if j < end and code[j].rstrip().endswith(";") and not any("{" in l or "return" in l for l in block):
                out.update(range(i, j + 1))
                i = j + 1
                continue
        i += 1
    return out


def tokens(path):
    """The tokens of the code between BEGIN CODE and END OF CODE, literals abstracted, with the
    line of each; preprocessor lines and a header's declarations without a body are left out."""
    lines = read_lines(path)
    begin = lines.index(BEGIN_MARKER) if BEGIN_MARKER in lines else 0
    end = lines.index(END_MARKER) if END_MARKER in lines else len(lines)
    code = code_only("\n".join(lines)).split("\n")
    skip = (declaration_lines(code, begin, end) if path.endswith(".h") else set()) | layout.waived(
        lines, "clones")
    out = []
    for i in range(begin + 1, end):
        if code[i].lstrip().startswith("#") or i in skip:
            continue
        for t in TOKEN.findall(code[i]):
            out.append(("0" if t[0].isdigit() else t, i + 1))
    return out


def check_clones(issues_by_file):
    """Code repeated in two places (token clones of CLONE_TOKENS tokens): merge it into one
    function. Lines under `NOLINTBEGIN(clones): <reason>` are left out (rows that repeat by design)."""
    seen = {}
    sources = [p for p in files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h")
               ]
    reported = set()
    for path in sources:
        toks = tokens(path)
        kinds = [t for t, _ in toks]
        i = 0
        while i + CLONE_TOKENS <= len(kinds):
            key = hash(tuple(kinds[i:i + CLONE_TOKENS]))
            where = (rel(path), toks[i][1], i)
            if key in seen:
                other = seen[key]
                if other[0] != where[0] or i - other[2] >= CLONE_TOKENS:
                    pair = (other[0], where[0])
                    if pair not in reported:
                        reported.add(pair)
                        issues_by_file.setdefault(where[0], []).append(
                            f"line {where[1]}: {CLONE_TOKENS} tokens repeat {other[0]} line {other[1]}; "
                            "merge them into one function")
                    # the window moves past a clone
                    i += CLONE_TOKENS
                    continue
            else:
                seen[key] = where
            i += 1


def check_build_jobs(issues_by_file):
    """A build names its number of jobs: a bare `--parallel` (or `-j`) means unlimited with make,
    which runs a CI runner out of memory."""
    bare = re.compile(r"(--parallel|\s-j)(?=\s*(\\|$|&&|\||;|--\s))")
    for path in (files("scripts/**/*.sh") + files("examples/vnncomp/*.sh") + files(".github/workflows/*.yml")
                 + files("cmake/**/*.cmake")):
        for i, line in enumerate(read_lines(path)):
            if not line.lstrip().startswith("#") and "cmake --build" in line and bare.search(line):
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {i + 1}: a build without a number of jobs; pass --parallel <n>")


def check_nolint(issues_by_file):
    """A suppression names the checks and the reason: `// NOLINT(check): reason` (also NOLINTNEXTLINE,
    NOLINTBEGIN, in Python after the comment sign); a bare NOLINT silences every check without a word."""
    marker = re.compile(r"\bNOLINT(?:NEXTLINE|BEGIN)?\b(?!\([^)]+\):\s*\S)")
    paths = [p for pattern in ("src/**/*.cpp", "src/**/*.h", "include/**/*.h", "tests/**/*.cpp",
                               "tests/**/*.h", "examples/**/*.cpp")
             for p in files(pattern)]
    paths += [p for folder in ("src", "tests", "scripts", "examples") for p in files(f"{folder}/**/*.py")]
    for path in paths:
        for i, line in enumerate(read_lines(path)):
            text = re.search(r"#.*", line) if path.endswith(".py") else re.search(r".*", line)
            if text and marker.search(text.group(0)):
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {i + 1}: NOLINT without checks and a reason: // NOLINT(check): why")


def check_portable_types(issues_by_file):
    """C++ that builds with MSVC: `ssize_t` is POSIX (MSVC has none); use py::ssize_t in the
    bindings and std::ptrdiff_t elsewhere."""
    bare = re.compile(r"(?<![:\w])ssize_t\b")
    for path in files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h") + files("tests/**/*.cpp"):
        for i, line in enumerate(code_only("\n".join(read_lines(path))).split("\n")):
            if bare.search(line):
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {i + 1}: ssize_t is POSIX; use py::ssize_t or std::ptrdiff_t")


# Python names whose C++ home is `cora` itself: Tensor and its machinery (cora::tensor::Tensor is a using-declaration)
CPP_HOME_CORA = {"Tensor", "tensor_ops", "default_tol", "Option"}  # Option: the limits of an option

# a name that a Python module re-exports as a submodule is no declaration
PY_SUBMODULES = {"rl", "dynamics", "nn", "sets", "tensor", "specification", "plotting", "errors", "lean"}


def cpp_homes(name):
    """The namespaces in which headers declare `name` (a class, struct, enum, alias or free function)."""
    n = re.escape(name)
    declaration = re.compile(rf"^(?:(?:class|struct|enum class|enum) {n}\b[^;]*$|using {n} =|[\w:<>,&*\s]+\b{n}\()")
    homes = set()
    for path in files("include/**/*.h") + files("src/**/*.h"):
        if "/private/" in rel(path) or rel(path).startswith(("src/global/python/", "include/cora/global/oracle/")):
            continue  # the oracle's classes of the same names are cora::lean's, not the library's
        for line in read_lines(path):
            if line[:1].strip() and declaration.match(line) and not line.startswith(("//", "#", "return")):
                homes.add(layout.module_namespace(rel(path)))
                break
    return homes


def check_namespaces_match_python(issues_by_file):
    """Each public Python name is declared in C++ in the namespace that its Python module is named after:
    cora.sets.Zonotope is cora::sets::Zonotope. A name without a C++ declaration (Python only) is skipped."""
    found = []
    for module, names in python_homes().items():
        expected = module.replace(".", "::")
        for name in names:
            if name in PY_SUBMODULES:
                continue
            homes = cpp_homes(name)
            if homes and expected not in homes and not (name in CPP_HOME_CORA and homes == {"cora"}):
                found.append(f"{name} is in {module} but declared in {', '.join(sorted(homes))}")
    if found:
        issues_by_file["include/cora"] = found


# The collecting headers are for users (#485): no file of src/ or include/ includes one but the umbrella header.
COLLECTING_HEADERS = ("include/cora/dynamics/algorithms.h", "include/cora/nn/train/options.h",
                      "include/cora/nn/rl/options.h")
COLLECTING_USERS = ("include/cora/cora.h",)

# The folders whose headers hold one options struct each, named after it in snake_case (#485).
ONE_STRUCT_FOLDERS = ("include/cora/dynamics/*/algorithms/", "include/cora/nn/neural_network/options/",
                      "include/cora/nn/train/options/", "include/cora/nn/rl/options/")
HEADERS_WITH_SEVERAL = {}  # header -> the reason it holds several


def check_collecting_headers(issues_by_file):
    """A collecting header holds only includes, and nothing in src/ or include/ includes it, so that a file
    includes what it uses."""
    for header in COLLECTING_HEADERS:
        code = [line for line in read_lines(os.path.join(ROOT, header)) if line and not line.startswith("//")]
        extra = [line for line in code if not line.startswith(("#include", "#pragma once"))]
        if extra:
            issues_by_file.setdefault(header, []).append(f"a collecting header only includes: {extra[0]}")
    names = {header.split("include/")[1] for header in COLLECTING_HEADERS}
    for path in files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h"):
        if rel(path) in COLLECTING_HEADERS or rel(path) in COLLECTING_USERS:
            continue
        for number, line in enumerate(read_lines(path), 1):
            found = re.match(r'#include "([^"]+)"', line)
            if found and found.group(1) in names:
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {number}: {found.group(1)} is for users; include the header of what the file uses")


def check_one_struct_per_header(issues_by_file):
    """A struct with fields(), or an options struct of nn (named ...Options), stands in the header of its name, as
    Standard in standard.h and RefineOptions in refine_options.h, unless the header is listed in
    HEADERS_WITH_SEVERAL with its reason."""
    for folder in ONE_STRUCT_FOLDERS:
        for path in files(folder + "*.h"):
            text = "\n".join(read_lines(path))
            bodies = {name: body for name, body in re.findall(r"^struct (\w+)(?: : [\w:]+)? \{\n(.*?)^\};", text,
                                                              re.M | re.S)}
            heads = re.findall(r"^struct (\w+)(?: : [\w:]+)? \{", text, re.M)
            structs = [name for name in heads if "fields()" in bodies.get(name, "") or name.endswith("Options")]
            stem = os.path.splitext(os.path.basename(path))[0]
            if rel(path) in HEADERS_WITH_SEVERAL:
                continue
            for name in structs:
                snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
                if snake != stem or len(structs) > 1:
                    issues_by_file.setdefault(rel(path), []).append(
                        f"struct {name} is an options struct: it stands alone in {snake}.h (or the header is listed in "
                        "HEADERS_WITH_SEVERAL with the reason)")


def check_algorithms_registered(issues_by_file):
    """Every algorithm struct (one with a static name in a dynamics/<class>/algorithms/) has its line
    register_algorithm<alg::Name>(...) in src/dynamics/<class>/algorithms/, so that choices and help
    list it; the structs of NOT_AN_ALG are chosen by another option, with the reason."""
    registered = set()
    for path in files("src/dynamics/*/algorithms/*.cpp"):
        registered |= set(re.findall(r"register_algorithm<alg::(\w+)>", "\n".join(read_lines(path))))
    for path in files("include/cora/dynamics/*/algorithms/*.h"):
        text = "\n".join(read_lines(path))
        for name, body in re.findall(r"^struct (\w+) \{\n(.*?)^\};", text, re.M | re.S):
            algorithm = "static constexpr const char *name" in body
            if algorithm and name not in registered and name not in NOT_AN_ALG:
                issues_by_file.setdefault(rel(path), []).append(
                    f"the algorithm {name} has no line register_algorithm<alg::{name}>(...) in "
                    "src/dynamics/<class>/algorithms/<class>_<operation>.cpp (or it is listed in NOT_AN_ALG)")


# The framework of every algorithm (#556): in dynamics/dynamics/algorithms/, whoever uses it.
ALGORITHM_FRAMEWORK = ("algorithm.h", "common_options.h", "flow.h", "name_of.h", "register_algorithm.h", "steps.h",
                       "algorithm_registry.cpp", "common_options.cpp", "built_in.h")


def dynamics_class(r):
    """The class folder of a file below dynamics/ (the parts of the hybrid automaton are its), else None."""
    found = re.match(r"(?:src|include/cora)/dynamics/(\w+)/", r)
    return found.group(1) if found else None


def check_algorithm_homes(issues_by_file):
    """An algorithm lives with the most specific class that all its users share (#556): no top-level algorithms/,
    the registrations in src/dynamics/<class>/algorithms/<class>_<operation>.cpp, and a header of
    dynamics/dynamics/algorithms/ used by two classes at least (or ALGORITHM_FRAMEWORK)."""
    # 1. nothing in a top-level dynamics/algorithms/
    for root in ("include/cora/dynamics/algorithms/", "src/dynamics/algorithms/", "tests/dynamics/algorithms/"):
        for path in files(root + "**/*"):
            issues_by_file.setdefault(rel(path), []).append(
                "an algorithm lives with its class: dynamics/<class>/algorithms/, the shared ones and the framework "
                "in dynamics/dynamics/algorithms/ (docs/architecture.md)")
    # 2. the registrations stand in the folder of their class, in a file named <class>_<operation>.cpp
    for path in files("src/**/*.cpp"):
        r = rel(path)
        if not re.search(r"^\s*register_algorithm<", "\n".join(read_lines(path)), re.M):
            continue
        cls = dynamics_class(r)
        if not (cls and r.startswith(f"src/dynamics/{cls}/algorithms/{cls}_")):
            issues_by_file.setdefault(r, []).append(
                "register_algorithm stands in src/dynamics/<class>/algorithms/<class>_<operation>.cpp")
    # 3. a shared header is used by two classes at least
    users = {}
    for path in files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h"):
        cls = dynamics_class(rel(path))
        for line in read_lines(path):
            found = re.match(r'#include "cora/dynamics/dynamics/algorithms/(\w+\.h)"', line)
            if found and cls not in (None, "dynamics"):
                users.setdefault(found.group(1), set()).add(cls)
    for path in files("include/cora/dynamics/dynamics/algorithms/*.h"):
        name = os.path.basename(path)
        if name not in ALGORITHM_FRAMEWORK and len(users.get(name, ())) < 2:
            issues_by_file.setdefault(rel(path), []).append(
                f"only {', '.join(sorted(users.get(name, ()))) or 'no class'} uses it: it lives in "
                "dynamics/<class>/algorithms/ (or it is framework: ALGORITHM_FRAMEWORK)")


def check_message_names(issues_by_file):
    """A message of CORA_FAIL, CORA_FAIL_AT or warn holds only its text: the names of the call
    ("LinearSys.reach: ") are put in front automatically (error.h), so no literal starts with one."""
    call = re.compile(r"\b(?:CORA_FAIL(?:_AT|_HELP)?\s*\(\s*[\w:]+\s*,|\bwarn\s*\(\s*Warning::\w+\s*,)"
                      r"[\s(]*(?:std::string\()?\"([A-Za-z_][\w:.]*(?:\(\))?): ")
    # a name in a variable as well (not `who`, help's spelling, nor `label`, a name of options)
    named = re.compile(r"\b(?:CORA_FAIL(?:_AT|_HELP)?\s*\(\s*[\w:]+\s*,|\bwarn\s*\(\s*Warning::\w+\s*,)"
                       r"[\s(]*(?:std::string\()?((?!who\b|label\b)[A-Za-z_][\w.]*(?:\(\))?)\)? \+ \": ")
    for path in files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h"):
        text = "\n".join(read_lines(path))
        for found in list(call.finditer(text)) + list(named.finditer(text)):
            line = text.count("\n", 0, found.start()) + 1
            issues_by_file.setdefault(rel(path), []).append(
                f"line {line}: the message starts with the name '{found.group(1)}: '; the name is "
                "put in front automatically, so leave it out")


def check_id_descriptions(issues_by_file):
    """Every row of errors.def and warnings.def has its one-line description (the meaning column),
    which help, the records and the Python classes show: the one source of it."""
    row = re.compile(r'^CORA_(?:ERROR|WARNING)\((\w+),\s*"[^"]*",\s*"([^"]*)"\)', re.M)
    for name in ("errors.def", "warnings.def"):
        path = os.path.join(ROOT, "include", "cora", "global", name)
        text = "\n".join(read_lines(path))
        rows = row.findall(text)
        if len(rows) != len(re.findall(r"^CORA_(?:ERROR|WARNING)\(", text, re.M)):
            issues_by_file.setdefault(rel(path), []).append("a row is not (name, \"id\", \"meaning\")")
        for ident, meaning in rows:
            if len(meaning.split()) < 3:
                issues_by_file.setdefault(rel(path), []).append(
                    f"{ident} has no description of at least three words")


def check_call_classes(issues_by_file):
    """Every folder with sources has its row in src/global/call_classes.def, the class that names
    its free functions in messages (private/ and algorithms/ count as the folder above them)."""
    table = os.path.join(ROOT, "src", "global", "call_classes.def")
    listed = set(re.findall(r'^CORA_FOLDER\("([^"]*)"', "\n".join(read_lines(table)), re.M))
    folders = set()
    for root in ("src", "include/cora"):
        for path in files(f"{root}/**/*.cpp") + files(f"{root}/**/*.h"):
            folder = os.path.dirname(os.path.relpath(path, os.path.join(ROOT, root))).replace(os.sep, "/")
            folder = re.sub(r"(^|/)(private|algorithms)(?=/|$)", "", folder).strip("/")
            if folder and not folder.startswith("global/python"):
                folders.add(folder)
    for folder in sorted(folders - listed):
        issues_by_file.setdefault("src/global/call_classes.def", []).append(
            f"the folder {folder} has no row CORA_FOLDER(\"{folder}\", \"Class\")")


def check_colour_literals(issues_by_file):
    """Every colour is a name of cora_color (src/global/plot/color.cpp, its one list): no "#rrggbb",
    0xrrggbb or Color(<numbers>) in the code of src/, include/ or the Python package elsewhere
    (comments may name a value; the tests may use any)."""
    literal = re.compile(r"(?<![\w&])#[0-9A-Fa-f]{6}\b|\b0x[0-9A-Fa-f]{6}\b|\bColor(?:\s+\w+)?\s*[({]\s*[-\d.]")
    paths = files("src/**/*.cpp") + files("src/**/*.h") + files("include/**/*.h")
    for path in paths + files("src/global/python/cora/**/*.py"):
        if rel(path) == "src/global/plot/color.cpp":
            continue
        comment = "#" if path.endswith(".py") else "//"
        for k, line in enumerate(read_lines(path), 1):
            found = literal.search(_without_comment(line, comment))
            if found:
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {k}: the colour literal '{found.group(0)}'; name it in "
                    "src/global/plot/color.cpp and use cora_color(\"CORA:<name>\")")


def _without_comment(line, comment):
    """A line without its comment: the text before the first `comment` outside a string."""
    quote = None
    for i, c in enumerate(line):
        if quote:
            quote = None if c == quote and line[i - 1] != "\\" else quote
        elif c in "\"'":
            quote = c
        elif line.startswith(comment, i) and not (comment == "#" and i > 0 and line[i - 1] in "\"'"):
            return line[:i]
    return line


def check_algorithms_by_name(issues_by_file):
    """Every operation that takes an algorithm (an Operation of register_algorithm.h) has the
    overload that takes it by name, `std::string_view name` among its parameters, in the header of
    its class, so that C++ calls it as Python does: sys.reach(problem, "standard", options)."""
    text = "\n".join(read_lines("include/cora/dynamics/dynamics/algorithms/register_algorithm.h"))
    pairs = sorted(set(re.findall(r"Operation<\s*(\w+),\s*\w+,\s*op_(\w+),", text)))
    for cls, operation in pairs:
        headers = files(f"include/cora/**/{snake(cls)}.h")
        found = any(re.search(rf"\b{operation}\([^;{{]*std::string_view name", "\n".join(read_lines(h)))
                    for h in headers)
        if not found:
            issues_by_file.setdefault(rel(headers[0]) if headers else "register_algorithm.h", []).append(
                f"{cls}.{operation} takes an algorithm but has no overload that takes it by name "
                f"({operation}(..., std::string_view name, const Options &options = {{}}))")


def snake(name):
    """The file stem of a class: LinearSysDT -> linear_sys_dt, NonlinDASys -> nonlin_das_sys."""
    return {"NonlinDASys": "nonlin_das_sys"}.get(name, re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower())


def check_layout_of_the_rest(issues_by_file):
    """The layout of every C++ and Python file outside src/ and include/ (checked with their
    other rules): tests (the micro-benchmarks of tests/performance included), examples, scripts."""
    for folder in ("tests", "examples", "scripts"):
        for pattern in ("**/*.cpp", "**/*.h", "**/*.py"):
            for path in files(f"{folder}/{pattern}"):
                found = layout.check_file(rel(path), read_lines(path))
                if found:
                    issues_by_file.setdefault(rel(path), []).extend(found)


def check_layout_of_other_files(issues_by_file):
    """The layout of the shell, CMake and .def files (layout.check_other_file): docstring, author
    block, the BEGIN CODE and END OF CODE markers, a comment per 20 lines of code."""
    # the files by pattern; a build directory is skipped
    patterns = ("CMakeLists.txt", "*/CMakeLists.txt", "tests/*/*/CMakeLists.txt",
                "scripts/**/*.sh", "examples/vnncomp/*.sh", "scripts/**/*.cmake", "include/**/*.def",
                "src/**/*.def")
    for path in sorted({p for pattern in patterns for p in files(pattern)}):
        if "/build" in rel(path) or rel(path).startswith("build"):
            continue
        found = layout.check_other_file(rel(path), read_lines(path))
        if found:
            issues_by_file.setdefault(rel(path), []).extend(found)


def check_docstring_list(issues_by_file):
    """The list of the library files that do not follow the docstring rules yet (scripts/ci/docstring_rules.py)
    holds existing files once each, in order, and only shrinks: it adds nothing to the list of origin/main."""
    listed = [line.strip() for line in read_lines(docstring_rules.LIST_FILE) if line.strip()]
    name = rel(docstring_rules.LIST_FILE)
    found = [f"{path} is listed but does not exist" for path in listed if not os.path.isfile(os.path.join(ROOT, path))]
    if listed != sorted(set(listed)):
        found.append("the list is sorted, one path per line, each once (python scripts/ci/docstring_rules.py --shrink)")
    # a new file is never added: nothing is listed that the list of the base does not have
    base = subprocess.run(["git", "show", f"origin/main:{name}"], cwd=ROOT, capture_output=True, text=True, check=False)
    if base.returncode == 0:
        found += [f"{path} is new on the list: a new or touched file follows the docstring rules instead"
                  for path in listed if path not in base.stdout.split("\n")]
    if found:
        issues_by_file[name] = found


def check_steps_list(issues_by_file):
    """The list of the private files that do not follow the step rules yet (scripts/ci/steps_unconverted.txt)
    holds existing files once each, in order, and only shrinks: it adds nothing to the list of origin/main."""
    listed = [line.strip() for line in read_lines(layout.STEPS_LIST) if line.strip()]
    name = rel(layout.STEPS_LIST)
    found = [f"{path} is listed but does not exist" for path in listed if not os.path.isfile(os.path.join(ROOT, path))]
    if listed != sorted(set(listed)):
        found.append("the list is sorted, one path per line, each once (python3 scripts/ci/main_steps.py --shrink)")
    # a new file is never added; the list is new on origin/main until it lands, and then the comparison is empty
    base = subprocess.run(["git", "show", f"origin/main:{name}"], cwd=ROOT, capture_output=True, text=True, check=False)
    if base.returncode == 0:
        found += [f"{path} is new on the list: a new or touched file follows the step rules instead"
                  for path in listed if path not in base.stdout.split("\n")]
    if found:
        issues_by_file[name] = found


def check_documented_values(issues_by_file):
    """The values that a docstring lists for a string input are the values the code accepts."""
    for path in files("src/**/*.cpp") + files("include/**/*.h"):
        if rel(path) in docstring_rules.unconverted():
            continue
        found = docstring_rules.value_mismatches(rel(path), read_lines(path))
        if found:
            issues_by_file.setdefault(rel(path), []).extend(found)


def check_test_labels(issues_by_file):
    """Every ctest test has a label of its kind: CMake adds each through `cora_add_test(name label
    ...)`, which refuses an empty label; a bare add_test outside that function has none."""
    for path in files("CMakeLists.txt") + files("scripts/cmake/*.cmake"):
        inside = False
        for i, line in enumerate(read_lines(path)):
            code = line.split("#")[0]
            if re.match(r"\s*function\(cora_add_test\b", code):
                inside = True
            elif re.match(r"\s*endfunction\(", code):
                inside = False
            elif re.search(r"\badd_test\(", code) and not inside:
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {i + 1}: a test without a label; add it with cora_add_test(name label ...)")


def check_oracle_tests_are_exact(issues_by_file):
    """A test of the label oracle (tests/**/oracle/, not *_agreement, *_enclosure or *_bound) is bit
    for bit on lean: it compares through the helper's check, never by a tolerance or an interval."""
    loose = re.compile(r"\b(check_hull|check_inside|within_tol)\s*\(")
    for path in files("tests/**/oracle/test_*.cpp"):
        if re.search(r"_(agreement|enclosure|bound)\.cpp$", path):
            continue
        # the test of within_tol calls the function it compares: no loose comparison of a result
        under_test = path.endswith("test_lean_within_tol.cpp")
        for i, line in enumerate(code_only("\n".join(read_lines(path))).split("\n")):
            if loose.search(line) and not (under_test and "cora::within_tol(" in line):
                issues_by_file.setdefault(rel(path), []).append(
                    f"line {i + 1}: a loose comparison in an oracle test; move it to a test "
                    "*_agreement, *_enclosure or *_bound")


def check_long_tier(issues_by_file):
    """A test with a long tier keeps a short one: `test::long_tier()` stands only as the condition of
    `if (test::long_tier()) { ... }`, and the main function without those blocks still checks
    something (a check or an aux_ function), so every operation keeps a short test of its main path."""
    guard = re.compile(r"\bif\s*\(\s*test::long_tier\(\)\s*\)\s*\{")
    for path in files("tests/**/test_*.cpp"):
        code = code_only("\n".join(read_lines(path)))
        if "long_tier()" not in code:
            continue
        found = issues_by_file.setdefault(rel(path), [])
        # every use of the long tier is the condition of a block
        if len(re.findall(r"\blong_tier\(\)", code)) != len(guard.findall(code)):
            found.append("test::long_tier() only as `if (test::long_tier()) { ... }`, never negated or combined")
        # the main function without the long blocks
        start = code.find("int main(")
        rest = code[start:] if start >= 0 else code
        while (m := guard.search(rest)) is not None:
            depth, j = 0, m.end() - 1
            while j < len(rest):
                depth += {"{": 1, "}": -1}.get(rest[j], 0)
                if depth == 0:
                    break
                j += 1
            rest = rest[:m.start()] + rest[j + 1:]
        if not re.search(r"\b(check\w*|aux_\w+)\s*\(", rest):
            found.append("every test of the file is long: keep a short test of the main path outside "
                         "`if (test::long_tier())` (docs/CONTRIBUTING.md, the long tier)")
        if not found:
            del issues_by_file[rel(path)]


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
