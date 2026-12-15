"""bind_scan - the documentation arguments of the pybind11 calls in a binding file

Reads `py::class_<T>(m, "Name", "doc")`, `.def("name", f, ..., "doc")` (and def_static, def_property,
def_readonly, ...) and `m.def("name", f, ..., "doc")` as tokens, with the standard library only, and says for
each the span of its documentation argument and the C++ declaration it documents. tests/python/test_docstrings.py
uses it to check the bindings against the documentation that scripts/gen_docs.cpp writes from the headers.

Syntax:
          for item in documented(source): ...
          keys = used_keys(source)

Outputs:
          span - (start, end) offsets of the documentation argument in the source
          qualified - the C++ name of the documented declaration (`Zonotope::plus`), or None
          types - the parameter types of a `py::init<...>` or `py::overload_cast<...>`, else None
          count - the number of `py::arg` of the call, else None
          pyclass, pyname - the Python class (None for a module function) and name ("__init__" of a constructor)
          doc - the text of the documentation argument, `docs::<key>` when it is already generated

See also: scripts/gen_docs.cpp, tests/python/test_docstrings.py, src/global/python/bindings/
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.5
# Written:       01-December-2026
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import re


def documented(source):
    """The documentation arguments of the calls in `source`, in order, as dicts (see the module docstring)."""
    calls, tokens = read_calls(source)
    found, scope, pyclass, variables = [], None, None, {}
    for call in calls:
        name, args = call["name"], call["args"]
        if name == "class_":
            scope, pyclass = call["type"], literal(args[1]) if len(args) > 1 and strings_only(args[1]) else None
            # `py::class_<T> cls(m, "Name", doc);` names the class by its variable
            if call["var"]:
                variables[call["var"]] = (scope, pyclass)
            if len(args) >= 3 and is_doc(args[2]):
                found.append(item(args[2], scope, None, None, pyclass, None, source))
            continue
        if not name.startswith("def") or not args:
            continue
        receiver = call["receiver"]
        module = receiver == "m"
        if receiver in variables:
            scope, pyclass = variables[receiver]
        elif not module and receiver != ")":
            scope = None  # a variable that holds something else
        owner = None if module else scope
        owner_py = None if module else pyclass
        # the last argument holds the documentation when it is only strings and is not the name
        if len(args) < 2 or not is_doc(args[-1]):
            continue
        count = sum(1 for a in args if a and a[0][1] == "py" and any(x[1] == "arg" for x in a[:5]))
        first = args[0]
        if call["init"]:
            qualified = f"{owner}::{owner.split('::')[-1]}" if owner else None
            found.append(item(args[-1], qualified, call["types"], count, owner_py, "__init__", source))
            continue
        if not strings_only(first):
            continue
        pyname = literal(first)
        qualified = f"{owner}::{pyname}" if owner else pyname
        found.append(item(args[-1], qualified, call["types"], count or None, owner_py, pyname, source))
    return found


def key_of_doc(text):
    """The key of a documentation argument written `docs::<key>`, else None."""
    # a long key stands on a line of its own: clang-format breaks after the `::`
    return re.sub(r"\s+", "", text)[6:] if text.startswith("docs::") else None


def used_keys(source):
    """The keys of the constants `docs::<key>` that the source uses."""
    return re.findall(r"\bdocs::\s*(\w+)", source)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def item(arg, qualified, types, count, pyclass, pyname, source):
    """One documentation argument as a dict."""
    span = span_of(arg)
    return {"span": span, "qualified": qualified, "types": types, "count": count, "pyclass": pyclass,
            "pyname": pyname, "doc": source[span[0]:span[1]]}


def is_doc(arg):
    """Whether an argument is documentation: string literals, or a generated constant `docs::<key>`."""
    return strings_only(arg) or (len(arg) == 4 and arg[0][1] == "docs" and arg[3][0] == "id")


def strings_only(arg):
    """Whether an argument is one or several adjacent string literals."""
    return bool(arg) and all(t[0] == "str" for t in arg)


def span_of(arg):
    """The offsets of an argument made of strings."""
    return arg[0][2], arg[-1][3]


def literal(arg):
    """The text of the first string literal of an argument."""
    return arg[0][1].strip('"')


def tokens_of(source):
    """(kind, text, start, end) of the tokens of C++ source: str, id, num, chr, p; comments skipped."""
    out, i, n = [], 0, len(source)
    while i < n:
        c = source[i]
        if c.isspace():
            i += 1
        elif source.startswith("//", i):
            j = source.find("\n", i)
            i = n if j < 0 else j
        elif source.startswith("/*", i):
            i = source.find("*/", i) + 2
        # a raw string literal, then an ordinary one, then an identifier, a number or one punctuation sign
        elif source.startswith('R"', i):
            m = re.match(r'R"([^(]*)\(', source[i:])
            end = source.find(")" + m.group(1) + '"', i) + len(m.group(1)) + 2
            out.append(("str", source[i:end], i, end))
            i = end
        # a string or character literal ends at the next quote that is not escaped
        elif c == '"' or c == "'":
            j = i + 1
            while source[j] != c:
                j += 2 if source[j] == "\\" else 1
            out.append(("str" if c == '"' else "chr", source[i:j + 1], i, j + 1))
            i = j + 1
        else:
            m = re.match(r"[A-Za-z_]\w*|\d[\w.]*", source[i:])
            if m:
                out.append(("id" if m.group(0)[0].isalpha() or m.group(0)[0] == "_" else "num", m.group(0), i,
                            i + len(m.group(0))))
                i += len(m.group(0))
            else:
                out.append(("p", c, i, i + 1))
                i += 1
    return out


def read_calls(source):
    """The class_ and def* calls: dicts with name, receiver (the token before the dot), args (token lists),
    type (the C++ type of a class_), init and types (py::init / py::overload_cast template arguments)."""
    tokens = tokens_of(source)
    calls = []
    for k, t in enumerate(tokens):
        if t[0] != "id" or not (t[1].startswith("def") or t[1] == "class_") or k == 0:
            continue
        if tokens[k - 1][1] not in (".", ":"):
            continue
        # the template arguments, if any, then the call's own parentheses
        j, cpp_type, var = k + 1, None, None
        if tokens[j][1] == "<":
            start = j
            j = skip_angle(tokens, j)
            if j is None:
                continue
            cpp_type = qualified_type(tokens[start + 1:j - 1]) if t[1] == "class_" else None
        # the class of a binder is declared as the variable `cls`: py::class_<T> cls(m, "Name", doc)
        if t[1] == "class_" and tokens[j][1] == "cls" and tokens[j + 1][1] == "(":
            var = tokens[j][1]
            j += 1
        if tokens[j][1] != "(":
            continue
        args, end = split_args(tokens, j)
        # py::init and py::overload_cast carry the parameter types in their template arguments
        init = bool(args) and len(args[0]) > 1 and args[0][0][1] == "py" and any(x[1] == "init" for x in args[0])
        types = None
        for a in args:
            for q, x in enumerate(a):
                if x[1] in ("overload_cast", "init") and q + 1 < len(a) and a[q + 1][1] == "<":
                    inner_start = q + 1
                    stop = skip_angle(a, inner_start)
                    if stop is not None:
                        types = split_types(a[inner_start + 1:stop - 1])
                    break
            if types is not None:
                break
        receiver = tokens[k - 2][1] if tokens[k - 1][1] == "." else ")"
        calls.append({"name": t[1], "receiver": receiver, "args": args, "type": cpp_type, "init": init,
                      "types": types, "end": end, "var": var})
    return calls, tokens


def skip_angle(tokens, j):
    """The index after the `>` that closes the `<` at tokens[j], or None when there is none (a comparison)."""
    depth = 0
    while j < len(tokens):
        if tokens[j][1] == "<":
            depth += 1
        elif tokens[j][1] == ">":
            depth -= 1
        j += 1
        if depth == 0:
            return j
    return None


def qualified_type(tokens):
    """The first template argument as a C++ name: `Zonotope`, `lean::Vertices` (without `cora::`)."""
    text = ""
    for t in tokens:
        if t[1] == ",":
            break
        text += t[1]
    return text.replace("cora::", "").replace("::", "::")


def split_types(tokens):
    """The comma-separated types of a template argument list, as text."""
    out, cur, depth = [], "", 0
    for t in tokens:
        if t[1] in "<([":
            depth += 1
        elif t[1] in ">)]":
            depth -= 1
        if t[1] == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += t[1] + (" " if t[0] == "id" else "")
    return out + [cur] if cur.strip() else out


def split_args(tokens, j):
    """The arguments (token lists) of the call whose `(` is tokens[j], and the offset of its `)`."""
    depth, args, cur = 0, [], []
    while True:
        t = tokens[j]
        if t[0] == "p" and t[1] in "([{":
            depth += 1
            if depth > 1:
                cur.append(t)
        elif t[0] == "p" and t[1] in ")]}":
            depth -= 1
            if depth == 0:
                args.append(cur)
                return args, t[3]
            cur.append(t)
        elif t[0] == "p" and t[1] == "," and depth == 1:
            args.append(cur)
            cur = []
        else:
            cur.append(t)
        j += 1


# ----------------------------------------  END OF CODE  ----------------------------------------- #
