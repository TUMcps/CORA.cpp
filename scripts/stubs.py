"""stubs - the type stubs (.pyi) of the compiled module `cora._cora`, written from the bindings

pybind11 prints every signature in the docstring of the function; those are parsed here, with the
standard library only. `Array` is a numpy float64 array or a torch tensor, `object` is `Any`, an
int is any `SupportsInt` (written `int`), a default that is no literal is `...`.

Syntax:
          python scripts/stubs.py --out <package dir>      writes the stubs and py.typed there
          python scripts/stubs.py --check <package dir>    exit 1 if the stubs there differ from fresh ones

Inputs:
          the built package (its build directory on PYTHONPATH)

Outputs:
          one stub per compiled module (the submodule cora._cora.lean has its own) and py.typed

See also: docs/CONTRIBUTING.md (Python stubs), tests/python/test_stubs.py
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       04-November-2026
# Last update:   29-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import importlib
import inspect
import os
import re
import sys
import types


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="the package directory the stubs are written to")
    parser.add_argument("--lacking", action="store_true", help="list the undocumented functions and unnamed parameters")
    parser.add_argument("--check", help="a package directory whose stubs must equal fresh ones")
    args = parser.parse_args()
    if args.lacking:
        print("\n".join(lacking()))
    files = generate()
    for path, text in files.items():
        if args.out:
            target = os.path.join(args.out, path)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(text)
    if args.check:
        stale = [path for path, text in files.items() if not os.path.exists(os.path.join(args.check, path))
                 or open(os.path.join(args.check, path), encoding="utf-8").read() != text]
        if stale:
            print("stale stubs: " + ", ".join(stale), file=sys.stderr)
            # stale stubs fail the check
            sys.exit(1)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

ROOT_MODULE = "cora._cora"

HEADER = '''"""{doc}"""
from __future__ import annotations

import collections.abc
import typing
from typing import Any, overload

import numpy
import numpy.typing
import torch
{imports}#: A numpy float64 array (Eigen backend) or a torch tensor (torch backend): what the package takes and returns.
Array = numpy.typing.NDArray[numpy.float64] | torch.Tensor
'''

# The stub of cora/_help.py: the names that help takes, as a Literal.
HELP_STUB = '''"""cora.help (written by scripts/stubs.py from the names of the library)."""
from __future__ import annotations

from typing import Any, Literal

#: Every name that help takes, in the dot form.
Name = Literal[
    {names},
]

class Help:
    """Prints what there is in cora; see cora.help.__doc__."""
    def __call__(self, name: Name | str | object = None, argument: str | None = None,
                 entry: str | None = None) -> None: ...

help: Help

def help_json(name: Name | str | object = None, argument: str | None = None, entry: str | None = None,
              language: Literal["python", "cpp"] = "python") -> dict[str, Any]:
    """Returns the page of cora.help as data; see cora.help_json.__doc__."""
'''

# The stub of cora/_choices.py: the names of _help.pyi.
CHOICES_STUB = '''"""cora.choices (written by scripts/stubs.py)."""
from __future__ import annotations

from ._cora import Choices
from ._help import Name

class ChoicesOf:
    """Returns the choices of an argument or a group as a table; see cora.choices.__doc__."""
    def __call__(self, name: Name | str | object, argument: str | None = None) -> Choices: ...

choices: ChoicesOf
'''

LITERAL = re.compile(r"^(None|True|False|\[\]|-?[\d.]+(e[+-]?\d+)?|'[^']*'|\"[^\"]*\")$")

SIGNATURE = re.compile(r"^(?:\d+\. )?(\w*)\((.*)\) -> (.*)$")

INTERNAL = {"__module__", "__doc__", "__dict__", "__weakref__", "__qualname__", "__init_subclass__"}


# --- types -------------------------------------------------------------------------------------------

def split_top(text, separator=","):
    """Splits at the separators outside brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += c in "([{"
        depth -= c in ")]}"
        if c == separator and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def class_name(name, module):
    """A class of pybind11's signature as this stub writes it: bare in its own module, `lean.X` from
    the package's top module, `_cora.X` from a submodule."""
    # the C++ modules (cora::sets::Zonotope) are flat in the compiled module: the class is _cora.Zonotope
    name = re.sub(r"\bcora::(?:(?:sets|dynamics|nn|rl|tensor|specification|plotting)::)+", "cora::", name)
    name = name.replace("cora::lean::", f"{ROOT_MODULE}.lean.").replace("cora::", f"{ROOT_MODULE}.")
    if name.startswith(module + ".") and "." not in name[len(module) + 1:]:
        return name[len(module) + 1:]
    if name.startswith(ROOT_MODULE + "."):
        rest = name[len(ROOT_MODULE) + 1:]
        return rest if module == ROOT_MODULE else f"_cora.{rest}"
    return name


HEADS = {"List": "list", "Dict": "dict", "Tuple": "tuple", "Set": "set", "FrozenSet": "frozenset",
         "Sequence": "collections.abc.Sequence", "Iterable": "collections.abc.Iterable",
         "Iterator": "collections.abc.Iterator", "Callable": "collections.abc.Callable"}

SIMPLE = {"SupportsInt": "int", "SupportsFloat": "float", "object": "Any", "list": "list[Any]",
          "tuple": "tuple[Any, ...]", "dict": "dict[str, Any]",
          "Iterable": "collections.abc.Iterable[Any]", "collections.abc.Iterable": "collections.abc.Iterable[Any]",
          "Callable": "collections.abc.Callable[..., Any]",
          "collections.abc.Callable": "collections.abc.Callable[..., Any]"}


def annotation(text, module):
    """The annotation `text` of a pybind11 signature, as Python writes it: the spellings of older
    pybind11 (`Optional[int]`, `List[int]`) and newer ones (`int | None`, `list[int]`) alike."""
    text = re.sub(r"^typing\.", "", text.strip())
    members = split_top(text, "|")
    # an array alone; in a union (`torch.Tensor | None`) each member is annotated in turn
    if len(members) == 1 and re.match(r"^(numpy\.ndarray|numpy\.typing\.NDArray|torch\.Tensor)\b", text):
        return "Array"
    if len(members) > 1:
        names = [re.sub(r"^typing\.", "", m) for m in members]
        members = [m for m, n in zip(members, names, strict=True) if not (n == "SupportsIndex" and
                                                              {"SupportsInt", "SupportsFloat"} & set(names))]
        shown = [annotation(m, module) for m in members]
        return "Any" if "Any" in shown else " | ".join(dict.fromkeys(shown))
    match = re.match(r"^([\w.:]+)\[(.*)\]$", text)
    if match:
        head, args = match.groups()
        head = re.sub(r"^typing\.", "", head)
        parts = split_top(args)
        if head == "Annotated":
            return annotation(parts[0], module)
        if head == "Optional":
            return annotation(parts[0], module) + " | None"
        if head == "Union":
            # a parameterized type: the arguments are annotated in turn
            return annotation(" | ".join(parts), module)
        shown = [("[" + ", ".join(annotation(a, module) for a in split_top(p[1:-1])) + "]") if p.startswith("[")
                 else annotation(p, module) for p in parts]
        return f"{HEADS.get(head, class_name(head, module))}[{', '.join(shown)}]"
    return SIMPLE.get(text, class_name(text, module))


# --- signatures --------------------------------------------------------------------------------------

def overloads(doc):
    """[(parameters, return type, text)] of a pybind11 docstring, one entry per overload."""
    lines = (doc or "").split("\n")
    found = [(i, SIGNATURE.match(line)) for i, line in enumerate(lines)]
    found = [(i, m) for i, m in found if m]
    out = []
    for k, (i, m) in enumerate(found):
        end = found[k + 1][0] if k + 1 < len(found) else len(lines)
        out.append((m.group(2), m.group(3), "\n".join(lines[i + 1:end]).strip()))
    return out


def argument_type(text, module):
    """The type of a parameter: a list argument takes any sequence."""
    shown = annotation(text, module)
    return "collections.abc.Sequence[" + shown[len("list["):] if shown.startswith("list[") else shown


def parameter(text, module, drop_annotation):
    """One parameter of a signature as `name: type = default`; `self` has no annotation."""
    if text.startswith("*"):
        return text if ":" in text else text + ": Any"
    match = re.match(r"^(\w+)(?:: (.*?))?(?: = (.*))?$", text)
    if not match:
        return text
    name, ann, default = match.groups()
    if drop_annotation:
        return "self"
    out = f"{name}: {argument_type(ann, module) if ann else 'Any'}"
    if default is not None:
        out += " = " + (default if LITERAL.match(default) else "...")
    return out


def docstring(text, pad):
    """A docstring literal of the lines of `text`, indented by `pad`."""
    text = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return pad + '"""' + text.replace("\n", "\n" + pad) + '"""'


def functions(name, doc, module, indent, kind, text=None):
    """The stub of a function, method (kind `method`, `static`, `property`) with all its overloads;
    `text` is the docstring where pybind11 keeps it apart from the signature (a property)."""
    pad = "    " * indent
    found = overloads(doc)
    if text is not None:
        found = [(params, ret, text) for params, ret, _ in found]
    out = []
    for params, ret, text in found:
        parts = split_top(params)
        shown = [parameter(p, module, kind in ("method", "property") and i == 0) for i, p in enumerate(parts)]
        # == and != override object's, whose argument is any object (mypy refuses a narrower one)
        if name in ("__eq__", "__ne__") and len(shown) == 2:
            shown[1] = shown[1].split(":")[0] + ": object"
        if len(found) > 1:
            out.append(pad + "@overload")
        if kind in ("static", "property"):
            out.append(pad + "@" + ("staticmethod" if kind == "static" else "property"))
        returns = "None" if name == "__init__" else annotation(ret, module)
        out.append(f"{pad}def {name}({', '.join(shown)}) -> {returns}:")
        out.append(docstring(text, pad + "    ") if text else pad + "    ...")
    return out


# --- modules -----------------------------------------------------------------------------------------

def is_own(member, module):
    """Whether a class is one of the compiled module `module`: made by it, and named after it or, for
    the top module, adopted by a public module of the package (cora.sets, ... : cora/_home.py)."""
    if not inspect.isclass(member):
        return False
    if member.__module__ == module:
        return True
    # a class that a public module adopted: its __module__ names that module, its bases are pybind11's
    adopted = (member.__module__ == "cora" or member.__module__.startswith("cora.")) \
        and not member.__module__.startswith(ROOT_MODULE)
    return module == ROOT_MODULE and adopted and "pybind11_object" in [b.__name__ for b in member.__mro__]


def class_stub(cls, module):
    bases = [b.__name__ for b in cls.__bases__ if is_own(b, module)]
    out = [f"class {cls.__name__}({', '.join(bases)}):" if bases else f"class {cls.__name__}:"]
    if cls.__doc__:
        out.append(docstring(inspect.cleandoc(cls.__doc__), "    "))
    # every attribute of the class: properties with their setters, static methods and methods
    for name, member in vars(cls).items():
        if name in INTERNAL or name.startswith("_pybind11"):
            continue
        if isinstance(member, property):
            out += functions(name, member.fget.__doc__, module, 1, "property", member.__doc__ or "")
            if member.fset is not None:
                (params, _, _), = overloads(member.fset.__doc__)
                value = parameter(split_top(params)[1], module, False).replace("arg0", "value", 1)
                out += [f"    @{name}.setter", f"    def {name}(self, {value}) -> None: ..."]
        elif isinstance(member, staticmethod):
            out += functions(name, member.__func__.__doc__, module, 1, "static")
        elif callable(member):
            out += algorithm_overloads(cls.__name__, name, member.__doc__, module) or \
                functions(name, member.__doc__, module, 1, "method")
    return out + ([] if len(out) > 1 else ["    ..."])


def algorithm_overloads(cls, name, doc, module):
    """The overloads of an operation with an algorithm (`*args, **kwargs` in pybind11): the problem
    and an object of alg or one's own; one per built-in name with its typed options; a last one for
    any name. The names come from the registry of the library; [] for any other method."""
    found = overloads(doc)
    if len(found) != 1 or [p.strip() for p in split_top(found[0][0])][1:] != ["*args", "**kwargs"]:
        return []
    compiled = importlib.import_module(module)
    try:
        table = compiled._choices(f"{cls}.{name}", "alg")
    except Exception:  # noqa: BLE001  no operation with an algorithm: an ordinary method
        return []
    text = found[0][2]
    problem = "ReachProblem | dict[str, typing.Any] | None = None" if hasattr(compiled, "ReachProblem") \
        else "typing.Any = None"
    out = ["    @overload", f"    def {name}(self, problem: {problem}, alg: typing.Any = None, /) -> typing.Any: ..."]
    for entry in table:
        if entry.source != "built-in":
            continue
        options = [f"{o['name']}: {OPTION_TYPES.get(o['type'], 'typing.Any')} = ..." for o in entry.options]
        out += ["    @overload", f"    def {name}(self, problem: {problem}, "
                f"alg: typing.Literal[{entry.name!r}] = ..., /, " + ", ".join(
                    (["*"] if options else []) + options + ["**fields: typing.Any"])
                + ") -> typing.Any: ..."]
    out += ["    @overload", f"    def {name}(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:",
            docstring(text, "        ")]
    return out


# The Python types of the option types of the registry (OptionInfo.type).
OPTION_TYPES = {"int": "int", "float": "float", "bool": "bool", "str": "str", "list[float]": "list[float]",
                "list[int]": "list[int]", "list[str]": "list[str]"}


def submodules(module):
    # the attributes that are modules named inside this one (cora.errors inside cora)
    return sorted(n for n, v in vars(module).items()
                  if isinstance(v, types.ModuleType) and v.__name__.startswith(module.__name__ + "."))


def module_stub(module):
    """The text of the stub of a compiled module."""
    subs = submodules(module)
    imports = "from cora import _cora\n" if module.__name__ != ROOT_MODULE else ""
    imports += "from . import " + ", ".join(subs) + "\n" if subs else ""
    out = [HEADER.format(doc=inspect.cleandoc(module.__doc__ or module.__name__), imports=imports)]
    for name, member in sorted(vars(module).items()):
        if name.startswith("__") or isinstance(member, types.ModuleType):
            continue
        if is_own(member, module.__name__):
            out += ["", ""] + class_stub(member, module.__name__)
        elif callable(member) and not inspect.isclass(member):
            out += [""] + functions(name, member.__doc__, module.__name__, 0, "function")
        elif isinstance(member, (bool, int, float, str)):
            out += ["", f"{name}: {type(member).__name__}"]
    return "\n".join(out) + "\n"


def is_private(name):
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def lacking(module=None, prefix=""):
    """What a user of the stubs misses: the public functions and methods of the compiled modules
    that have no docstring, and the parameters pybind11 called `arg0`, ... for want of a
    `py::arg`."""
    module = module or importlib.import_module(ROOT_MODULE)
    found = []

    def check(label, doc, text=None, getter=False):
        for params, _, own in overloads(doc):
            shown = own if text is None else text
            if not shown:
                found.append(f"{label}: no docstring")
            if re.search(r"\barg\d+\b", ",".join(split_top(params)[getter:])):
                found.append(f"{label}: unnamed parameter in ({params})")

    for name, member in vars(module).items():
        if is_private(name) or name.startswith("__") or name.startswith("_pybind11"):
            continue
        if isinstance(member, types.ModuleType) and member.__name__.startswith(module.__name__ + "."):
            found += lacking(member, prefix + name + ".")
        elif is_own(member, module.__name__):
            for attribute, item in vars(member).items():
                if is_private(attribute) or attribute in INTERNAL or attribute.startswith("_pybind11"):
                    continue
                # before Python 3.12 the static properties of pybind11 cannot hold a docstring
                if sys.version_info < (3, 12) and type(item).__name__ == "pybind11_static_property":
                    continue
                dunder = attribute.startswith("__")
                function = item.fget if isinstance(item, property) else getattr(item, "__func__", item)
                # a public method is documented like a function
                if callable(function) and not dunder:
                    label = f"{prefix}{name}.{attribute}"
                    check(label, function.__doc__, item.__doc__ if isinstance(item, property) else None,
                          isinstance(item, property))
        elif callable(member) and not inspect.isclass(member):
            check(prefix + name, member.__doc__)
    return found


def generate():
    """{path in the package: text} of every stub and py.typed."""
    files = {"py.typed": ""}

    def walk(module, path):
        files[path] = module_stub(module)
        for sub in submodules(module):
            walk(getattr(module, sub), os.path.join("_cora", sub + ".pyi"))
    walk(importlib.import_module(ROOT_MODULE), os.path.join("_cora", "__init__.pyi"))
    files["_help.pyi"] = help_stub(importlib.import_module(ROOT_MODULE))
    files["_choices.pyi"] = CHOICES_STUB
    return files


def help_stub(module):
    """The stub of cora.help: the first argument a Literal of every name that help
    takes, so that an editor completes them; any other string, class or object is taken too."""
    names = sorted(set(module._help_names()) | {"register", "sets", "dynamics", "nn", "specification"})
    literal = ",\n    ".join(f'"{n}"' for n in names)
    return HELP_STUB.format(names=literal)


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
