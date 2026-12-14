"""syntax_forms - the call forms that a file declares, and the ones its Syntax block lists

CONTRIBUTING.md asks the Syntax block of an operation to list every overload. The first one with
optional arguments drops them in turn; a further overload with the same optional arguments has one
line, the full call, and Inputs says that the arguments are optional. This module reads the
declarations of the operation named by a library file (`src/<group>/<class>/<op>.cpp`, or a Python
module), counts the forms and the ones the Syntax block lists, and reports the files that list fewer
or repeat short forms (layout.py calls `check_file`).

The forms of a C++ file come from the member functions (or the free functions) named like the file
in the header of its class, in the headers that the file includes and in the headers of its folder:
an overload with k trailing default arguments counts k + 1 forms, or 1 if they are repeated. A file
is skipped, with a reason, when the count cannot be read from the declarations: the constructors, a
file that holds several operations, a template or variadic declaration, a function that is declared
in no header, or a name that two classes declare.

Syntax:
          issues = check_file(rel_path, lines)        the Syntax problems of one file, as messages
          decls, reason = declared(rel_path, lines)   the declarations of the file's operation, or why not
          forms = listed_forms(syntax_lines)          the forms of a Syntax block, one string each

Outputs:
          the messages; empty for a file that lists every form, or one that is skipped

See also: scripts/ci/layout.py, scripts/ci/generate_syntax_forms.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import ast
import os
import re


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def check_file(path, lines, root=None):
    """The messages for a library file whose Syntax block lists fewer forms than its operation declares."""
    block = syntax_block(lines)
    if block is None:
        return []
    listed = listed_forms(block)
    found, reason = declared(path, lines, root)
    if reason or not found:
        return repeated_issues(lines, listed)
    want = wanted(found)
    issues = []
    if len(listed) < want:
        issues.append(f"Syntax lists {len(listed)} call forms, the declarations of '{found[0].name}' have {want}: "
                      "add one line per overload; the first one with optional arguments drops them in turn")
    issues += repeated_issues(lines, listed)
    if any(len([p for p in split_top(line, ";") if p.strip()]) > 1 for line in block):
        issues.append("Syntax lists several call forms on one line: one line per form")
    if len(listed) < want:
        issues[0] += " (scripts/ci/generate_syntax_forms.py rewrites the block)"
    return issues


def wanted(found):
    """The number of forms that the Syntax block of these declarations lists."""
    forms = [("static" if d.static else "", params) for d in found for params in d.typed_forms]
    return len(forms) - len(repeated(forms))


def repeated(calls):
    """{index: optional arguments} of the short forms that a Syntax block leaves out: calls holds (function,
    arguments), and an overload repeats if an earlier one of the function has shown its optional arguments."""
    shown, out, seen = {}, {}, set()
    for i, (name, args) in enumerate(calls):
        if i in seen or not args:
            continue
        # the forms of this overload: the call with no more than its first arguments, and longer ones
        group = [j for j in range(len(calls)) if j not in seen and calls[j][0] == name
                 and calls[j][1][:len(args)] == args]
        seen.update(group)
        tails = {tuple(calls[j][1][len(args):]) for j in group}
        if len(tails) < 2:
            continue
        # only the longest form stays, if the earlier overload has shown the others
        if any(tails <= earlier for earlier in shown.get(name, [])):
            longest = max(group, key=lambda j: len(calls[j][1]))
            out.update({j: tuple(calls[longest][1][len(args):]) for j in group if j != longest})
        else:
            shown.setdefault(name, []).append(tails)
    return out


def calls_of(listed):
    """(function, arguments) of each listed form; a form that is no call has no arguments."""
    out = []
    for text in listed:
        found = re.match(r"^(?:.*?=\s*)?([\w:.\->\[\]]+)\((.*)\)$", text.rstrip(";").strip())
        args = [a.strip() for a in split_top(found.group(2), ",") if a.strip()] if found else []
        out.append((found.group(1) if found else text, args))
    return out


def repeated_issues(lines, listed):
    """The messages for the short forms that are repeated, and for the arguments that Inputs must call optional."""
    calls = calls_of(listed)
    issues = [f"Syntax repeats the optional arguments: '{listed[i]}' is not needed, the full call of this overload is "
              "enough" for i in repeated(calls)]
    # an overload that shows the full call only: its optional arguments were dropped in turn above
    tails = {}
    for name, args in calls:
        for other, longer in calls:
            if args and other == name and longer[:len(args)] == args and len(longer) > len(args):
                tails.setdefault((name, tuple(longer[len(args):])), tuple(args))
    for (name, tail), base in tails.items():
        alone = any(n == name and args[-len(tail):] == list(tail) and len(args) == len(base) + len(tail)
                    and (n, args[:-len(tail)]) not in calls for n, args in calls)
        issues += [f"Inputs says that '{arg}' is optional" for arg in tail if alone and not optional(lines, arg)]
    return sorted(set(issues), key=issues.index)


def optional(lines, name):
    """Whether the Inputs entry of an argument says that it is optional (or there is no such entry)."""
    entry = None
    for line in lines:
        text = re.sub(r"^//\s?|^#\s?", "", line)
        if entry is None and re.match(rf"^\s+{re.escape(name)} - ", text):
            entry, indent = text, len(text) - len(text.lstrip())
        elif entry is not None:
            if not text.strip() or len(text) - len(text.lstrip()) <= indent:
                break
            entry += " " + text.strip()
    return entry is None or "optional" in entry


def declared(path, lines, root=None):
    """(declarations of the file's operation, None), or ([], reason) for a file that is not counted."""
    root = root or ROOT
    lang = os.path.splitext(path)[1]
    if lang == ".py":
        return declared_python(path, lines)
    if lang != ".cpp" or not path.startswith("src/"):
        return [], "not a library source file"

    # the operation is named by the file, the class by its folder
    parts = path.split("/")
    stem = os.path.splitext(parts[-1])[0]
    folder = parts[-2] if parts[-2] != "private" else parts[-3]
    import layout  # imports this module
    if stem in MANY_OPERATIONS or stem == folder or layout.constructor_class(path, root):
        return [], "several operations or the constructors in one file"
    if "/python/bindings/" in path or "/backend/" in path or "/oracle/" in path:
        return [], "bindings and backend files register, they do not declare operations"

    # the declarations of that name in the headers, by scope, without a repeated declaration
    scoped = {}
    for header in headers_of(path, lines, root):
        for decl in parsed(os.path.join(root, header)):
            if decl.name == stem and all(decl.sig != d.sig for d in scoped.get(decl.scope, [])):
                scoped.setdefault(decl.scope, []).append(decl)
    if not scoped:
        return [], f"no declaration named {stem} in a header"

    # the scope of the folder's class, or a free function
    wanted = folder.replace("_", "").lower()
    keep = [s for s in scoped if s.split("::")[-1].lower() == wanted] \
        or [s for s in scoped if not s.split("::")[-1][:1].isupper()]
    if len(keep) != 1 and len(scoped) == 1:
        keep = list(scoped)
    if len(keep) != 1:
        return [], f"{stem} is declared by other classes, not by the class of its folder"

    # what cannot be counted from the declarations
    found = scoped[keep[0]]
    if any(d.template for d in found):
        return [], "a template declaration"
    if any(d.variadic for d in found):
        return [], "a variadic declaration"
    return found, None


def listed_forms(block):
    """The forms of a Syntax block (its lines without comment signs): the pieces that end in a `;`, or
    else one form per line; a line indented deeper than the first continues the form above."""
    text = "\n".join(block)
    if ";" in text:
        pieces = split_top(text, ";")
        return [" ".join(p.split()) for p in pieces if p.strip()]
    forms = []
    for line in block:
        if not line.strip():
            continue
        if forms and len(line) - len(line.lstrip()) > len(block[0]) - len(block[0].lstrip()):
            forms[-1] += " " + line.strip()
        else:
            forms.append(line.strip())
    return forms


def syntax_block(lines):
    """The lines of the Syntax block of a C++ or Python file, without comment signs and the label, or None."""
    for i, line in enumerate(lines):  # noqa: B007 (i is used after the loop)
        if re.match(r"^(// |# )?Syntax:\s*(\S.*)?$", line):
            break
    else:
        return None
    out = []
    first = re.sub(r"^(// |# )?Syntax:\s*", "", lines[i])
    if first:
        out.append(first)
    for line in lines[i + 1:]:
        text = re.sub(r"^//\s?|^#\s?", "", line) if line.startswith(("//", "#")) else line
        if not text.strip():
            break
        out.append(text.rstrip())
    return out


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# a file of the class folder that holds several functions, or the constructors: no single operation
MANY_OPERATIONS = ("basic", "operators", "conversions", "bindings")

CACHE = {}


class Decl:
    """One declared function: its scope, name, parameters (name, has default) and whether it is static."""

    def __init__(self, scope, name, params, static, returns, template, variadic, sig="", member=False):
        self.scope, self.name, self.params, self.static = scope, name, params, static
        self.returns, self.template, self.variadic, self.sig = returns, template, variadic, sig
        self.member = member  # declared in a class (else a free function)

    @property
    def forms(self):
        """The argument lists of the call forms, the shortest first: without the trailing defaults, then more."""
        defaults = 0
        for _, has_default, _ in reversed(self.params):
            if not has_default:
                break
            defaults += 1
        n = len(self.params)
        return [[p[0] for p in self.params[:k]] for k in range(n - defaults, n + 1)]

    @property
    def typed_forms(self):
        """The same argument lists with the types, which tell the overloads apart."""
        return [[p[2] for p in self.params[:len(form)]] for form in self.forms]


def read(path):
    if path not in CACHE:
        try:
            with open(path, encoding="utf-8") as handle:
                CACHE[path] = handle.read()
        except OSError:
            CACHE[path] = ""
    return CACHE[path]


def headers_of(path, lines, root):
    """The headers that can declare the function of a file: the ones it includes (and those they include),
    the ones of its folder and the public header of its class."""
    folder = os.path.dirname(path)
    todo = [(path, lines)]
    out = []

    # the includes of the file and, in turn, of each header found
    while todo:
        here, text = todo.pop(0)
        for line in text:
            found = re.match(r'#include "([^"]+)"', line)
            if not found:
                continue
            for base in ("include", "src", os.path.dirname(here)):
                candidate = os.path.normpath(os.path.join(base, found.group(1)))
                if os.path.isfile(os.path.join(root, candidate)):
                    if candidate not in out:
                        out.append(candidate)
                        todo.append((candidate, read(os.path.join(root, candidate)).split("\n")))
                    break

    # the headers of the folder (of the class folder, for a private one)
    for base in (folder, os.path.dirname(folder) if os.path.basename(folder) in ("private",) else folder):
        full = os.path.join(root, base)
        if os.path.isdir(full):
            out.extend(os.path.join(base, n) for n in sorted(os.listdir(full)) if n.endswith(".h"))
    return list(dict.fromkeys(out))


def parsed(path):
    """The declarations of a header, read once."""
    if ("parsed", path) not in CACHE:
        CACHE[("parsed", path)] = parse_header(read(path))
    return CACHE[("parsed", path)]


def blank_comments(text):
    """The text with comments and string contents blanked (same length), preprocessor lines blanked."""
    out, i, n = [], 0, len(text)

    # a line comment, a block comment and a string literal each become blanks of their length
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            # keep the newlines, so that the positions stay
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
        elif c == '"' or c == "'":
            # the contents of a literal go, the quotes stay
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(c + "x" * max(0, j - i - 1) + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    cleaned = "".join(out)

    # the preprocessor lines (with their continuations) go
    return re.sub(r"(?m)^[ \t]*#.*(?:\\\n.*)*", lambda m: re.sub(r"[^\n]", " ", m.group(0)), cleaned)


def parse_header(text):
    """The function declarations of a header (members of classes, functions of namespaces), as Decl list."""
    code = blank_comments(text)
    decls, stack, buffer, depth = [], [], [], 0
    i, n = 0, len(code)

    # a statement ends at `;`, a scope opens at `{` and closes at `}` (outside of parentheses)
    while i < n:
        c = code[i]
        # text inside parentheses (default arguments with braces too) belongs to the statement
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1

        # inside parentheses and between statements the text is collected
        if depth > 0 or c not in ";{}":
            buffer.append(c)
            i += 1
            continue
        stmt = " ".join("".join(buffer).split())
        if c == ";":
            add_declaration(stmt, stack, decls)
            buffer = []
        elif c == "{":
            # a class or namespace opens a scope, a function body is skipped
            kind = scope_kind(stmt)
            if kind:
                stack.append(kind)
                buffer = []
            else:
                add_declaration(stmt, stack, decls)
                i = skip_braces(code, i)
                buffer = []
        else:
            if stack:
                stack.pop()
            buffer = []
        i += 1
    return decls


def skip_braces(code, i):
    """The index of the `}` that closes the `{` at i."""
    level = 0
    while i < len(code):
        level += (code[i] == "{") - (code[i] == "}")
        if level == 0:
            return i
        i += 1
    return i


def scope_kind(stmt):
    """('class', name) or ('ns', name) for a statement that opens a class, struct or namespace, else None."""
    bare = strip_template(stmt)
    found = re.match(r"(?:class|struct)\s+(?:\[\[\w+\]\]\s+)?(\w+)\s*(?:final\s*)?(?::[^({]*)?$", bare)
    if found:
        return ("class", found.group(1))
    found = re.match(r"namespace\s*([\w:]*)$", bare)
    if found:
        return ("ns", found.group(1))
    if re.match(r'extern\s+"', bare):
        return ("ns", "")
    return None


def strip_template(stmt):
    """The statement without its leading `template <...>`."""
    found = re.match(r"template\s*<", stmt)
    if not found:
        return stmt
    level, i = 1, found.end()
    while i < len(stmt) and level:
        level += (stmt[i] == "<") - (stmt[i] == ">")
        i += 1
    return stmt[i:].strip()


def add_declaration(stmt, stack, decls):
    """Append the Decl of a statement that declares or defines a function."""
    if not stmt or "(" not in stmt or (stack and stack[-1][0] not in ("class", "ns")):
        return
    template = stmt.startswith("template")
    bare = strip_template(stmt)
    bare = re.sub(r"\[\[[^\]]*\]\]", "", bare).strip()
    if re.match(r"(using|typedef|friend|static_assert|enum|return|if|for|while|switch)\b", bare):
        return
    # the name stands before the first parenthesis that is not part of a template argument or an initializer

    head, depth = None, 0
    for k, ch in enumerate(bare):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth <= 0:
            head = k
            break
    if head is None:
        return

    # the name and the return type before it
    prefix = bare[:head].rstrip()
    # (an operator, a destructor or an initialized variable is no function of the operations)
    found = re.search(r"(operator\s*\S+|~?\w+)$", prefix)
    if not found:
        return
    name = found.group(1)
    if name.startswith("operator") or name.startswith("~") or "=" in prefix:
        return

    # the parameters between the parentheses, the qualifiers after them
    close = matching(bare, head)
    if close is None:
        return
    params, tail = bare[head + 1:close], bare[close + 1:]
    classes = [s[1] for s in stack if s[0] == "class"]
    if classes and name == classes[-1]:
        return
    if "= delete" in tail or "= default" in tail:
        return
    if not classes and not prefix[:found.start()].strip():
        return
    scope = "::".join(s[1] for s in stack if s[1])
    returns = prefix[:found.start()].strip()
    static = bool(re.search(r"\bstatic\b", returns))
    parsed = parse_params(params)
    member = bool(stack) and stack[-1][0] == "class"
    decls.append(Decl(scope, name, parsed, static, returns, template, "..." in params,
                      " ".join(params.split()), member))


def matching(text, start):
    """The index of the parenthesis that closes the one at start."""
    level = 0
    for k in range(start, len(text)):
        level += text[k] == "("
        level -= text[k] == ")"
        if level == 0:
            return k
    return None


def split_top(text, sep):
    """The pieces of a text split at sep outside of brackets, braces, angle brackets and quotes."""
    out, level, quote, last = [], 0, None, 0
    for k, ch in enumerate(text):
        if quote:
            quote = None if ch == quote and text[k - 1] != "\\" else quote
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            level += 1
        elif ch in ")]}":
            level -= 1
        elif ch == sep and level <= 0:
            out.append(text[last:k])
            last = k + 1
    out.append(text[last:])
    return out


def angle_split(text):
    """The parameters of a parameter list: split at the commas outside brackets and template arguments."""
    out, level, last = [], 0, 0
    for k, ch in enumerate(text):
        if ch in "(<[{":
            level += 1
        elif ch in ")>]}":
            level -= 1
        elif ch == "," and level == 0:
            out.append(text[last:k])
            last = k + 1
    out.append(text[last:])
    return [p.strip() for p in out if p.strip()]


def parse_params(text):
    """[(name, has_default, text)] of a parameter list; an unnamed parameter gets the name `arg`."""
    out = []
    for param in angle_split(text):
        if param in ("void", "..."):
            continue
        left = param.split("=", 1)[0].strip() if "=" in param else param
        words = re.findall(r"[A-Za-z_]\w*", re.sub(r"<[^<>]*>", "", left))
        words = [w for w in words if w not in ("const", "volatile", "struct", "class", "unsigned", "signed")]
        out.append((words[-1] if len(words) >= 2 else "arg", "=" in param, left))
    return out


def declared_python(path, lines):
    """The declarations of the function named like a Python module of the package (its signature)."""
    if not path.startswith("src/global/python/cora/") or path.endswith("__init__.py"):
        return [], "not an operation module"
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return [], "does not parse"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == stem:
            args = node.args
            if args.vararg or args.kwarg:
                return [], "a variadic signature"
            names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
            defaults = [True] * len(args.defaults) + [bool(d) for d in args.kw_defaults if d is not None]
            plain = len(names) - len(defaults)
            params = [(a, k >= plain, a) for k, a in enumerate(names)]
            return [Decl("", stem, params, False, "", False, False)], None
    return [], f"no function named {stem}"


# ----------------------------------------  END OF CODE  ----------------------------------------- #
