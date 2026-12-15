"""mcp - the MCP server of CORA++ in Python: the command cora-mcp, and the objects of a session

The server is the one of C++ (cora/global/mcp.h): the same tools, replies and texts. The command
cora-mcp of the wheel runs it with this Python for the tool run and the package folder for the
guide, the docs and the examples. serve() serves the tools together with the CORA objects among the
variables of the caller (or of `namespace`) on stdio, and blocks until the client closes stdin: an
MCP client starts the script that calls it ("command": "python", "args": ["script.py"]). The
objects are read at each call, so a variable assigned later is listed too. With allow_eval=True a
further tool eval runs code in that namespace: the AI assistant then executes code in this process,
so it is off unless asked for. While serving, what Python prints goes to stderr, never into the
protocol.

Syntax:
          cora.mcp.serve()
          cora.mcp.serve(namespace)
          cora.mcp.serve(namespace, allow_eval=True, language="python", python=None, data=None)
          code = cora.mcp.main()
          code = cora.mcp.main(args)
          server = cora.mcp.Server(language="python", python="", data=[], objects=None)
          code = cora.mcp.program(args)

Inputs:
          namespace - the variables whose CORA objects are served (a dict); optional, default: the
            globals of the caller
          allow_eval - whether the tool eval runs code in that namespace; optional, default: False
          language - the language of the calls in help ("python" or "cpp"); optional
          python - the Python of the tool run; optional, default: this one
          data - the folders with AGENTS.md, docs/ and examples/; optional, default: the package's
          args - the arguments of cora-mcp (cora-mcp --help); optional, default: sys.argv[1:]

Outputs:
          code - the exit code, 0 after the client closed stdin
          server - the server of C++, to call its tools directly (server.call("search", {...}))

See also: cora/global/mcp.h, bind_mcp.cpp, docs/architecture.md (AI-native)
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has no server for AI assistants.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import ast
import contextlib
import io
import os
import sys
import traceback

from ._cora import mcp as _mcp


Server = _mcp.Server
program = _mcp.program


def serve(namespace=None, *, allow_eval=False, language="python", python=None, data=None):
    """serve - the tools of cora-mcp with the CORA objects of a namespace, on stdio."""
    # 1. the namespace: the given one, else the globals of the caller
    if namespace is None:
        namespace = sys._getframe(1).f_globals
    # 2. the server with this Python, the package's data and the objects of the namespace
    server = Server(language=language, python=python or sys.executable, data=data or [_folder()],
                    objects=lambda: _objects(namespace))
    # 3. the tool eval, only if asked for
    if allow_eval:
        server.add_tool("eval", _EVAL_DESCRIPTION, _EVAL_SCHEMA,
                        lambda arguments: _eval(namespace, arguments))
    # 4. stdout for the replies alone, until the client closes stdin
    with _stdout_to_stderr():
        server.serve()


def main(args=None):
    """main - the command cora-mcp: the server with this Python and the package's data."""
    # 1. the arguments after the defaults of the package, which they may override
    args = list(sys.argv[1:] if args is None else args)
    defaults = ["--language", "python", "--python", sys.executable, "--data", _folder()]
    # 2. --help and --version print on stdout; the server keeps stdout for its replies
    if "--help" in args or "--version" in args:
        return program(args)
    with _stdout_to_stderr():
        return program(defaults + args)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

_EVAL_DESCRIPTION = ("Run Python code in the namespace of the running session: its variables and "
                     "the names it assigns stay there. Returns stdout, stderr, the value of a last "
                     "expression (its repr) and the error with its traceback. Enabled by the user "
                     "with allow_eval=True.")

_EVAL_SCHEMA = {"type": "object",
                "properties": {"code": {"type": "string", "description": "the Python code"}},
                "required": ["code"], "additionalProperties": False}


def _folder():
    """The folder of the package, which holds AGENTS.md, the docs and examples/."""
    return os.path.dirname(os.path.abspath(__file__))


def _objects(namespace):
    """(name, header, display, json) of each CORA object of the namespace; forms as functions."""
    found = []
    for name, value in list(namespace.items()):
        kind = type(value)
        if not name.startswith("_") and hasattr(kind, "to_json") and hasattr(kind, "print_code"):
            found.append((name, lambda v=value: repr(v)[1:-1], lambda v=value: _display(v),
                          lambda v=value: v.to_json()))
    return found


def _display(value):
    """The block of an object on a stream that is no terminal: plain, as C++'s server shows it."""
    with contextlib.redirect_stdout(_Plain()):
        return str(value)


def _eval(namespace, arguments):
    """The tool eval: the code run in the namespace, its output, the value of a last expression."""
    code = arguments["code"]
    out, err = io.StringIO(), io.StringIO()
    value, error = None, None
    tree = ast.parse(code, "<eval>", "exec")
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            exec(compile(tree, "<eval>", "exec"), namespace)  # noqa: S102  enabled by the user
            if last is not None:
                expression = compile(ast.Expression(last.value), "<eval>", "eval")
                value = repr(eval(expression, namespace))  # noqa: S307  enabled by the user
        except Exception as e:  # noqa: BLE001  the error is the tool's result
            error = {"type": type(e).__name__, "text": str(e), "traceback": traceback.format_exc()}
            error.update({k: getattr(e, k) for k in ("id", "call", "help") if hasattr(e, k)})
    return {"stdout": out.getvalue(), "stderr": err.getvalue(), "value": value, "error": error}


class _Plain(io.StringIO):
    """A stream of UTF-8 that is no terminal."""

    @property
    def encoding(self):
        return "utf-8"


class _ToStderr:
    """sys.stdout while serving: writes go to stderr, and it is no terminal."""

    encoding = "utf-8"

    def write(self, text):
        return sys.stderr.write(text)

    def flush(self):
        sys.stderr.flush()

    def isatty(self):
        return False


@contextlib.contextmanager
def _stdout_to_stderr():
    """While serving: Python's stdout flushed, then written to stderr; stdout again after."""
    sys.stdout.flush()
    with contextlib.redirect_stdout(_ToStderr()):
        yield

# ----------------------------------------  END OF CODE  ----------------------------------------- #
