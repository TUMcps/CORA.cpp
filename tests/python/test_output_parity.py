"""test_output_parity - Python prints the same blocks as C++

The same error, warning, table, result, progress line and displays (a zonotope; a network of three
paths with its graph, Mermaid and DOT; a nonlinear system, a polytope, trajectories), printed by C++
(tests/global/test_output_parity --print) and by Python, plain. They may differ only in what
differs by language: the call of help (cora::help(...) and cora.help(...)), the class of the error
(cora::Error and cora.errors.DimensionMismatch) and the lines of the place (C++: the place of the
user's call in the library; Python: the user's frames).
"""

# Authors:       Claude Opus 5.5
# Written:       13-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has one language.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import io
import os
import re
import subprocess
import unittest
import warnings
from unittest import mock

import cora
import numpy as np


BUILD = os.environ.get("CORACPP_BUILD", "")
PRINTER = os.path.join(BUILD, "tests", "global", "test_output_parity")


class _Utf8(io.StringIO):
    """A stream of UTF-8 that is no terminal: the plain style with Unicode borders."""

    @property
    def encoding(self):
        return "utf-8"


def _clean_environment():
    """The environment without the switches of the output."""
    switches = ("NO_COLOR", "FORCE_COLOR", "CORA_OUTPUT", "CORA_VERBOSE")
    return {k: v for k, v in os.environ.items() if k not in switches}


def _cpp_blocks():
    """The blocks of the C++ printer, by name."""
    clean = _clean_environment()
    text = subprocess.run(
        [PRINTER, "--print"], capture_output=True, text=True, env=clean, check=True, encoding="utf-8"
    ).stdout
    parts = re.split(r"^=== (\w+)\n", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _python_blocks():
    """The same blocks printed by Python."""
    out, err = _Utf8(), _Utf8()
    blocks = {}
    # the error, as the excepthook shows it without frames
    try:
        cora.sets.plus(cora.sets.Zonotope(np.zeros(2), np.eye(2)), cora.sets.Zonotope(np.zeros(3), np.eye(3)))
    except cora.CORAError as e:
        blocks["error"] = cora._terminal._traceback_text(type(e), e, None)
    # the warning, as warnings shows it on sys.stderr
    with mock.patch("sys.stderr", err), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cora.sets.Zonotope(np.zeros(2), 2 * np.eye(2)).mink_diff(
            cora.sets.Interval(np.array([-0.5, -0.5]), np.array([0.5, 0.5]))
        )
        w = caught[0]
        blocks["warning"] = warnings.formatwarning(w.message, w.category, w.filename, w.lineno)
    # the table and the result on sys.stdout
    with contextlib.redirect_stdout(out):
        t = cora.Table("losses", ["epoch", "loss"], ["i", ".2f"], design="cora")
        t.print_header()
        t.print_row([1, 0.5])
        t.print_row([2, 0.25])
        t.print_footer("done")
        blocks["table"] = t.text()
        before = len(out.getvalue())
        cora._cora._print_result("verified", "the property holds")
        blocks["result"] = out.getvalue()[before:]
    # the final line of ten steps of half a second on the clock of the test, written on sys.stderr
    prog = _Utf8()
    moment = [0.0]
    cora._cora._set_progress_clock(lambda: moment[0])
    try:
        with contextlib.redirect_stderr(prog):
            for _ in cora.progress(10, "steps", name="demo"):
                moment[0] += 0.5
    finally:
        cora._cora._set_progress_clock(None)
    blocks["progress"] = prog.getvalue()

    # the display of a zonotope and its JSON object
    Z = cora.sets.Zonotope(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.5, 1.0], [0.0, 0.2]]))
    blocks["display"] = str(Z) + "\n" + Z.to_json() + "\n"
    with contextlib.redirect_stdout(_Utf8()):
        blocks["network"] = _network()
        blocks["others"] = _others()
    return blocks


def _linear(out, inputs):
    """A linear layer (out, inputs) of ones."""
    return cora.nn.Linear(np.ones((out, inputs)), np.zeros(out))


def _network():
    """The network of three paths of #578 as its table, its graph, Mermaid and DOT."""
    nn = cora.nn
    net = nn.NeuralNetwork(
        [
            _linear(16, 4),
            nn.ReLU(),
            nn.Composite([[_linear(8, 16), nn.ReLU()], [_linear(4, 16)], []], "concat"),
            _linear(2, 28),
        ]
    )
    return (
        net.display(max_rows=20, width=100) + "\n" + net.graph(width=100) + "\n"
        + net.print_code("mermaid") + cora.print_code(net, "dot")
    )


def _others():
    """The van der Pol oscillator with an input, a polytope and five trajectories as their blocks."""
    vdp = cora.dynamics.NonlinearSys(lambda x, u: [x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]], 2, 1)
    P = cora.sets.Polytope(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]), np.array([1.0, 2.0, 0.5]))
    traj = cora.dynamics.Trajectory(x=0.5 * np.arange(40.0).reshape(5, 1, 4, 2), t=[0.0, 0.1, 0.2, 0.3])
    return str(vdp) + "\n" + str(P) + "\n" + str(traj) + "\n"


def _without_language(text):
    """The block without what differs by language: the class after the header, the syntax of the
    call of help, and the lines of the place after the empty line (the last line then the corner)."""
    lines = text.split("\n")
    lines[0] = re.sub(r"\):  \S+$", "):", lines[0])
    if "│" in lines:
        lines = lines[: lines.index("│")]
        lines[-1] = "╰" + lines[-1][1:]
        lines.append("")
    return "\n".join(lines).replace("cora::help(", "cora.help(")


class Parity(unittest.TestCase):
    # every block of C++ is Python's, apart from the parts that differ by language
    @unittest.skipUnless(os.path.exists(PRINTER), "no C++ build with test_output_parity")
    def test_the_blocks_are_the_same(self):
        clean = _clean_environment()
        with mock.patch.dict(os.environ, clean, clear=True):
            cpp, python = _cpp_blocks(), _python_blocks()
        self.assertEqual(
            sorted(cpp), ["display", "error", "network", "others", "progress", "result", "table", "warning"]
        )
        for name in cpp:
            with self.subTest(name):
                self.assertEqual(_without_language(python[name]), _without_language(cpp[name]))
        # what differs is only the class and the place
        self.assertIn("):  cora::Error\n", cpp["error"])
        self.assertIn("):  cora.errors.DimensionMismatch\n", python["error"])


# ----------------------------------------  END OF CODE  ----------------------------------------- #
