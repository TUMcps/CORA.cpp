"""_terminal - CORA's messages in Python: warnings, infos, results and the verbose switches

The texts and their colours are the library's (cora/global/terminal.h); this module hands them to
Python's machinery. A CORAWarning is shown as "CORA warning (<id>):" and its text, the other
warnings as before. Infos and results go to the logging logger of their call, a child of the
logger "cora" named by the call, whose handler prints the block on sys.stdout, so that
`logging.getLogger("cora").getChild("LinearSys.reach").setLevel(logging.WARNING)` silences one
function. An
error gets its help call as a note under the traceback.

    cora.set_verbose(False)                          # no verbose output at all
    cora.set_verbose("progress", False)              # no progress lines
    cora.set_verbose(LinearSys.reach, False)         # nothing of reach
    cora.set_verbose(LinearSys.reach, "info", False)
    with cora.verbose(False): ...                    # for a block
    cora.set_output("json")                          # one JSON object per message, for programs
"""

# Authors:       Claude Opus 5.5
# Written:       13-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import logging
import sys
import warnings

from . import _cora
from ._help import _name_of
from .errors import CORAWarning


_KINDS = ("info", "table", "progress", "result", "banner")


def set_verbose(*args):
    """Switches verbose output on or off: all of it, a kind, a function, or a kind of a function.

    Syntax:
        cora.set_verbose(on)
        cora.set_verbose(kind, on)
        cora.set_verbose(function, on)
        cora.set_verbose(function, kind, on)

    Inputs:
        on - whether the output is shown
        kind - the kind of output:
          "info"       what an operation is about to do or did
          "table"      the tables of a run (training)
          "progress"   the progress line of a long run
          "result"     the verdict of a check
          "banner"     the info blocks of the examples
        function - the function itself (LinearSys.reach) or its name ("LinearSys.reach")

    See also: cora.verbose, cora.set_output
    """
    function, kind, on = _switch(args)
    _cora._set_verbose(function, kind, on)


def verbose(*args):
    """The switch of cora.set_verbose for a `with` block; the setting before is restored after it.

    Syntax:
        with cora.verbose(on): ...
        with cora.verbose(kind, on): ...
        with cora.verbose(function, on): ...
        with cora.verbose(function, kind, on): ...

    Inputs:
        on - whether the output is shown
        kind - the kind of output, as for cora.set_verbose
        function - the function itself or its name

    See also: cora.set_verbose
    """
    function, kind, on = _switch(args)
    return _cora._VerboseScope(function, kind, on)


def set_output(format):  # noqa: A002  the name of the C++ function's argument
    """Prints messages and tables as text for people ("text") or one JSON object per line ("json").

    Syntax:
        cora.set_output(format)

    Inputs:
        format - what to print:
          "text" (default)   the blocks and tables, coloured on a terminal
          "json"             one JSON object per message and table row, no colour

    See also: cora.set_verbose
    """
    _cora.set_output(format)


def install():
    """Shows CORAWarnings and infos in CORA's form: the format of warnings and the logger "cora"."""
    previous = warnings.formatwarning

    def formatwarning(message, category, filename, lineno, line=None):
        if issubclass(category, CORAWarning) and hasattr(message, "id"):
            return _cora._format("warning", message.id, message.call, message.inner_call,
                                 message.text, list(message.help), "err")
        return previous(message, category, filename, lineno, line)

    warnings.formatwarning = formatwarning
    logger = logging.getLogger("cora")
    if not any(isinstance(h, _Handler) for h in logger.handlers):
        logger.addHandler(_Handler())
    logger.setLevel(logging.INFO)
    logger.propagate = False


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

class _Handler(logging.Handler):
    """Prints the block of a CORA record on sys.stdout, other records as logging would."""

    def emit(self, record):
        fields = getattr(record, "cora", None)
        text = (_cora._format(*fields, "out") if fields is not None
                else self.format(record) + "\n")
        sys.stdout.write(text)
        sys.stdout.flush()


def _log(kind, id, call, inner_call, text, output):  # noqa: A002  the field of the record
    """Logs an info or a result of the library under the logger of its call."""
    logger = logging.getLogger("cora." + call if call else "cora")
    fields = (kind, id, call, inner_call, text, [])
    logger.info("%s", text, extra={"cora": fields, "cora_output": output})


def _noted(error):
    """Adds the help call of an error's record as a note under its traceback."""
    if error.help and hasattr(error, "add_note"):
        error.add_note("help: " + _cora._help_call(list(error.help)))
    return error


def _switch(args):
    """(function, kind, on) of the arguments of set_verbose: ([function], [kind], on)."""
    *names, on = args
    if not isinstance(on, bool) or len(names) > 2:
        raise TypeError("cora.set_verbose([function], [kind], on): on is True or False")
    function, kind = "", None
    for name in names:
        if isinstance(name, str) and name in _KINDS:
            kind = name
        else:
            function = _name_of(name)
    return function, kind, on

# ----------------------------------------  END OF CODE  ----------------------------------------- #
