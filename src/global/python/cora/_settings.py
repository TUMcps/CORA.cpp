"""_settings - every global setting of CORA++ in one table

    print(cora.settings())                 # value, what it does, how to change it
    cora.settings()["backend"].value       # "eigen"
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from collections import namedtuple

from . import _cora


# one setting: its value now, what it does, and how to change it: the function for the process, the
# with block, the environment variable ("" where there is none)
Setting = namedtuple("Setting", ["value", "meaning", "function", "scope", "variable"])


class Settings(dict):
    """The settings by name; its text is a table."""

    def __repr__(self):
        lines = []
        for name, s in self.items():
            lines.append(f"{name} = {s.value!r}: {s.meaning}")
            ways = [w for w in (s.function, s.scope and f"with {s.scope}:", s.variable) if w]
            lines.append(f"    {'  |  '.join(ways)}")
        return "\n".join(lines)


def settings():
    """Every global setting of CORA++ with its value now, what it does and how to change it.

    Syntax:
        table = cora.settings()

    Outputs:
        table - a dict from the name to a Setting (value, meaning, function, scope, variable); its
            text lists them

    See also: cora.help, cora.set_verbose
    """
    # 1. the values in force on this thread
    tolerance = _cora.current_tolerance()
    # 2. the table
    return Settings({
        "backend": Setting(
            _cora.current_backend(), "the array library that computes: eigen, lean, torch, an own",
            "cora.set_default_backend(name)", "cora.backend(name)", "CORACPP_BACKEND"),
        "checks": Setting(
            _cora.checks_enabled(), "whether the inputs of a call are checked",
            "cora.set_checks_enabled(on)", "cora.checks(on)", "CORACPP_CHECKS"),
        "tolerance": Setting(
            "100 machine epsilons" if tolerance is None else tolerance,
            "how far apart numbers count as equal, where a call has no tol",
            "cora.set_default_tolerance(tol)", "cora.tolerance(tol)", ""),
        "linprog_check": Setting(
            _cora.current_linprog_check(), "whether linear programs are checked exactly: auto (on "
            "lean and for an own solver), on or off", "cora.set_default_linprog_check(check)",
            "cora.linprog_check(check)", "CORACPP_LINPROG_CHECK"),
        "reduction": Setting(
            _cora._current_reduction(), "the reduction of zonotopes to an order, so inside reach",
            "", "cora.reduction(method)", ""),
        "num_threads": Setting(
            _cora.num_threads(), "the threads of one computation", "cora.set_num_threads(n)", "",
            "CORACPP_NUM_THREADS"),
        "output": Setting(
            _cora.output_format(), "messages and objects as text for people or as json",
            "cora.set_output(format)", "", ""),
        "display_options": Setting(
            _cora.display_options(), "the rows of a table and the width of a drawing",
            "cora.set_display_options(...)", "", ""),
        "verbose": Setting(
            "see cora.help('set_verbose')", "which progress, tables and infos are shown",
            "cora.set_verbose(kind, on)", "cora.verbose(kind, on)", "CORA_VERBOSE")})

# ----------------------------------------  END OF CODE  ----------------------------------------- #
