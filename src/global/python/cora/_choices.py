"""_choices - cora.choices: the choices of an argument, or a group of a class, as a table

    table = cora.choices(LinearSys.reach, "alg")    # the algorithms of reach
    table["krylov"].options                          # one of them
    cora.choices(Zonotope, "methods").names()        # the methods of a class

It returns what cora.help prints (_help.py); it takes the same forms of names.
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from . import _cora
from ._help import _name_of


class ChoicesOf:
    """Returns the choices of an argument (LinearSys.reach, "alg") or a group of a class or
    namespace (Zonotope, "methods") as a table: printed it is the table of cora.help, in a notebook
    an HTML table; table["krylov"] is one entry, with its name, description, options and source.

    Syntax:
        table = cora.choices(name)
        table = cora.choices(name, argument)

    Inputs:
        name - a function, class or namespace, as an object or its name as a string
        argument - the argument or group; optional if the function has one argument with choices

    Outputs:
        table - the entries: len, iteration, table[name], table.names()

    See also: cora.help
    """

    def __call__(self, name, argument=None):
        """The table (see the description of cora.choices)."""
        return _cora._choices(_name_of(name), argument or "")

    def __repr__(self):
        return ('cora.choices(LinearSys.reach, "alg") returns the choices of an argument as a '
                'table; cora.choices(Zonotope, "methods") those of a group.')


choices = ChoicesOf()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
