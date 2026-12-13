"""errors - the exceptions of CORA.cpp, one class per CORA identifier, and the warning kinds

Every error the library raises is a cora.CORAError; its class names CORA's identifier
(`cora.errors.DimensionMismatch` for CORA:dimensionMismatch) and also derives from the built-in
exception that fits, so `except ValueError` catches a wrong value as it would in numpy. Every
warning is a cora.CORAWarning of the subclass of its kind (`cora.errors.ApproximationWarning`, ...).
Both carry the record of the message: `id`, `call`, `inner_call`, `text`, `help` (the arguments
of cora.help, None where help has no page of the call), `description`.

    try:
        Z + Zonotope(np.zeros(3), np.eye(3))
    except cora.errors.DimensionMismatch as e:
        print(e.identifier, e.call, e)
    warnings.filterwarnings("ignore", category=cora.errors.ApproximationWarning)

The identifiers, kinds and descriptions are the rows of errors.def and warnings.def, read from the
compiled module; only the built-in base of each error class is written here.
"""

# Authors:       Claude Opus 5.5
# Written:       02-November-2026
# Last update:   13-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from . import _cora


class CORAError(Exception):
    """An error of CORA.cpp; `identifier` is CORA's ("CORA:dimensionMismatch")."""

    identifier = "CORA:error"


class CORAWarning(UserWarning):
    """A warning of CORA.cpp; `identifier` is its kind ("CORA:approximation")."""

    identifier = "CORA:warning"


# The built-in exception each error class also derives from, by the C++ name of its identifier;
# the identifiers themselves come from errors.def
_BASES = {
    "wrong_input_in_constructor": ValueError,
    "no_input_in_set_constructor": TypeError,
    "dimension_mismatch": ValueError,
    "empty_set": ValueError,
    "converter_issue": ValueError,
    "config_file": OSError,
    "file_not_found": FileNotFoundError,
    "wrong_value": ValueError,
    "no_exact_alg": NotImplementedError,
    "no_specific_alg": NotImplementedError,
    "solver_issue": RuntimeError,
    "no_suitable_solver": RuntimeError,
    "not_converged": RuntimeError,
    "empty_property": ValueError,
    "wrong_field_value": ValueError,
    "plot_properties": ValueError,
    "even_number_input_args": TypeError,
    "odd_number_input_args": TypeError,
    "num_input_args_constructor": TypeError,
    "redundant_name_value_pair": TypeError,
    "degenerate_set": ValueError,
    "yalmip": RuntimeError,
    "out_of_domain": ValueError,
    "special_error": RuntimeError,
    "not_supported": NotImplementedError,
    "not_defined": ValueError,
    "nn_layer_not_supported": NotImplementedError,
    "reach_set_explosion": RuntimeError,
    "out_of_memory": MemoryError,
    "noops": TypeError,
    "install": ImportError,
    "report_to_dev": RuntimeError,
    "deadline": TimeoutError,
    "out_of_float_range": OverflowError,
}


def _class_name(name):
    """dimension_mismatch -> DimensionMismatch."""
    return "".join(part.capitalize() for part in name.split("_"))


def _make(name, identifier, meaning):
    base = _BASES.get(name, RuntimeError)
    doc = f"CORA's {identifier}: {meaning}; also a {base.__name__}."
    return type(_class_name(name), (CORAError, base), {"identifier": identifier, "__doc__": doc})


def _make_warning(name, identifier, meaning):
    doc = f"The warnings of the kind {identifier}: {meaning}."
    attributes = {"identifier": identifier, "__doc__": doc}
    return type(_class_name(name) + "Warning", (CORAWarning,), attributes)


BY_NAME = {name: _make(name, identifier, meaning)
           for name, identifier, meaning in _cora._error_table()}

WARNINGS = [_make_warning(*row) for row in _cora._warning_table()]

# The warning class of an id as the records give it ("approximation")
WARNINGS_BY_ID = {cls.identifier[len("CORA:"):]: cls for cls in WARNINGS}

globals().update({cls.__name__: cls for cls in BY_NAME.values()})
globals().update({cls.__name__: cls for cls in WARNINGS})

# CORAError and CORAWarning are `cora.CORAError` and `cora.CORAWarning`: this module holds the
# classes of the identifiers, of errors and of warnings
__all__ = [cls.__name__ for cls in BY_NAME.values()] + [cls.__name__ for cls in WARNINGS]

# ----------------------------------------  END OF CODE  ----------------------------------------- #
