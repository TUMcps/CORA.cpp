"""extend - algorithms written in Python, run by the systems like the built-in ones

A prototype of an algorithm registers itself for an operation of a system; the system then runs
it after the problem checks of the built-in algorithms, and the result is that of a built-in one
(a cora.dynamics.ReachSet for reach, so cora.plotting.plot draws it). It may use every public
building block (sys.correction_matrix_state, Zonotope.linear_map, ...).

    @register_algorithm(LinearSys.reach, "my_euler")
    def my_euler(sys, problem, time_step: TimeStep = 0.1):
        ...                          # problem.initial_set, problem.input_set, problem.t_final
        return ReachSet(time_interval=[...], time_point=[...])

    R = sys.reach(problem, my_euler(time_step=0.05))
    R = sys.reach(problem, "my_euler", time_step=0.05)

An algorithm that goes step by step yields its steps instead (a generator): what it keeps between
them stays in its local variables, reach collects them, and a location of a hybrid automaton takes
them until its sets leave the invariant, as the flow of HybridAutomaton.reach (flow=...).

    @register_algorithm(LinearSys.reach, "my_steps")
    def my_steps(sys, problem, time_step: TimeStep = 0.1):
        ...                          # once, before the first step
        while True:
            ...                      # one step
            yield Step(time_point=Rtp, time_interval=Rti, length=time_step)

The parameters after (sys, problem) are its options, checked before it runs (options.py): an
unknown one with the closest name, a missing one by its name, the types of the annotations (a
Literal is a choice of strings), the limits of Option, the bound by the problem (TimeStep: at
most t_final), the rules across the common options of C++, then the check of its own
(@my_euler.check). The function is kept in the registry of the library with the algorithms of C++:
cora.choices(LinearSys.reach, "alg") lists it, cora.help(LinearSys.reach, "alg", "my_euler") shows
its options.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   13-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import os
import typing
from typing import Any, Callable

from .. import _cora
from .._help import _name_of
from ..errors import CORAError
from .options import REQUIRED, Option


def register_algorithm(operation: Any, name: str,
                       replace: bool = False) -> Callable[[Callable[..., Any]], "Algorithm"]:
    """A decorator: registers the function as the algorithm `name` of the operation (LinearSys.reach
    or "LinearSys.reach") in the registry of the library; replace=True replaces an own one of the
    name. It returns the algorithm, which my_alg(time_step=0.1) configures for a call."""
    def register(function: Callable[..., Any]) -> Algorithm:
        algorithm = Algorithm(_name_of(operation), name, function)
        system, method = algorithm.owner.split(".")
        _cora._register_algorithm(system, method, name, algorithm._run_by_name,
                                  _description(function), algorithm._table(), _source(function),
                                  replace)
        return algorithm
    return register


class Step:
    """One step of an algorithm that goes step by step: the set at its end (time_point), the set
    over it (time_interval, optional) and its length (0: not said)."""

    def __init__(self, time_point, time_interval=None, length=0.0):
        self.time_point = time_point
        self.time_interval = time_interval
        self.length = length

    def __repr__(self):
        return f"Step(length={self.length!r})"


class Algorithm:
    """An algorithm written in Python, as register_algorithm returns it: my_alg(time_step=0.1) is
    the algorithm with these options, for sys.reach(problem, my_alg(time_step=0.1))."""

    def __init__(self, owner, name, function):
        self.owner = owner
        self.name = name
        self.function = function
        self.options = _options(function)
        self.__doc__ = function.__doc__
        self.label = f"alg '{name}'"
        self.own_check = None

    def __call__(self, **options):
        """The algorithm with the options, checked now."""
        return Configured(self, self.checked(options))

    def check(self, function):
        """A decorator: `function(sys, problem, **options)` refuses what the algorithm cannot take
        across its options and the problem; it runs before the algorithm, after the other checks,
        and its error becomes CORA's, named after the algorithm."""
        self.own_check = function
        return function

    def __repr__(self):
        return f"<algorithm '{self.name}' of {self.owner}>"

    def checked(self, options):
        """The options as the function receives them: names, types and limits checked."""
        # names first: an unknown one with the closest, a missing one by its name
        label = self.label
        known = [o.name for o in self.options]
        for key in options:
            if key not in known:
                hint = _cora._did_you_mean(key, known)
                _cora._fail(f"{label}: unknown option '{key}'" + hint
                            + ((" The" if hint else "; the") + f" options are {', '.join(known)}"
                               if known else "; it has no options"), True)
        out = {}
        for o in self.options:
            if o.name in options:
                out[o.name] = o.convert(label, self.name, options[o.name])
            elif o.default is REQUIRED:
                _cora._fail(f"{label}: the option {o.name} is missing; give it, e.g. "
                            f"{self.name}({o.name}=...)")
            else:
                out[o.name] = o.default
        return out

    def _run_by_name(self, sys, problem, **options):
        """The run for a call by name: the keywords are the options."""
        return Configured(self, self.checked(options))._cora_run(sys, problem)

    def check_call(self, sys, problem, options):
        """The checks with the problem: its bounds, the rules across options, the own check."""
        # the bounds of the problem (time_step at most t_final)
        for o in self.options:
            bound = o.at_most_problem
            value = options.get(o.name)
            if bound and isinstance(value, (int, float)) and hasattr(problem, bound):
                limit = float(getattr(problem, bound))
                wrong = _cora._violation_of_problem(o.name, o.limits or {}, float(value),
                                                    o.type is int, bound, limit)
                if wrong:
                    _cora._fail(f"{self.label}: {wrong}")
        # the rules across the common options, matched by their kind
        given = [(o.kind, o.name, float(options[o.name])) for o in self.options
                 if o.kind and isinstance(options.get(o.name), (int, float))]
        _cora._check_rules(self.label, given)
        # the check of its own, its error named after the algorithm
        if self.own_check is not None:
            try:
                self.own_check(sys, problem, **_accepted(self.own_check, options))
            except CORAError:
                raise
            except Exception as error:  # noqa: BLE001  any refusal of the check becomes CORA's
                _cora._fail(f"{self.label}: {error}")

    def _table(self):
        """The options for the registry: name, type, default, description."""
        return [[o.name, o.type_name(), "" if o.default is REQUIRED else repr(o.default), o.doc]
                for o in self.options]


class Configured:
    """An algorithm written in Python with its options, which a system's operation runs."""

    def __init__(self, algorithm, options):
        self.algorithm = algorithm
        self.options = options

    @property
    def name(self):
        """The name it is registered under."""
        return self.algorithm.name

    @property
    def _cora_owner(self):
        """The operation it belongs to, "LinearSys.reach"."""
        return self.algorithm.owner

    @property
    def _cora_steps(self):
        """Whether it goes step by step: its function yields the steps (a generator)."""
        return inspect.isgeneratorfunction(self.algorithm.function)

    @property
    def _cora_options(self):
        """The names of its options."""
        return [o.name for o in self.algorithm.options]

    def _cora_run(self, sys, problem):
        """Runs it: the system calls this after its problem checks; the steps of one that goes
        step by step are collected into its ReachSet."""
        self.algorithm.check_call(sys, problem, self.options)
        result = self.algorithm.function(sys, problem, **self.options)
        if self._cora_steps:
            return _cora._collect_steps(result, problem.initial_set)
        return result

    def __repr__(self):
        shown = ", ".join(f"{k}={v!r}" for k, v in self.options.items())
        return f"{self.algorithm.name}({shown})"


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

class _Spec:
    """One option of an algorithm written in Python: its name, type, limits and default."""

    def __init__(self, parameter):
        self.name = parameter.name
        hint = parameter.annotation if parameter.annotation is not parameter.empty else None
        default = parameter.default if parameter.default is not parameter.empty else REQUIRED
        self.limits, self.doc, self.choices = None, "", None
        # a Literal of strings: the choices, without descriptions
        if typing.get_origin(hint) is typing.Literal:
            self.choices, hint = {c: "" for c in typing.get_args(hint)}, str
        # limits from a type derived from Option, or from an Option as the default
        if isinstance(hint, type) and issubclass(hint, Option):
            self.doc = (hint.__doc__ or "").split("\n")[0]
            self.limits, hint = hint.limits, hint.base
        if isinstance(default, Option):
            self.limits, self.doc, default = default.limits, default.doc, default.default
            self.choices = {**(self.choices or {}), **parameter.default.choices} \
                if parameter.default.choices is not None else self.choices
        self.type = hint if hint in (float, int, str, bool) else None
        self.default = default
        self.kind = (self.limits or {}).get("kind")
        self.at_most_problem = (self.limits or {}).get("at_most_problem")

    def type_name(self):
        """The name of the type, "object" without an annotation."""
        return self.type.__name__ if self.type is not None else "object"

    def convert(self, label, alg, value):
        """The value as the function receives it: of the annotated type, inside the limits."""
        kind = self.type
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        integral = number and isinstance(value, int)
        wrong = (kind is float and not number) or (kind is int and not integral) \
            or (kind is str and not isinstance(value, str)) \
            or (kind is bool and not isinstance(value, bool))
        if wrong:
            article = "an" if kind is int else "a"
            _cora._fail(f"{label}: {self.name} must be {article} {kind.__name__}, got {value!r}")
        value = float(value) if kind is float else value
        if self.choices is not None and isinstance(value, str):
            wrong = _cora._violation_of_choice(list(self.choices.items()), value)
            if wrong:
                _cora._fail(f"{label}: {self.name} {wrong}")
        if self.limits is not None and number:
            self._check_limits(label, alg, value)
        return value

    def _check_limits(self, label, alg, value):
        """Refuses a value outside the limits with the message of C++, and a Python example."""
        limits = {k: v for k, v in self.limits.items() if k != "example"}
        try:
            _cora._check_option(label, self.name, float(value), self.type is int, limits, "")
        except CORAError as error:
            example = self.limits.get("example")
            hint = f"; e.g. {alg}({self.name}={example})" if example else ""
            raise type(error)(str(error) + hint) from None


def _options(function):
    """The options of the function: its parameters after (sys, problem)."""
    parameters = list(inspect.signature(function).parameters.values())[2:]
    return [_Spec(p) for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _accepted(function, options):
    """The options that `function` takes as keywords: all with **kwargs, else those it names."""
    parameters = inspect.signature(function).parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return options
    names = {p.name for p in parameters}
    return {k: v for k, v in options.items() if k in names}


def _description(function):
    """The first line of the docstring of the function; "" without one."""
    doc = inspect.getdoc(function) or ""
    return doc.split("\n\n")[0].replace("\n", " ")


def _source(function):
    """The file and line of the function, "my_file.py:12"."""
    code = getattr(function, "__code__", None)
    if code is None:
        return "Python"
    return os.path.basename(code.co_filename) + ":" + str(code.co_firstlineno)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
