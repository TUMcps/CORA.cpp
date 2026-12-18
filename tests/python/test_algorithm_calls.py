"""test_algorithm_calls - the forms of a call with an algorithm, and the checks of one's own

The problem as a ReachProblem, a dict or keywords; the algorithm as an object of
cora.dynamics.alg, a name with keywords or with a dict of options, or one's own Python algorithm
with its options. Every built-in algorithm of the operations Python runs, by object and by name,
gives the same result; an object of another operation is refused. The messages of the refusals are
asserted in full, one per kind.
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest
from typing import Literal

import cora
import numpy as np
from cora.dynamics import (
    ErrorOrder,
    IntermediateOrder,
    LinearSys,
    NonlinearSys,
    Option,
    ReachProblem,
    ReachSet,
    TaylorTerms,
    TensorOrder,
    TimeStep,
    alg,
    register_algorithm,
)
from cora.errors import RedundantNameValuePair, WrongValue
from cora.sets import Zonotope


# The forms of a call ------------------------------------------------------------------------------

class CallForms(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = LinearSys(np.array([[-1.0, -4.0], [4.0, -1.0]]))
        self.X0 = Zonotope(np.array([1.0, 1.0]), 0.1 * np.eye(2))
        self.problem = ReachProblem(initial_set=self.X0, t_final=0.4)

    def test_every_form_gives_the_same_sets(self):
        # the typed form, the name with keywords, with a dict, the problem as dict and as keywords
        typed = self.sys.reach(self.problem, alg.Standard(time_step=0.05))
        forms = [
            self.sys.reach(self.problem, "standard", time_step=0.05),
            self.sys.reach(self.problem, "standard", {"time_step": 0.05}),
            self.sys.reach(self.problem, alg=alg.Standard(time_step=0.05)),
            self.sys.reach({"initial_set": self.X0, "t_final": 0.4}, alg="standard", time_step=0.05),
            self.sys.reach(initial_set=self.X0, t_final=0.4, alg="standard", time_step=0.05),
        ]
        for R in forms:
            self.assertTrue(same(typed, R))

    def test_what_belongs_elsewhere_is_refused(self):
        # an option next to an object, a field next to a problem, a key twice, a dict after an object
        self.assertMessage(WrongValue, lambda: self.sys.reach(
            self.problem, alg.Standard(time_step=0.05), time_step=0.1),
            "LinearSys.reach: time_step belongs into the algorithm: alg.Standard(..., time_step=...), "
            "not next to it")
        self.assertMessage(WrongValue, lambda: self.sys.reach(
            self.problem, "standard", t_final=1.0, time_step=0.05),
            "LinearSys.reach: t_final belongs into the problem: ReachProblem(..., t_final=...), "
            "not next to it")
        self.assertMessage(WrongValue, lambda: self.sys.reach(
            self.problem, "standard", {"time_step": 0.05}, time_step=0.05),
            "LinearSys.reach: time_step is given twice, in the dict of the options and as a keyword")
        self.assertMessage(WrongValue, lambda: self.sys.reach(
            self.problem, alg.Standard(time_step=0.05), {"time_step": 0.05}),
            'LinearSys.reach: a dict of options follows the name of an algorithm: '
            '(problem, "name", {...})')

    def test_a_dict_is_checked_as_the_problem(self):
        # an unknown key with the closest name, a value of the wrong type
        self.assertMessage(RedundantNameValuePair, lambda: self.sys.reach(
            {"initial_set": self.X0, "t_finl": 0.4}, "standard", time_step=0.05),
            "LinearSys.reach: unknown keyword 't_finl'; did you mean 't_final'?")
        self.assertMessage(WrongValue, lambda: self.sys.reach(
            {"initial_set": self.X0, "t_final": "a"}, "standard", time_step=0.05),
            "LinearSys.reach: t_final must be a float, got 'a'")

    def test_an_object_of_another_operation_is_refused(self):
        with self.assertRaisesRegex(WrongValue, "is no algorithm of LinearSys.reach"):
            self.sys.reach(self.problem, alg.RungeKutta4())
        with self.assertRaisesRegex(RedundantNameValuePair, "did you mean 'time_step'"):
            alg.Standard(time_stp=0.1)

    def assertMessage(self, error, call, message):
        with self.assertRaises(error) as caught:
            call()
        self.assertEqual(str(caught.exception), message)


# Every built in algorithm by object and by name ---------------------------------------------------

class EveryBuiltIn(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.X0 = Zonotope(np.array([1.0, 1.0]), 0.1 * np.eye(2))

    def test_the_reach_of_a_linear_system(self):
        # each class by object and by name; LinParamStandard, "standard" of LinParamSys, is refused
        sys = LinearSys(np.array([[-1.0, -4.0], [4.0, -1.0]]))
        problem = ReachProblem(initial_set=self.X0, t_final=0.2)
        names = cora.choices(LinearSys.reach, "alg").names()
        for cls in (alg.Standard, alg.WrappingFree, alg.FromStart):
            self.assertIn(cls.name, names)
            self.assertTrue(same(sys.reach(problem, cls(time_step=0.05)),
                                 sys.reach(problem, cls.name, {"time_step": 0.05})), cls.name)
        with self.assertRaisesRegex(WrongValue, "is no algorithm of LinearSys.reach"):
            sys.reach(problem, alg.LinParamStandard(time_step=0.05))

    def test_every_class_is_a_registered_algorithm_with_its_options(self):
        # each class: made with its defaults, listed by an operation with the registry's options
        operations = ["LinearSys.reach", "LinearSys.reach_backward", "LinearSys.simulate",
                      "LinearSys.simulate_random", "LinearSys.verify", "LinearSysDT.reach",
                      "LinearSysDT.isconform", "LinParamSys.reach", "NonlinearSys.reach",
                      "NonlinearSys.simulate", "NonlinearSys.simulate_random",
                      "NonlinDASys.reach", "NonlinearSysDT.reach"]
        for cls in (getattr(alg, name) for name in alg.__all__):
            listed = [cora.choices(op, "alg")[cls.name] for op in operations
                      if cls.name in cora.choices(op, "alg").names()]
            self.assertTrue(listed, cls.__name__)
            fields = {name for name in dir(cls) if isinstance(getattr(cls, name), property)}
            self.assertTrue(any({o["name"] for o in e.options} == fields for e in listed), cls.__name__)
            self.assertTrue(repr(cls()).startswith(f"alg.{cls.__name__}("))

    def test_the_reach_of_a_nonlinear_system(self):
        sys = NonlinearSys(lambda x, u: [x[1], -x[0] + u[0]], 2, 1)
        problem = ReachProblem(initial_set=self.X0, input_set=Zonotope(np.zeros(1), 0.01 * np.ones((1, 1))),
                               t_final=0.1)
        self.assertTrue(same(sys.reach(problem, alg.Linearization(time_step=0.05)),
                             sys.reach(problem, "linearization", time_step=0.05)))


# Own algorithms and the checks of their options ---------------------------------------------------

@register_algorithm(LinearSys.reach, "test_damped", replace=True)
def test_damped(sys, problem, time_step: TimeStep = 0.1, terms: TaylorTerms = 4,
                damping: float = Option(0.5, min=0, max=1), order: int = 2, label: str = "a"):
    """Euler steps of the test, damped."""
    received.update(time_step=time_step, terms=terms, damping=damping, order=order, label=label)
    return ReachSet(time_interval=[problem.initial_set], time_point=[problem.initial_set])


@register_algorithm("LinearSys.reach", "test_required", replace=True)
def test_required(sys, problem, *, gain: float):
    """An algorithm with a required option."""
    return ReachSet(time_interval=[problem.initial_set], time_point=[problem.initial_set])


received = {}


class OwnAlgorithm(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = LinearSys(np.array([[-1.0]]))
        self.problem = ReachProblem(initial_set=Zonotope(np.array([1.0]), np.array([[0.1]])),
                                    t_final=1.0)

    def test_both_forms_run_it_with_plain_values(self):
        # by object and by name; an int for a float arrives as a float
        self.sys.reach(self.problem, test_damped(time_step=1, damping=0.25))
        self.assertEqual(received, {"time_step": 1.0, "terms": 4, "damping": 0.25, "order": 2,
                                    "label": "a"})
        self.assertIs(type(received["time_step"]), float)
        self.sys.reach(self.problem, "test_damped", {"order": 3})
        self.assertEqual(received["order"], 3)

    def test_names_types_and_limits_are_checked(self):
        # the names first: unknown with the closest, missing by its name
        label = "alg 'test_damped'"
        self.assertMessage(RedundantNameValuePair, lambda: test_damped(time_stp=0.1),
                           f"{label}: unknown option 'time_stp'; did you mean 'time_step'? The "
                           "options are time_step, terms, damping, order, label")
        self.assertMessage(WrongValue, lambda: test_required(),
                           "alg 'test_required': the option gain is missing; give it, "
                           "e.g. test_required(gain=...)")
        # the types of the annotations
        self.assertMessage(WrongValue, lambda: test_damped(time_step="a"),
                           f"{label}: time_step must be a float, got 'a'")
        self.assertMessage(WrongValue, lambda: test_damped(order=2.5),
                           f"{label}: order must be an int, got 2.5")
        self.assertMessage(WrongValue, lambda: test_damped(label=1),
                           f"{label}: label must be a str, got 1")
        # the limits of a common option and of an Option, none of a plain int
        self.assertMessage(WrongValue, lambda: test_damped(time_step=0),
                           f"{label}: time_step must be positive and finite, got 0; e.g. "
                           "test_damped(time_step=0.01)")
        self.assertMessage(WrongValue, lambda: test_damped(terms=0),
                           f"{label}: terms must be at least 1, got 0")
        self.assertMessage(WrongValue, lambda: test_damped(damping=2),
                           f"{label}: damping must lie in [0, 1], got 2")
        test_damped(order=-5)

    def test_by_name_the_same_checks(self):
        with self.assertRaisesRegex(RedundantNameValuePair, "did you mean 'time_step'"):
            self.sys.reach(self.problem, "test_damped", time_stp=0.1)
        with self.assertRaisesRegex(WrongValue, "it belongs|belongs into the algorithm"):
            self.sys.reach(self.problem, test_damped(), time_step=0.1)

    def assertMessage(self, error, call, message):
        with self.assertRaises(error) as caught:
            call()
        self.assertEqual(str(caught.exception), message)


# The rules with the problem and across options -----------------------------------------------------

@register_algorithm(LinearSys.reach, "test_rules", replace=True)
def test_rules(sys, problem, time_step: TimeStep = 0.1, tensor_order: TensorOrder = 2,
               error_order: ErrorOrder = 0, intermediate_order: IntermediateOrder = 0,
               constraints: Literal["gen", "half", "auto"] = Option(
                   "auto", choices={"gen": "generators of the disturbance", "half": "halfspaces",
                                    "auto": "chosen by the dimension"}),
               first: int = 0, last: int = 0):
    """An algorithm with the common options of the rules."""
    return ReachSet(time_interval=[problem.initial_set], time_point=[problem.initial_set])


@test_rules.check
def _(sys, problem, *, first, last):
    if first > last:
        raise ValueError(f"first must not exceed last, got first={first}, last={last}.\n"
                         "  Use first <= last.")


class RulesAndBounds(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = LinearSys(np.array([[-1.0]]))
        self.problem = ReachProblem(initial_set=Zonotope(np.array([1.0]), np.array([[0.1]])),
                                    t_final=1.2)

    def test_each_kind_of_message_in_full(self):
        label = "alg 'test_rules'"
        # the bound by the problem, by object and by name; a message of a call starts with its name
        bound = (f"LinearSys.reach: {label}: time_step must be positive and at most t_final (1.2), got 2.\n"
                 "  Use a smaller time_step, e.g. time_step=0.01, or a larger t_final.")
        self.assertMessage(WrongValue, lambda: self.sys.reach(self.problem, test_rules(time_step=2.0)),
                           bound)
        self.assertMessage(WrongValue, lambda: self.sys.reach(self.problem, "test_rules", time_step=2.0),
                           bound)
        # a rule across options, matched by the kinds of TensorOrder, ErrorOrder, IntermediateOrder
        self.assertMessage(WrongValue, lambda: self.sys.reach(self.problem, test_rules(tensor_order=3)),
                           f"LinearSys.reach: {label}: tensor_order=3 needs error_order and "
                           "intermediate_order.\n"
                           "  Set both, e.g. error_order=10, intermediate_order=10, or use "
                           "tensor_order=2.")
        self.sys.reach(self.problem, test_rules(tensor_order=3, error_order=5, intermediate_order=5))
        # a string choice with its descriptions and the closest one
        self.assertMessage(WrongValue, lambda: test_rules(constraints="halfs"),
                           f"{label}: constraints must be one of 'gen' (generators of the "
                           "disturbance), 'half' (halfspaces), 'auto' (chosen by the dimension), "
                           "got 'halfs'. Did you mean 'half'?")
        # the check of its own runs last, named after the algorithm
        self.assertMessage(WrongValue, lambda: self.sys.reach(self.problem, test_rules(first=2, last=1)),
                           f"LinearSys.reach: {label}: first must not exceed last, got first=2, last=1.\n"
                           "  Use first <= last.")

    def test_a_built_in_algorithm_has_the_same_bound(self):
        self.assertMessage(WrongValue, lambda: self.sys.reach(self.problem, alg.Standard(time_step=2.0)),
                           "LinearSys.reach: alg 'standard': time_step must be positive and at most "
                           "t_final (1.2), got 2.\n  Use a smaller time_step, e.g. time_step=0.01, "
                           "or a larger t_final.")

    def assertMessage(self, error, call, message):
        with self.assertRaises(error) as caught:
            call()
        self.assertEqual(str(caught.exception), message)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def same(a, b):
    """Whether two reachable sets are equal bit for bit."""
    def equal(X, Y):
        return np.array_equal(np.asarray(X.center), np.asarray(Y.center)) and \
            np.array_equal(np.asarray(X.generators), np.asarray(Y.generators))
    return len(a.time_point) == len(b.time_point) and \
        all(equal(X, Y) for X, Y in zip(a.time_point, b.time_point, strict=True)) and \
        all(equal(X, Y) for X, Y in zip(a.time_interval, b.time_interval, strict=True))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
