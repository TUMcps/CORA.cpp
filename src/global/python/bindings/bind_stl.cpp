// bind_stl - the Python binding of stl
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h" // IWYU pragma: keep
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/rtl.h" // IWYU pragma: keep
#include "global/python/bindings/bindings.h"

#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::specification;
using cora::dynamics::ReachSet;
using cora::sets::PolyZonotope;
using cora::sets::Set;
using cora::sets::Zonotope;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An STL expression from a Python operand: an StlExpr, or a number as a constant.
StlExpr stl_expr(const py::object &o) {
    if (py::isinstance<StlExpr>(o)) {
        return o.cast<StlExpr>();
    }
    return StlExpr(o.cast<double>());
}

/// Stl `get_times` for Python.
auto aux_stl_get_times(const Stl &phi) {
    const StlTimes t = phi.get_times();
    return py::make_tuple(t.time_int, t.time_point);
}

/// Stl `conjunctive_normal_form` for Python.
auto aux_stl_conjunctive_normal_form(const Stl &phi, bool nnf) {
    return phi.conjunctive_normal_form(nnf ? StlNnf::given : StlNnf::compute);
}

/// Stl `disjunctive_normal_form` for Python.
auto aux_stl_disjunctive_normal_form(const Stl &phi, bool nnf) {
    return phi.disjunctive_normal_form(nnf ? StlNnf::given : StlNnf::compute);
}

/// Stl `model_check_trace` for Python.
auto aux_stl_model_check_trace(const Stl &phi, const py::object &x, const std::vector<double> &t) {
    return phi.model_check_trace(matrix_of(x, "the states"), t);
}

/// Stl `gradient_robustness` for Python.
auto aux_stl_gradient_robustness(const Stl &phi, const py::object &x,
                                 const std::vector<double> &t) {
    const auto [value, grad] = phi.gradient_robustness(matrix_of(x, "the states"), t);
    return py::make_tuple(value, values(grad));
}

/// Stl `robustness` for Python.
auto aux_stl_robustness(const Stl &phi, const py::object &x, const std::vector<double> &t) {
    return phi.robustness(matrix_of(x, "the states"), t);
}

/// Stl `in` for Python: the set as a Python object.
auto aux_stl_in(const std::vector<StlExpr> &x, const py::object &S) {
    return Stl::in(x, set_of(S));
}

/// Stl `convert2set` for Python: the set as its Python class.
py::object aux_stl_convert2set(const Stl &phi) { return object_of(phi.convert2set()); }

/// Stl `sampled_time` for Python.
auto aux_stl_sampled_time(const Stl &phi, double dt, bool nnf, const PredicateTable &time_int,
                          const PredicateTable &time_point) {
    return phi.sampled_time(dt, nnf ? StlNnf::given : StlNnf::compute, time_int, time_point);
}

/// Stl `model_check_reach_set` for Python, of one reachable set of class S.
template <class S>
bool aux_stl_model_check(const Stl &phi, const ReachSet<S> &R, const std::string &method) {
    return phi.model_check_reach_set(R, method);
}

/// Stl `model_check_reach_set` for Python, of the branches of a hybrid automaton.
template <class S>
bool aux_stl_model_check_branches(const Stl &phi, const std::vector<ReachSet<S>> &R,
                                  const std::string &method) {
    return phi.model_check_reach_set(R, method);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The expressions and formulas of signal temporal logic.
void bind_stl(py::module_ &m) {
    // StlExpr -------------------------------------------------------------------------------------

    py::class_<StlExpr>(m, "StlExpr", docs::StlExpr)
        .def(py::init<double>(), py::arg("c"), docs::StlExpr_StlExpr)
        .def_static("variable", &StlExpr::variable, py::arg("name"), py::arg("index"),
                    docs::StlExpr_variable)
        .def_static("variables", &StlExpr::variables, py::arg("name"), py::arg("n"),
                    docs::StlExpr_variables)
        .def_property_readonly("name", &StlExpr::name, docs::StlExpr_name)
        .def_property_readonly("index", &StlExpr::index, docs::StlExpr_index)
        .def_property_readonly("value", &StlExpr::value, docs::StlExpr_value)
        .def("variable_names", &StlExpr::variable_names, docs::StlExpr_variable_names)
        .def("is_linear", &StlExpr::is_linear, docs::StlExpr_is_linear)
        .def("power", &StlExpr::power, py::arg("k"), docs::StlExpr_power)
        .def("apply", &StlExpr::apply, py::arg("op"), docs::StlExpr_apply)
        .def("isequal", &StlExpr::isequal, py::arg("other"), docs::StlExpr_isequal)
        .def("__add__", [](const StlExpr &a, const py::object &b) { return a.plus(stl_expr(b)); })
        .def("__radd__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).plus(a); })
        .def("__sub__", [](const StlExpr &a, const py::object &b) { return a.minus(stl_expr(b)); })
        .def("__rsub__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).minus(a); })
        .def("__mul__", [](const StlExpr &a, const py::object &b) { return a.times(stl_expr(b)); })
        .def("__rmul__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).times(a); })
        .def("__pow__", [](const StlExpr &a, double k) { return a.power(k); })
        .def("__lt__", [](const StlExpr &a, const py::object &b) { return a.lt(stl_expr(b)); })
        .def("__le__", [](const StlExpr &a, const py::object &b) { return a.le(stl_expr(b)); })
        .def("__gt__", [](const StlExpr &a, const py::object &b) { return a.gt(stl_expr(b)); })
        .def("__ge__", [](const StlExpr &a, const py::object &b) { return a.ge(stl_expr(b)); })
        .def("__str__", &StlExpr::to_string)
        .def("__repr__", [](const StlExpr &e) { return "StlExpr(" + e.to_string() + ")"; });


    // Stl -----------------------------------------------------------------------------------------

    py::class_<StlMilp>(m, "StlMilp", docs::StlMilp)
        .def_readonly("program", &StlMilp::program, docs::StlMilp_program)
        .def_readonly("states", &StlMilp::states, docs::StlMilp_states)
        .def_readonly("robustness", &StlMilp::robustness, docs::StlMilp_robustness)
        .def_readonly("variables", &StlMilp::variables, docs::StlMilp_variables)
        .def_readonly("t", &StlMilp::t, docs::StlMilp_t);

    py::class_<Stl>(m, "Stl", docs::Stl)
        .def(py::init<bool>(), py::arg("value"), docs::Stl_Stl)
        .def_property_readonly("temporal", &Stl::temporal, docs::Stl_temporal)
        .def_property_readonly("id", &Stl::id, docs::Stl_id)
        .def_property_readonly("lower", &Stl::from,
                               "The start of the window of a temporal operator")
        .def_property_readonly("upper", &Stl::to, "The end of the window of a temporal operator")
        .def("not_", &Stl::not_, docs::Stl_not_)
        .def("and_", &Stl::and_, py::arg("other"), docs::Stl_and_)
        .def("or_", &Stl::or_, py::arg("other"), docs::Stl_or_)
        .def("implies", &Stl::implies, py::arg("other"), docs::Stl_implies)
        .def("next", &Stl::next, py::arg("a"), docs::Stl_next)
        .def("finally_", &Stl::finally, py::arg("time"),
             "The formula holds at some time of the window")
        .def("globally", &Stl::globally, py::arg("time"), docs::Stl_globally)
        .def("until", &Stl::until, py::arg("other"), py::arg("time"), docs::Stl_until)
        .def("release", &Stl::release, py::arg("other"), py::arg("time"), docs::Stl_release)
        .def("isequal", &Stl::isequal, py::arg("other"), docs::Stl_isequal)
        .def("get_variables", &Stl::get_variables, docs::Stl_get_variables)
        .def("get_times", &aux_stl_get_times, docs::Stl_get_times)
        .def("maximum_time", &Stl::maximum_time, docs::Stl_maximum_time)
        .def("minimum_time", &Stl::minimum_time, docs::Stl_minimum_time)
        .def("desugar", &Stl::desugar, docs::Stl_desugar)
        .def("negation_normal_form", &Stl::negation_normal_form, docs::Stl_negation_normal_form)
        .def("eliminate_true_false", &Stl::eliminate_true_false, docs::Stl_eliminate_true_false)
        .def("conjunctive_normal_form", &aux_stl_conjunctive_normal_form, py::arg("nnf") = false,
             docs::Stl_conjunctive_normal_form)
        .def("disjunctive_normal_form", &aux_stl_disjunctive_normal_form, py::arg("nnf") = false,
             docs::Stl_disjunctive_normal_form)
        .def("assign_identifiers", &Stl::assign_identifiers, docs::Stl_assign_identifiers)
        .def("combine_next", &Stl::combine_next, docs::Stl_combine_next)
        .def("get_clauses", &Stl::get_clauses, py::arg("type") = "cnf", docs::Stl_get_clauses)
        .def("model_check_trace", &aux_stl_model_check_trace, py::arg("x"), py::arg("t"),
             docs::Stl_model_check_trace)
        .def("robustness", &aux_stl_robustness, py::arg("x"), py::arg("t"), docs::Stl_robustness)
        .def("robustness_encoding_milp", &Stl::robustness_encoding_milp, py::arg("dt"),
             py::arg("M") = 1000.0, docs::Stl_robustness_encoding_milp)
        .def("gradient_robustness", &aux_stl_gradient_robustness, py::arg("x"), py::arg("t"),
             docs::Stl_gradient_robustness)
        .def("is_predicate", &Stl::is_predicate, docs::Stl_is_predicate)
        .def("is_linear_predicate", &Stl::is_linear_predicate, docs::Stl_is_linear_predicate)
        .def_static("proposition", &Stl::proposition, py::arg("name"), py::arg("ap"),
                    docs::Stl_proposition)
        .def_property_readonly("name", &Stl::name, docs::Stl_name)
        .def_property_readonly("atomic_proposition", &Stl::atomic_proposition,
                               docs::Stl_atomic_proposition)
        .def_static("in_", &aux_stl_in, py::arg("x"), py::arg("S"), docs::Stl_in)
        .def_static("polytope2stl", &Stl::polytope2stl, py::arg("x"), py::arg("P"),
                    docs::Stl_polytope2stl)
        .def_static("generate_random", &Stl::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("nr_operators") = py::none(),
                    py::arg("nested_ops") = py::none(), py::arg("final_time") = py::none(),
                    py::arg("time_step") = py::none(), py::arg("domain") = py::none(),
                    docs::Stl_generate_random)
        .def("combine_atomic_propositions", &Stl::combine_atomic_propositions,
             docs::Stl_combine_atomic_propositions)
        .def("consistent_time_step", &Stl::consistent_time_step, py::arg("dt"),
             docs::Stl_consistent_time_step)
        .def("convert2set", &aux_stl_convert2set, docs::Stl_convert2set)
        .def("eval_predicates", &Stl::eval_predicates, py::arg("time_int"),
             py::arg("time_point") = PredicateTable(), docs::Stl_eval_predicates)
        .def("evaluate_signal",
             py::overload_cast<double, const std::map<std::string, FiniteSignal<Kleene>> &>(
                 &Stl::evaluate_signal, py::const_),
             py::arg("dur"), py::arg("signals"),
             docs::Stl_evaluate_signal_double_mapstringFiniteSignalKleene)
        .def("evaluate_signal",
             py::overload_cast<double, const std::map<std::string, FiniteSignal<bool>> &>(
                 &Stl::evaluate_signal, py::const_),
             py::arg("dur"), py::arg("signals"),
             docs::Stl_evaluate_signal_double_mapstringFiniteSignalbool)
        .def("masks", &Stl::masks, py::arg("dom") = StlInterval(0.0), py::arg("val") = "any",
             docs::Stl_masks)
        .def("model_check_reach_set", &aux_stl_model_check<Zonotope>, py::arg("R"),
             py::arg("method") = "rtl", docs::Stl_model_check_reach_set_ReachSetS_string)
        .def("model_check_reach_set", &aux_stl_model_check<PolyZonotope>, py::arg("R"),
             py::arg("method") = "rtl", docs::Stl_model_check_reach_set_ReachSetS_string)
        .def("model_check_reach_set", &aux_stl_model_check<Set>, py::arg("R"),
             py::arg("method") = "rtl", docs::Stl_model_check_reach_set_ReachSetS_string)
        .def("model_check_reach_set", &aux_stl_model_check_branches<Zonotope>, py::arg("R"),
             py::arg("method") = "signals", docs::Stl_model_check_reach_set_vectorReachSetS_string)
        .def("model_check_reach_set", &aux_stl_model_check_branches<PolyZonotope>, py::arg("R"),
             py::arg("method") = "signals", docs::Stl_model_check_reach_set_vectorReachSetS_string)
        .def("model_check_reach_set", &aux_stl_model_check_branches<Set>, py::arg("R"),
             py::arg("method") = "signals", docs::Stl_model_check_reach_set_vectorReachSetS_string)
        .def("sampled_time", &aux_stl_sampled_time, py::arg("dt"), py::arg("nnf") = false,
             py::arg("time_int") = PredicateTable(), py::arg("time_point") = PredicateTable(),
             docs::Stl_sampled_time)
        .def("stl2rtl", &Stl::stl2rtl, py::arg("dt"), py::arg("is_sampled") = false,
             docs::Stl_stl2rtl)
        .def("__and__", [](const Stl &a, const Stl &b) { return a.and_(b); })
        .def("__or__", [](const Stl &a, const Stl &b) { return a.or_(b); })
        .def("__invert__", [](const Stl &a) { return a.not_(); })
        .def("__eq__", &Stl::isequal)
        .def("__ne__", [](const Stl &a, const Stl &b) { return !a.isequal(b); })
        .def("__str__", &Stl::to_string)
        .def("__repr__", [](const Stl &phi) { return "Stl(" + phi.to_string() + ")"; });
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
