// bind_specification - the Python binding of specification
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <optional>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Specification `custom` for Python.
auto aux_specification_custom(const py::function &holds) {
    // the predicate gets the set as its Python class, under the GIL
    return Specification::custom([holds](const ContSet &S) {
        py::gil_scoped_acquire gil;
        return py::cast<bool>(holds(py::cast(&S, py::return_value_policy::reference)));
    });
}

/// Specification `type` for Python.
auto aux_specification_type(const Specification &spec) {
    // the name of the type as CORA spells it, in snake case
    switch (spec.type()) {
    case SpecType::custom:
        return "custom";
    case SpecType::invariant:
        return "invariant";
    case SpecType::logic:
        return "logic";
    case SpecType::safe_set:
        return "safe_set";
    default:
        return "unsafe_set";
    }
}

/// Specification `time` for Python.
py::object aux_specification_time(const Specification &spec) {
    if (!spec.time()) {
        return py::none();
    }
    return py::make_tuple(spec.time()->first, spec.time()->second);
}

/// Specification `check` for Python.
auto aux_specification_check_set(const Specification &spec, const ContSet &S,
                                 const std::pair<double, double> &time) {
    return spec.check(S, time);
}

/// Specification `check` for Python.
auto aux_specification_check_reach_set(const Specification &spec, const ReachSet<> &R, Tol tol) {
    return spec.check(R, tol);
}

/// Specification `check_points` for Python.
auto aux_specification_check_points(const Specification &spec, const py::object &points,
                                    const std::vector<double> &times) {
    return spec.check_points(matrix_of(points, "the points"), times);
}

/// Specification `check` for Python.
auto aux_specification_check_sets(const Specification &spec, const std::vector<Zonotope> &sets) {
    // whether every set of a list satisfies the specification
    return spec.check(sets);
}

/// Specification `first_violation` for Python.
auto aux_specification_first_violation(const Specification &spec,
                                       const std::vector<Zonotope> &sets) {
    return spec.first_violation(sets);
}

/// Specification `isequal_lists` for Python.
auto aux_specification_isequal_lists(const std::vector<Specification> &a,
                                     const std::vector<Specification> &b, Tol tol) {
    return isequal(a, b, tol);
}

/// Specification `robustness` for Python.
py::object aux_specification_robustness(const std::vector<Specification> &specs,
                                        const py::object &points,
                                        const std::optional<std::vector<double>> &times) {
    const Tensor P = matrix_of(points, "the points");
    if (times) {
        return py::float_(robustness(specs, P, *times));
    }
    return values(robustness(specs, P));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_specification(py::module_ &m) {
    // Specification -------------------------------------------------------------------------------

    py::class_<Specification> cls(m, "Specification", docs::Specification);

    cls.def_static(
           "safe_set", [](const py::object &S) { return Specification::safe_set(set_of(S)); },
           py::arg("S"), docs::Specification_safe_set)
        .def_static(
            "unsafe_set", [](const py::object &S) { return Specification::unsafe_set(set_of(S)); },
            py::arg("S"), docs::Specification_unsafe_set)
        .def_static("custom", &aux_specification_custom, py::arg("holds"),
                    docs::Specification_custom)
        .def_property_readonly("type", &aux_specification_type, docs::Specification_type)
        .def_static("logic", &Specification::logic, py::arg("formula"), docs::Specification_logic)
        .def_property_readonly("formula", &Specification::formula, py::return_value_policy::copy,
                               docs::Specification_formula)
        .def_static(
            "invariant", [](const py::object &S) { return Specification::invariant(set_of(S)); },
            py::arg("S"), docs::Specification_invariant)
        .def("with_time", &Specification::with_time, py::arg("t0"), py::arg("t1"),
             docs::Specification_with_time)
        .def("with_locations", &Specification::with_locations, py::arg("locations"),
             docs::Specification_with_locations)
        .def_property_readonly("time", &aux_specification_time, docs::Specification_time)
        .def_property_readonly("locations", &Specification::locations,
                               docs::Specification_locations)
        .def("check", &aux_specification_check_set, py::arg("S"), py::arg("time"),
             docs::Specification_check_ContSet_TimeSpan)
        .def("check", &aux_specification_check_reach_set, py::arg("reach_set"),
             py::arg("tol") = py::none(), docs::Specification_check_ContSet_TimeSpan)
        .def("check_points", &aux_specification_check_points, py::arg("points"),
             py::arg("times") = std::vector<double>(), docs::Specification_check_points)
        .def("project", &Specification::project, py::arg("dims"), docs::Specification_project)
        .def("isequal", &Specification::isequal, py::arg("other"), py::arg("tol") = py::none(),
             docs::Specification_isequal)
        .def("__eq__", [](const Specification &a, const Specification &b) { return a.isequal(b); })
        .def("__ne__", [](const Specification &a, const Specification &b) { return !a.isequal(b); })
        .def_property_readonly(
            "set", [](const Specification &spec) { return object_of(spec.set()); },
            docs::Specification_set)
        .def(
            "check", [](const Specification &spec, const ContSet &S) { return spec.check(S); },
            py::arg("S"), docs::Specification_check_ContSet)
        .def("check", &aux_specification_check_sets, py::arg("sets"),
             docs::Specification_check_vectorS)
        .def("first_violation", &aux_specification_first_violation, py::arg("sets"),
             docs::Specification_first_violation)
        .def_static("add", &cora::specification::add, py::arg("specs1"), py::arg("specs2"),
                    docs::add_vectorSpecification_vectorSpecification)
        .def_static("split_logic", &split_logic, py::arg("specs"), docs::split_logic)
        .def_static("is_empty", &is_empty, py::arg("specs"), docs::is_empty)
        .def_static("isequal_lists", &aux_specification_isequal_lists, py::arg("specs1"),
                    py::arg("specs2"), py::arg("tol") = py::none(),
                    "Whether two lists hold the same specifications in any order")
        .def_static("inverse", &inverse, py::arg("specs"), docs::inverse)
        .def_static("robustness", &aux_specification_robustness, py::arg("specs"),
                    py::arg("points"), py::arg("times") = py::none(),
                    docs::robustness_vectorSpecification_Tensor_vectordouble);
    def_display(cls);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
