// bind_specification - the Python binding of specification
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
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


// ===========================================  MAIN  =========================================== //

void bind_specification(py::module_ &m) {
    auto specification =
        py::class_<Specification>(m, "Specification", docs::Specification)
            // the set is of any class; the set classes decide
            .def_static(
                "safe_set", [](const py::object &S) { return Specification::safe_set(set_of(S)); },
                py::arg("S"), docs::Specification_safe_set)
            .def_static(
                "unsafe_set",
                [](const py::object &S) { return Specification::unsafe_set(set_of(S)); },
                py::arg("S"), docs::Specification_unsafe_set)
            .def_static(
                "custom",
                [](const py::function &holds) {
                    // the predicate gets the set as its Python class, under the GIL
                    return Specification::custom([holds](const ContSet &S) {
                        py::gil_scoped_acquire gil;
                        return py::cast<bool>(
                            holds(py::cast(&S, py::return_value_policy::reference)));
                    });
                },
                py::arg("holds"),
                // the predicate is the whole specification
                docs::Specification_custom)
            // the type, the window and the locations
            .def_property_readonly(
                "type",
                [](const Specification &spec) {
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
                },
                docs::Specification_type)
            // the logic specification and its formula
            .def_static("logic", &Specification::logic, py::arg("formula"),
                        docs::Specification_logic)
            .def_property_readonly("formula", &Specification::formula,
                                   py::return_value_policy::copy, docs::Specification_formula)
            .def_static(
                "invariant",
                [](const py::object &S) { return Specification::invariant(set_of(S)); },
                py::arg("S"), docs::Specification_invariant)
            // the window and the locations
            .def("with_time", &Specification::with_time, py::arg("t0"), py::arg("t1"),
                 docs::Specification_with_time)
            .def("with_locations", &Specification::with_locations, py::arg("locations"),
                 docs::Specification_with_locations)
            .def_property_readonly(
                "time",
                [](const Specification &spec) -> py::object {
                    if (!spec.time()) {
                        return py::none();
                    }
                    return py::make_tuple(spec.time()->first, spec.time()->second);
                },
                docs::Specification_time)
            .def_property_readonly("locations", &Specification::locations,
                                   docs::Specification_locations)
            // checks against a time, a reach set and points
            .def(
                "check",
                [](const Specification &spec, const ContSet &S,
                   const std::pair<double, double> &time) { return spec.check(S, time); },
                py::arg("S"), py::arg("time"), docs::Specification_check_2)
            .def(
                "check",
                [](const Specification &spec, const ReachSet<> &R, Tol tol) {
                    return spec.check(R, tol);
                },
                py::arg("reach_set"), py::arg("tol") = py::none(), docs::Specification_check_2)
            // points, with the times of a timed specification
            .def(
                "check_points",
                [](const Specification &spec, const py::object &points,
                   const std::vector<double> &times) {
                    return spec.check_points(matrix_of(points, "the points"), times);
                },
                py::arg("points"), py::arg("times") = std::vector<double>(),
                docs::Specification_check_points)
            // projection and equality
            .def("project", &Specification::project, py::arg("dims"), docs::Specification_project)
            .def("isequal", &Specification::isequal, py::arg("other"), py::arg("tol") = py::none(),
                 docs::Specification_isequal)
            // == and != compare up to the default tolerance
            .def("__eq__",
                 [](const Specification &a, const Specification &b) { return a.isequal(b); })
            .def("__ne__",
                 [](const Specification &a, const Specification &b) { return !a.isequal(b); })
            .def_property_readonly(
                "set", [](const Specification &spec) { return object_of(spec.set()); },
                docs::Specification_set)
            .def(
                "check", [](const Specification &spec, const ContSet &S) { return spec.check(S); },
                py::arg("S"), docs::Specification_check)
            .def(
                "check",
                [](const Specification &spec, const std::vector<Zonotope> &sets) {
                    // whether every set of a list satisfies the specification
                    return spec.check(sets);
                },
                py::arg("sets"), docs::Specification_check)
            // the first set that violates it
            .def(
                "first_violation",
                [](const Specification &spec, const std::vector<Zonotope> &sets) {
                    return spec.first_violation(sets);
                },
                py::arg("sets"), docs::Specification_first_violation);

    // the operations on lists of specifications
    specification.def_static("add", &cora::specification::add, py::arg("specs1"), py::arg("specs2"),
                             docs::add);
    specification.def_static("split_logic", &split_logic, py::arg("specs"), docs::split_logic);
    specification.def_static("is_empty", &is_empty, py::arg("specs"), docs::is_empty);
    specification.def_static(
        "isequal_lists",
        [](const std::vector<Specification> &a, const std::vector<Specification> &b, Tol tol) {
            return isequal(a, b, tol);
        },
        py::arg("specs1"), py::arg("specs2"), py::arg("tol") = py::none(),
        "Whether two lists hold the same specifications in any order");
    // the inverse and the robustness
    specification.def_static("inverse", &inverse, py::arg("specs"), docs::inverse);
    specification.def_static(
        "robustness",
        [](const std::vector<Specification> &specs, const py::object &points,
           const std::optional<std::vector<double>> &times) -> py::object {
            const Tensor P = matrix_of(points, "the points");
            if (times) {
                return py::float_(robustness(specs, P, *times));
            }
            return values(robustness(specs, P));
        },
        py::arg("specs"), py::arg("points"), py::arg("times") = py::none(), docs::robustness_2);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
