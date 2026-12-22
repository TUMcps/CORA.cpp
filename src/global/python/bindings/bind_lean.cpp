// bind_lean - the Python binding of lean
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using LI = lean::Interval;
using LZ = lean::Zonotope;
using LT = lean::Tensor;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The `tensor` of the operators.
auto aux_tensor(const py::handle &x) {
    const Tensor t = point_of(x, "x");
    return LT::from(t.ndim() == 1 ? t.expand_dims(-1) : t);
}

/// Tensor `gather` for Python.
auto aux_tensor_gather(const LT &T) {
    const Tensor g = T.gather();
    return values(g.shape().back() == 1 ? g.squeeze(-1) : g);
}

/// Tensor `round_to` for Python.
auto aux_tensor_round_to(const LT &T, const std::string &dtype, const std::string &mode) {
    auto [value, error] = T.round_to(dtype, mode);
    return std::make_pair(value, error);
}

/// Interval `from_arrays` for Python.
auto aux_interval_from_arrays(const py::object &inf, const py::object &sup) {
    return LI::from(host_tensor(inf, true), host_tensor(sup, true));
}

/// Interval `gather` for Python.
auto aux_interval_gather(const LI &I) {
    // CORA's columns (n, 1) are an interval (n), other bounds an interval matrix
    return I.gather().first.size(-1) <= 1 ? I.gather_box() : I.gather_matrix();
}

/// A Zonotope from Python arguments.
auto aux_zonotope_from_arrays(const Array &c, const Array &G) {
    return LZ(host_tensor(c, true), host_tensor(G, true));
}

/// The Python function `evaluate_network`.
auto aux_evaluate_network(const py::object &layers, const LZ &Z, const std::string &poly_method) {
    const py::list items(layers); // any sequence of tuples
    std::vector<lean::NnLayer> out;
    out.reserve(items.size());
    for (const py::handle &item : items) {
        const py::tuple layer = py::cast<py::tuple>(item);
        const std::string kind = py::cast<std::string>(layer[0]);
        // the layer of the name, with its weights or its slope
        if (kind == "linear") {
            out.push_back(
                lean::NnLayer::linear(tensor_of(layer[1], "W"), tensor_of(layer[2], "b")));
        } else if (kind == "relu") {
            out.push_back(lean::NnLayer::relu());
        } else if (kind == "leakyRelu") {
            out.push_back(lean::NnLayer::leaky_relu(py::cast<double>(layer[1])));
        } else if (kind == "sigmoid") {
            out.push_back(lean::NnLayer::sigmoid());
        } else if (kind == "tanh") {
            out.push_back(lean::NnLayer::tanh());
        } else {
            CORA_FAIL(Error::wrong_value, "unknown layer " + kind);
        }
    }
    // nnLayer.evaluateZonotope per layer at the poly_method
    return lean::evaluate_network(out, Z, poly_method);
}

/// LinearSys `reach` for Python.
auto aux_linear_sys_reach(const lean::LinearSys &sys, const lean::Zonotope &initial_set,
                          double t_final, const py::kwargs &kwargs) {
    py::dict rest;
    for (const auto &item : kwargs) {
        rest[item.first] = item.second;
    }
    alg::Standard standard;
    standard.zonotope_order = 10;
    const alg::Standard a = fill(standard, rest);
    refuse_leftovers(rest, field_names<alg::Standard>());
    return sys.reach(initial_set, t_final, a);
}

/// The Python function `fourier_motzkin_bounds`.
auto aux_fourier_motzkin_bounds(const py::object &C, const py::object &d, int64_t k) {
    return lean::fourier_motzkin_bounds(aux_tensor(C), aux_tensor(d), k);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The oracle of CORALean as `cora.lean`: the same names as cora::lean; vectors are 1-D arrays.
void bind_lean(py::module_ &top) {
    // Dtype ---------------------------------------------------------------------------------------

    using DType = PyScope<lean::DTypeScope, std::string>;
    py::module_ m = top.def_submodule("lean", docs::lean);
    bind_scope<lean::DTypeScope, std::string>(m, "_DTypeScope", "A dtype in a with block");
    m.def(
        "dtype", [](const std::string &dtype) { return new DType{dtype, std::nullopt}; },
        py::arg("dtype"), docs::dtype);
    m.def("set_default_dtype", &lean::set_default_dtype, py::arg("dtype"), docs::set_default_dtype);
    m.def("current_dtype", &lean::dtype, "This thread's dtype");
    m.def("serves", &lean::serves, py::arg("op"), docs::serves);

    using namespace pybind11::literals;


    // Tensor --------------------------------------------------------------------------------------

    py::class_<LT>(m, "Tensor", "A matrix of exact values in a dtype")
        .def(py::init(&aux_tensor), py::arg("x"),
             "Exact, or an error if a value is not representable")
        .def_static(
            "from_array", [](const py::object &x) { return LT::from(host_tensor(x, true)); },
            py::arg("x"), "Exact, or an error if a value is not representable in the dtype")
        .def("gather", &aux_tensor_gather,
             "The values as an array (a vector if one column); an error if one is not a double")
        .def("round_to", &aux_tensor_round_to, py::arg("dtype"), py::arg("mode") = "nearest",
             "(value, error): the rounded values and an interval enclosing x - value")
        .def_property_readonly("dtype", &LT::dtype, "The dtype of the values");
    py::implicitly_convertible<py::array, LT>();
    py::implicitly_convertible<py::list, LT>();


    // Certified -----------------------------------------------------------------------------------

    py::class_<lean::Certified>(m, "Certified", docs::lean_Certified)
        .def_readonly("value", &lean::Certified::value, docs::lean_Certified_value)
        .def_readonly("proved", &lean::Certified::proved, docs::lean_Certified_proved);


    // Vertices ------------------------------------------------------------------------------------

    py::class_<lean::Vertices>(m, "Vertices", docs::lean_Vertices)
        .def_readonly("V", &lean::Vertices::V, docs::lean_Vertices_V)
        .def_readonly("E", &lean::Vertices::E, docs::lean_Vertices_E);


    // Interval ------------------------------------------------------------------------------------

    py::class_<LI>(m, "Interval", "An interval of lean values and the oracle's operations on it")
        .def(py::init<LT, LT>(), "inf"_a, "sup"_a)
        .def(py::init<const cora::sets::Interval &>(), "I"_a,
             "The exact interval of a cora.sets.Interval")
        .def_static("from_arrays", &aux_interval_from_arrays, "inf"_a, "sup"_a,
                    "CORALean's interval.from_arrays, run by the oracle")
        .def("gather", &aux_interval_gather,
             "A cora.sets.Interval; an error if a bound is not a double")
        .def_property_readonly("inf", &LI::inf, "The lower bounds, exact lean values")
        .def_property_readonly("sup", &LI::sup, "The upper bounds, exact lean values")
        .def_static("empty", &LI::empty, "n"_a, "CORALean's interval.empty, run by the oracle")
        .def_static("origin", &LI::origin, "n"_a, "CORALean's interval.origin, run by the oracle")
        .def_static("unbounded", &LI::unbounded, "n"_a,
                    "CORALean's interval.unbounded, run by the oracle")
        .def_static("enclose_points", &LI::enclose_points, "points"_a,
                    "CORALean's interval.enclose_points, run by the oracle")
        .def_static("interval_matrix", &LI::interval_matrix, "c"_a, "r"_a,
                    "CORALean's interval.interval_matrix, run by the oracle")
        .def("abs", &LI::abs, "CORALean's interval.abs, run by the oracle")
        .def("uminus", &LI::uminus, "CORALean's interval.uminus, run by the oracle")
        .def("uplus", &LI::uplus, "CORALean's interval.uplus, run by the oracle")
        .def("sign", &LI::sign, "CORALean's interval.sign, run by the oracle")
        .def("round", &LI::round, "CORALean's interval.round, run by the oracle")
        .def("sqrt", &LI::sqrt, "p"_a = 20, "CORALean's interval.sqrt, run by the oracle")
        .def("exp", &LI::exp, "p"_a = 20, "CORALean's interval.exp, run by the oracle")
        .def("sin", &LI::sin, "p"_a = 20, "CORALean's interval.sin, run by the oracle")
        .def("cos", &LI::cos, "p"_a = 20, "CORALean's interval.cos, run by the oracle")
        .def("tan", &LI::tan, "p"_a = 20, "CORALean's interval.tan, run by the oracle")
        .def("sinh", &LI::sinh, "p"_a = 20, "CORALean's interval.sinh, run by the oracle")
        .def("cosh", &LI::cosh, "p"_a = 20, "CORALean's interval.cosh, run by the oracle")
        .def("tanh", &LI::tanh, "p"_a = 20, "CORALean's interval.tanh, run by the oracle")
        .def("log", &LI::log, "p"_a = 20, "k"_a = 20, "CORALean's interval.log, run by the oracle")
        .def("asin", &LI::asin, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.asin, run by the oracle")
        .def("acos", &LI::acos, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.acos, run by the oracle")
        .def("atan", &LI::atan, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.atan, run by the oracle")
        .def("asinh", &LI::asinh, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.asinh, run by the oracle")
        .def("acosh", &LI::acosh, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.acosh, run by the oracle")
        .def("atanh", &LI::atanh, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.atanh, run by the oracle")
        .def("atan2", &LI::atan2, "I2"_a, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.atan2, run by the oracle")
        .def("enlarge", &LI::enlarge, "factor"_a, "CORALean's interval.enlarge, run by the oracle")
        .def("power", &LI::power, "exponent"_a, "CORALean's interval.power, run by the oracle")
        .def("rdivide", &LI::rdivide, "I2"_a, "CORALean's interval.rdivide, run by the oracle")
        .def("mrdivide", &LI::mrdivide, "d"_a, "CORALean's interval.mrdivide, run by the oracle")
        .def("plus", &LI::plus, "I2"_a, "CORALean's interval.plus, run by the oracle")
        .def("minus", &LI::minus, "I2"_a, "CORALean's interval.minus, run by the oracle")
        .def("times", &LI::times, "I2"_a, "CORALean's interval.times, run by the oracle")
        .def("unite", &LI::unite, "I2"_a, "CORALean's interval.unite, run by the oracle")
        .def("convex_hull", &LI::convex_hull, "I2"_a,
             "CORALean's interval.convex_hull, run by the oracle")
        .def("mink_diff", py::overload_cast<const LI &>(&LI::mink_diff, py::const_), "I2"_a,
             "CORALean's interval.mink_diff, run by the oracle")
        .def("mink_diff", py::overload_cast<const LZ &>(&LI::mink_diff, py::const_), "Z"_a,
             "CORALean's interval.mink_diff, run by the oracle")
        .def("min", &LI::min, "I2"_a, "CORALean's interval.min, run by the oracle")
        .def("max", &LI::max, "I2"_a, "CORALean's interval.max, run by the oracle")
        .def("intersect", &LI::intersect, "I2"_a,
             "CORALean's interval.intersect, run by the oracle")
        .def("enclose", &LI::enclose, "I2"_a, "CORALean's interval.enclose, run by the oracle")
        .def("cart_prod", &LI::cart_prod, "I2"_a,
             "CORALean's interval.cart_prod, run by the oracle")
        .def("linear_map", py::overload_cast<const LT &>(&LI::linear_map, py::const_), "M"_a,
             "CORALean's interval.linear_map, run by the oracle")
        .def("linear_map", py::overload_cast<const LI &>(&LI::linear_map, py::const_), "M"_a,
             "CORALean's interval.linear_map, run by the oracle")
        .def("quad_map", &LI::quad_map, "Q"_a, "CORALean's interval.quad_map, run by the oracle")
        .def("le", &LI::le, "I2"_a, "tol"_a = 0.0, "CORALean's interval.le, run by the oracle")
        .def("lt", &LI::lt, "I2"_a, "tol"_a = 0.0, "CORALean's interval.lt, run by the oracle")
        .def("isequal", &LI::isequal, "I2"_a, "tol"_a = 0.0,
             "CORALean's interval.isequal, run by the oracle")
        .def("is_full_dim", &LI::is_full_dim, "tol"_a = 0.0,
             "CORALean's interval.is_full_dim, run by the oracle")
        .def("is_bounded", &LI::is_bounded, "tol"_a = 0.0,
             "CORALean's interval.is_bounded, run by the oracle")
        .def("representsa", &LI::representsa, "type"_a, "tol"_a = 0.0,
             "CORALean's interval.representsa, run by the oracle")
        .def("contains", py::overload_cast<const LI &, double>(&LI::contains, py::const_), "I2"_a,
             "tol"_a = 0.0, "CORALean's interval.contains, run by the oracle")
        .def("contains", py::overload_cast<const LZ &, double>(&LI::contains, py::const_), "Z"_a,
             "tol"_a = 0.0, "CORALean's interval.contains, run by the oracle")
        .def("is_intersecting",
             py::overload_cast<const LI &, double>(&LI::is_intersecting, py::const_), "I2"_a,
             "tol"_a = 0.0, "CORALean's interval.is_intersecting, run by the oracle")
        .def("is_intersecting",
             py::overload_cast<const LZ &, double>(&LI::is_intersecting, py::const_), "Z"_a,
             "tol"_a = 0.0, "CORALean's interval.is_intersecting, run by the oracle")
        .def("center", &LI::center, "CORALean's interval.center, run by the oracle")
        .def("rad", &LI::rad, "CORALean's interval.rad, run by the oracle")
        .def("infimum", &LI::infimum, "CORALean's interval.infimum, run by the oracle")
        .def("supremum", &LI::supremum, "CORALean's interval.supremum, run by the oracle")
        .def("radius", &LI::radius, "type"_a = 2, "mode"_a = "ub",
             "CORALean's interval.radius, run by the oracle")
        .def("norm", &LI::norm, "type"_a = 2, "mode"_a = "ub",
             "CORALean's interval.norm, run by the oracle")
        .def("volume", &LI::volume, "CORALean's interval.volume, run by the oracle")
        .def("support_function", &LI::support_function, "dir"_a, "type"_a = "upper",
             "CORALean's interval.support_function, run by the oracle")
        .def("project", &LI::project, "dims"_a, "CORALean's interval.project, run by the oracle")
        .def("lift", &LI::lift, "N"_a, "dims"_a, "CORALean's interval.lift, run by the oracle")
        .def("project_high_dim", &LI::project_high_dim, "N"_a, "dims"_a,
             "CORALean's interval.project_high_dim, run by the oracle")
        .def("split", &LI::split, "dim"_a, "CORALean's interval.split, run by the oracle")
        .def("partition", &LI::partition, "splits"_a, "ind"_a,
             "CORALean's interval.partition, run by the oracle")
        .def("dirac", &LI::dirac, "n"_a, "CORALean's interval.dirac, run by the oracle")
        .def("boundary_point", &LI::boundary_point, "dir"_a, "start"_a,
             "CORALean's interval.boundary_point, run by the oracle")
        .def("transpose", &LI::transpose, "CORALean's interval.transpose, run by the oracle")
        .def("ctranspose", &LI::ctranspose, "CORALean's interval.ctranspose, run by the oracle")
        .def("prod", &LI::prod, "CORALean's interval.prod, run by the oracle")
        .def("diag", &LI::diag, "CORALean's interval.diag, run by the oracle")
        .def("kron", &LI::kron, "I2"_a, "CORALean's interval.kron, run by the oracle")
        .def("horzcat", &LI::horzcat, "I2"_a, "CORALean's interval.horzcat, run by the oracle")
        .def("vertcat", &LI::vertcat, "I2"_a, "CORALean's interval.vertcat, run by the oracle")
        .def("sum", &LI::sum, "dim"_a, "CORALean's interval.sum, run by the oracle")
        .def("cat", &LI::cat, "I2"_a, "dim"_a, "CORALean's interval.cat, run by the oracle")
        .def("mpower", &LI::mpower, "exponent"_a, "CORALean's interval.mpower, run by the oracle")
        .def("tril", &LI::tril, "K"_a = 0, "CORALean's interval.tril, run by the oracle")
        .def("triu", &LI::triu, "K"_a = 0, "CORALean's interval.triu, run by the oracle")
        .def("reduce", &LI::reduce, "order"_a, "method"_a = "girard",
             "CORALean's interval.reduce, run by the oracle")
        .def("zonotope", &LI::zonotope, "CORALean's interval.zonotope, run by the oracle")
        .def("vertices", &LI::vertices, "CORALean's interval.vertices, run by the oracle");

    using LM = lean::IntervalMatrix;


    // MatrixVertices ------------------------------------------------------------------------------

    py::class_<lean::MatrixVertices>(m, "MatrixVertices", docs::lean_MatrixVertices)
        .def_readonly("V", &lean::MatrixVertices::V, docs::lean_MatrixVertices_V)
        .def_readonly("E", &lean::MatrixVertices::E, docs::lean_MatrixVertices_E);


    // IntervalMatrix ------------------------------------------------------------------------------

    py::class_<LM>(m, "IntervalMatrix",
                   "An interval matrix of lean values and the oracle's operations")
        .def(py::init<LI>(), "bounds"_a)
        .def_property_readonly("interval", &LM::interval,
                               "CORALean's intervalMatrix.interval, run by the oracle")
        .def("abs", &LM::abs, "CORALean's intervalMatrix.abs, run by the oracle")
        .def("infimum", &LM::infimum, "CORALean's intervalMatrix.infimum, run by the oracle")
        .def("supremum", &LM::supremum, "CORALean's intervalMatrix.supremum, run by the oracle")
        .def("rad", &LM::rad, "CORALean's intervalMatrix.rad, run by the oracle")
        .def("plus", &LM::plus, "B"_a, "CORALean's intervalMatrix.plus, run by the oracle")
        .def("representsa", &LM::representsa, "type"_a, "tol"_a = 0.0,
             "CORALean's intervalMatrix.representsa, run by the oracle")
        .def("vertices", &LM::vertices, "CORALean's intervalMatrix.vertices, run by the oracle")
        .def("volume", &LM::volume, "CORALean's intervalMatrix.volume, run by the oracle")
        .def("powers", &LM::powers, "P"_a, "k"_a,
             "CORALean's intervalMatrix.powers, run by the oracle")
        .def("center", &LM::center, "CORALean's intervalMatrix.center, run by the oracle")
        .def("contains", &LM::contains, "M"_a, "tol"_a = 0.0,
             "CORALean's intervalMatrix.contains, run by the oracle")
        .def("exact_square", &LM::exact_square,
             "CORALean's intervalMatrix.exact_square, run by the oracle")
        .def("dependent_terms", &LM::dependent_terms, "r"_a,
             "CORALean's intervalMatrix.dependent_terms, run by the oracle")
        .def("matrix_power", &LM::matrix_power, "exponent"_a,
             "CORALean's intervalMatrix.matrix_power, run by the oracle")
        .def("matmul", &LM::matmul, "B"_a, "CORALean's intervalMatrix.matmul, run by the oracle")
        .def("infinity_norm", &LM::infinity_norm,
             "CORALean's intervalMatrix.infinity_norm, run by the oracle")
        .def("norm", &LM::norm, "type"_a, "steps"_a = 20,
             "CORALean's intervalMatrix.norm, run by the oracle");

    using LE = lean::EmptySet;


    // EmptySet ------------------------------------------------------------------------------------

    py::class_<LE>(m, "EmptySet", "The empty set of n dimensions and the oracle's operations on it")
        .def(py::init<int64_t>(), "n"_a)
        .def_property_readonly("dim", &LE::dim, "The number of dimensions n")
        .def_static("empty", &LE::empty, "n"_a, "CORALean's emptyset.empty, run by the oracle")
        .def("intersect", &LE::intersect, "S"_a, "CORALean's emptyset.intersect, run by the oracle")
        .def("plus", &LE::plus, "S"_a, "CORALean's emptyset.plus, run by the oracle")
        .def("convex_hull", py::overload_cast<const LI &>(&LE::convex_hull, py::const_), "I"_a,
             "CORALean's emptyset.convex_hull, run by the oracle")
        .def("convex_hull", py::overload_cast<const LZ &>(&LE::convex_hull, py::const_), "Z"_a,
             "CORALean's emptyset.convex_hull, run by the oracle")
        .def("contains", &LE::contains, "S"_a, "tol"_a = 0.0,
             "CORALean's emptyset.contains, run by the oracle")
        .def("is_intersecting", &LE::is_intersecting, "S"_a, "tol"_a = 0.0,
             "CORALean's emptyset.is_intersecting, run by the oracle")
        .def("isequal", &LE::isequal, "S"_a, "tol"_a = 0.0,
             "CORALean's emptyset.isequal, run by the oracle")
        .def("is_bounded", &LE::is_bounded, "tol"_a = 0.0,
             "CORALean's emptyset.is_bounded, run by the oracle")
        .def("is_full_dim", &LE::is_full_dim, "tol"_a = 0.0,
             "CORALean's emptyset.is_full_dim, run by the oracle")
        .def("center", &LE::center, "The center: None, the set has no point")
        .def("interval", &LE::interval, "CORALean's emptyset.interval, run by the oracle")
        .def("vertices", &LE::vertices, "CORALean's emptyset.vertices, run by the oracle")
        .def("lift", &LE::lift, "N"_a, "dims"_a, "CORALean's emptyset.lift, run by the oracle")
        .def("project", &LE::project, "dims"_a, "CORALean's emptyset.project, run by the oracle")
        .def("project_high_dim", &LE::project_high_dim, "N"_a, "proj"_a,
             "CORALean's emptyset.project_high_dim, run by the oracle")
        .def("radius", &LE::radius, "CORALean's emptyset.radius, run by the oracle")
        .def("volume", &LE::volume, "CORALean's emptyset.volume, run by the oracle")
        .def("complement", &LE::complement, "CORALean's emptyset.complement, run by the oracle");


    // Zonotope ------------------------------------------------------------------------------------

    py::class_<LZ>(m, "Zonotope",
                   "A nominal zonotope plus an error interval, and the oracle's operations")
        .def(py::init(&aux_zonotope_from_arrays), "center"_a, "generators"_a,
             "An exact zonotope in the current dtype")
        .def(py::init<const Zonotope &>(), "Z"_a, "The exact zonotope of a cora.sets.Zonotope")
        .def("nominal", &LZ::nominal, "c and G with an empty error interval")
        .def("error", &LZ::error, "The error interval")
        .def_property_readonly("center", &LZ::center, "The nominal center, exact lean values")
        .def_property_readonly("generators", &LZ::generators,
                               "The nominal generators, exact lean values")
        .def("enclosure", &LZ::enclosure, "nominal and error as one zonotope")
        .def("round_to", &LZ::round_to, "dtype"_a, "mode"_a = "nearest",
             "CORALean's zonotope.round_to, run by the oracle")
        .def("linear_map", py::overload_cast<const LT &>(&LZ::linear_map, py::const_), "M"_a,
             "CORALean's zonotope.linear_map, run by the oracle")
        .def("linear_map", py::overload_cast<const LI &>(&LZ::linear_map, py::const_), "M"_a,
             "CORALean's zonotope.linear_map, run by the oracle")
        .def("plus", py::overload_cast<const LZ &>(&LZ::plus, py::const_), "Z2"_a,
             "CORALean's zonotope.plus, run by the oracle")
        .def("plus", py::overload_cast<const LI &>(&LZ::plus, py::const_), "I"_a,
             "CORALean's zonotope.plus, run by the oracle")
        .def("linear_combination", &LZ::linear_combination, "Z2"_a,
             "CORALean's zonotope.linear_combination, run by the oracle")
        .def("exact_plus", &LZ::exact_plus, "Z2"_a, "k"_a,
             "CORALean's zonotope.exact_plus, run by the oracle")
        .def("reduce", &LZ::reduce, "order"_a, "method"_a = "girard",
             "CORALean's zonotope.reduce, run by the oracle")
        .def("abs", &LZ::abs, "CORALean's zonotope.abs, run by the oracle")
        .def("intersect", &LZ::intersect, "Z2"_a,
             "CORALean's zonotope.intersect, run by the oracle")
        .def("convex_hull", &LZ::convex_hull, "Z2"_a,
             "CORALean's zonotope.convex_hull, run by the oracle")
        .def("enclose", &LZ::enclose, "Z2"_a, "CORALean's zonotope.enclose, run by the oracle")
        .def("cart_prod", &LZ::cart_prod, "Z2"_a,
             "CORALean's zonotope.cart_prod, run by the oracle")
        .def("compact", &LZ::compact, "method"_a = "zeros", "tol"_a = 0.0,
             "CORALean's zonotope.compact, run by the oracle")
        .def("intersect_strip", &LZ::intersect_strip, "C"_a, "phi"_a, "y"_a, "Lambda"_a,
             "CORALean's zonotope.intersect_strip, run by the oracle")
        .def("quad_map", &LZ::quad_map, "Q"_a, "CORALean's zonotope.quad_map, run by the oracle")
        .def("cub_map", &LZ::cub_map, "T"_a, "CORALean's zonotope.cub_map, run by the oracle")
        .def_static("enclose_many", &LZ::enclose_many, "Zs"_a, "direction"_a, "p"_a = 20,
                    "CORALean's zonotope.enclose_many, run by the oracle")
        .def_static("enclose_points", &LZ::enclose_points, "points"_a, "U"_a,
                    "method"_a = "stursberg",
                    "CORALean's zonotope.enclose_points, run by the oracle")
        .def_static("filter_out", &LZ::filter_out, "Zs"_a,
                    "CORALean's zonotope.filter_out, run by the oracle")
        .def_static("origin", &LZ::origin, "n"_a, "CORALean's zonotope.origin, run by the oracle")
        .def("project", &LZ::project, "dims"_a, "CORALean's zonotope.project, run by the oracle")
        .def("lift", &LZ::lift, "N"_a, "dims"_a, "CORALean's zonotope.lift, run by the oracle")
        .def("project_high_dim", &LZ::project_high_dim, "N"_a, "dims"_a,
             "CORALean's zonotope.project_high_dim, run by the oracle")
        .def("rotate", &LZ::rotate, "p"_a, "i"_a, "j"_a, "angle"_a,
             "CORALean's zonotope.rotate, run by the oracle")
        .def("split", &LZ::split, "gen"_a, "CORALean's zonotope.split, run by the oracle")
        .def("split_first_gen", &LZ::split_first_gen,
             "CORALean's zonotope.split_first_gen, run by the oracle")
        .def("split_longest_gen", &LZ::split_longest_gen,
             "CORALean's zonotope.split_longest_gen, run by the oracle")
        .def("constr_sat", &LZ::constr_sat, "C"_a, "d"_a,
             "CORALean's zonotope.constr_sat, run by the oracle")
        .def("is_bounded", &LZ::is_bounded, "tol"_a = 0.0,
             "CORALean's zonotope.is_bounded, run by the oracle")
        .def("is_full_dim", &LZ::is_full_dim, "tol"_a = 0.0,
             "CORALean's zonotope.is_full_dim, run by the oracle")
        .def("isequal", &LZ::isequal, "Z2"_a, "tol"_a = 0.0,
             "CORALean's zonotope.isequal, run by the oracle")
        .def("representsa", &LZ::representsa, "type"_a, "tol"_a = 0.0,
             "CORALean's zonotope.representsa, run by the oracle")
        .def("contains", &LZ::contains, "Z2"_a, "tol"_a = 0.0,
             "CORALean's zonotope.contains, run by the oracle")
        .def("is_intersecting", &LZ::is_intersecting, "Z2"_a, "tol"_a = 0.0,
             "CORALean's zonotope.is_intersecting, run by the oracle")
        .def("norm", &LZ::norm, "type"_a = 2, "mode"_a = "ub",
             "CORALean's zonotope.norm, run by the oracle")
        .def("support_function", &LZ::support_function, "dir"_a, "type"_a = "upper",
             "CORALean's zonotope.support_function, run by the oracle")
        .def("radius", &LZ::radius, "k"_a = 20, "CORALean's zonotope.radius, run by the oracle")
        .def("minnorm", &LZ::minnorm, "p"_a = 20, "CORALean's zonotope.minnorm, run by the oracle")
        .def("generator_length", &LZ::generator_length, "k"_a = 20,
             "CORALean's zonotope.generator_length, run by the oracle")
        .def("dominant_directions", py::overload_cast<>(&LZ::dominant_directions, py::const_),
             "CORALean's zonotope.dominant_directions, run by the oracle")
        .def("dominant_directions",
             py::overload_cast<int, int>(&LZ::dominant_directions, py::const_), "filter_length1"_a,
             "filter_length2"_a, "CORALean's zonotope.dominant_directions, run by the oracle")
        .def("vertices", &LZ::vertices, "CORALean's zonotope.vertices, run by the oracle")
        .def("interval", &LZ::interval, "CORALean's zonotope.interval, run by the oracle")
        .def(
            "gather", [](const LZ &Z) { return Z.gather(); },
            "(cora.sets.Zonotope, cora.sets.Interval): the nominal part and the error, exactly");


    // Networks ------------------------------------------------------------------------------------

    m.def("evaluate_network", &aux_evaluate_network, "layers"_a, "Z"_a, "poly_method"_a = "singh",
          docs::evaluate_network);


    // Fullspace -----------------------------------------------------------------------------------

    py::class_<lean::Fullspace>(m, "Fullspace", docs::lean_Fullspace)
        .def(py::init<int64_t>(), "n"_a)
        .def(py::init<const cora::sets::Fullspace &>(), "F"_a,
             docs::lean_Fullspace_Fullspace_Fullspace)
        .def_property_readonly("dim", &lean::Fullspace::dim, docs::lean_Fullspace_dim)
        .def_static("inf", &lean::Fullspace::inf, "n"_a, docs::lean_Fullspace_inf)
        .def("box", &lean::Fullspace::box, docs::lean_Fullspace_box)
        .def("interval", &lean::Fullspace::interval, docs::lean_Fullspace_interval)
        .def("intersect",
             py::overload_cast<const lean::Fullspace &>(&lean::Fullspace::intersect, py::const_),
             "F2"_a, "CORALean's fullspace.intersect, run by the oracle",
             docs::lean_Fullspace_intersect_Fullspace)
        .def("intersect",
             py::overload_cast<const lean::Interval &>(&lean::Fullspace::intersect, py::const_),
             "I"_a, docs::lean_Fullspace_intersect_Interval)
        .def("plus", &lean::Fullspace::plus, "F2"_a, docs::lean_Fullspace_plus)
        .def("convex_hull", &lean::Fullspace::convex_hull, "F2"_a, docs::lean_Fullspace_convex_hull)
        .def("contains", &lean::Fullspace::contains, "I"_a, docs::lean_Fullspace_contains)
        .def("is_intersecting", &lean::Fullspace::is_intersecting, "I"_a,
             docs::lean_Fullspace_is_intersecting)
        .def("isequal", &lean::Fullspace::isequal, "F2"_a, "tol"_a = 0.0,
             docs::lean_Fullspace_isequal)
        .def("is_bounded", &lean::Fullspace::is_bounded, docs::lean_Fullspace_is_bounded)
        .def("is_full_dim", &lean::Fullspace::is_full_dim, docs::lean_Fullspace_is_full_dim)
        .def("center", &lean::Fullspace::center, docs::lean_Fullspace_center)
        .def_static("enclose_points", &lean::Fullspace::enclose_points, "points"_a,
                    docs::lean_Fullspace_enclose_points)
        .def("lift", &lean::Fullspace::lift, "N"_a, "dims"_a, docs::lean_Fullspace_lift)
        .def("project", &lean::Fullspace::project, "dims"_a, docs::lean_Fullspace_project)
        .def("project_high_dim", &lean::Fullspace::project_high_dim, "N"_a, "proj"_a,
             docs::lean_Fullspace_project_high_dim)
        .def("radius", &lean::Fullspace::radius, docs::lean_Fullspace_radius)
        .def("volume", &lean::Fullspace::volume, docs::lean_Fullspace_volume)
        .def("complement", &lean::Fullspace::complement, docs::lean_Fullspace_complement);


    // ReachSet ------------------------------------------------------------------------------------

    py::class_<lean::ReachSet>(m, "ReachSet", docs::lean_ReachSet)
        .def_readonly("time_interval", &lean::ReachSet::time_interval,
                      docs::lean_ReachSet_time_interval)
        .def_readonly("time_point", &lean::ReachSet::time_point, docs::lean_ReachSet_time_point);


    // LinearSys -----------------------------------------------------------------------------------

    py::class_<lean::LinearSys>(m, "LinearSys", docs::lean_LinearSys)
        .def(py::init([](const Array &A) { return lean::LinearSys(host_tensor(A, true)); }),
             py::arg("A"))
        .def("reach", &aux_linear_sys_reach, py::arg("initial_set"), py::arg("t_final"),
             docs::lean_LinearSys_reach_Zonotope_double_Standard);


    // Bounds --------------------------------------------------------------------------------------

    m.def("fourier_motzkin_bounds", &aux_fourier_motzkin_bounds, "C"_a, "d"_a, "k"_a,
          docs::fourier_motzkin_bounds);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
