// bind_lean - the Python binding of lean
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

/// The oracle of CORALean as `cora.lean`: the same names as cora::lean; vectors are 1-D arrays.
void bind_lean(py::module_ &top) {
    using DType = PyScope<lean::DTypeScope, std::string>;
    py::module_ m =
        top.def_submodule("lean", "Sound float sets computed by CORALean (needs CORACPP_ORACLE)");
    bind_scope<lean::DTypeScope, std::string>(m, "_DTypeScope", "A dtype in a with block");
    m.def(
        "dtype", [](const std::string &spec) { return new DType{spec, std::nullopt}; },
        py::arg("spec"),
        "with cora.lean.dtype('ieee:binary32'): new lean objects in that dtype in the block; "
        "'binary64', 'ieee:<format>', 'dyadic:<p>', 'fixedpoint:<f>', 'float', 'nearest'");
    m.def("set_default_dtype", &lean::set_default_dtype, py::arg("spec"),
          "The dtype of threads without a cora.lean.dtype block");
    m.def("current_dtype", &lean::dtype, "This thread's dtype");
    m.def("serves", &lean::serves, py::arg("op"),
          "Whether the running oracle serves the op, e.g. 'zonotope.enlarge' (an older one does "
          "not)");

    using namespace pybind11::literals;
    using LI = lean::Interval;
    using LZ = lean::Zonotope;
    using LT = lean::Tensor;
    // an array converts to a lean tensor in the current dtype, a vector as CORA's column
    const auto tensor = [](const py::handle &x) {
        const Tensor t = point_of(x, "x");
        return LT::from(t.ndim() == 1 ? t.expand_dims(-1) : t);
    };

    // an array (or list) is a lean tensor wherever an operation takes one, in the current dtype
    py::class_<LT>(m, "Tensor", "A matrix of exact values in a dtype")
        .def(py::init(tensor), py::arg("x"), "Exact, or an error if a value is not representable")
        .def_static(
            "from_array", [](const py::object &x) { return LT::from(host_tensor(x, true)); },
            py::arg("x"), "Exact, or an error if a value is not representable in the dtype")
        // back to an array: a single column is a vector
        .def(
            "gather",
            [](const LT &T) {
                const Tensor g = T.gather();
                return values(g.shape().back() == 1 ? g.squeeze(-1) : g);
            },
            "The values as an array (a vector if one column); an error if one is not a double")
        .def(
            "round_to",
            [](const LT &T, const std::string &dtype, const std::string &mode) {
                auto [value, error] = T.round_to(dtype, mode);
                return std::make_pair(value, error);
            },
            py::arg("dtype"), py::arg("mode") = "nearest",
            "(value, error): the rounded values and an interval enclosing x - value")
        .def_property_readonly("dtype", &LT::dtype, "The dtype of the values");
    py::implicitly_convertible<py::array, LT>();
    py::implicitly_convertible<py::list, LT>();

    // an answer of the oracle with its proof flag
    py::class_<lean::Certified>(m, "Certified", "An answer of the oracle, a proof if `proved`")
        .def_readonly("value", &lean::Certified::value,
                      "The answer, as CORA's operation would give it")
        .def_readonly("proved", &lean::Certified::proved,
                      "True if the oracle proved the value; else it found no proof");
    py::class_<lean::Vertices>(m, "Vertices", "The vertices V (columns) and an error box E")
        .def_readonly("V", &lean::Vertices::V, "The vertices as columns")
        .def_readonly("E", &lean::Vertices::E, "The box that encloses the error of the vertices");

    py::class_<LI>(m, "Interval", "A box of lean values and the oracle's operations on it")
        .def(py::init<LT, LT>(), "inf"_a, "sup"_a)
        .def(py::init<const cora::Interval &>(), "I"_a, "The exact box of a cora.Interval")
        .def_static(
            "from_arrays",
            [](const py::object &inf, const py::object &sup) {
                return LI::from(host_tensor(inf, true), host_tensor(sup, true));
            },
            "inf"_a, "sup"_a, "CORALean's interval.from_arrays, run by the oracle")
        .def(
            "gather",
            [](const LI &I) {
                // CORA's columns (n, 1) are a box (n), other bounds an interval matrix
                return I.gather().first.size(-1) <= 1 ? I.gather_box() : I.gather_matrix();
            },
            "A cora.Interval; an error if a bound is not a double")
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
        // elementary functions of the oracle's interval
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
        // inverse hyperbolic functions and atan2 of the oracle's interval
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
        .def("mink_diff", &LI::mink_diff, "I2"_a,
             "CORALean's interval.mink_diff, run by the oracle")
        .def("min", &LI::min, "I2"_a, "CORALean's interval.min, run by the oracle")
        .def("max", &LI::max, "I2"_a, "CORALean's interval.max, run by the oracle")
        .def("intersect", &LI::intersect, "I2"_a,
             "CORALean's interval.intersect, run by the oracle")
        .def("enclose", &LI::enclose, "I2"_a, "CORALean's interval.enclose, run by the oracle")
        // set operations of the oracle's interval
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
        // containment and intersection in the oracle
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
        // projections in the oracle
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
        // triangular parts and reductions
        .def("triu", &LI::triu, "K"_a = 0, "CORALean's interval.triu, run by the oracle")
        .def("reduce", &LI::reduce, "order"_a, "method"_a = "girard",
             "CORALean's interval.reduce, run by the oracle")
        .def("zonotope", &LI::zonotope, "CORALean's interval.zonotope, run by the oracle")
        .def("vertices", &LI::vertices, "CORALean's interval.vertices, run by the oracle");

    using LM = lean::IntervalMatrix;
    py::class_<lean::MatrixVertices>(m, "MatrixVertices",
                                     "The vertex matrices V and an error box E")
        .def_readonly("V", &lean::MatrixVertices::V,
                      "The vertex matrices, one (rows, cols) array each")
        .def_readonly("E", &lean::MatrixVertices::E, "The error box around the vertices");
    py::class_<LM>(m, "IntervalMatrix",
                   "An interval matrix of lean values and the oracle's operations")
        .def(py::init<LI>(), "bounds"_a)
        .def_property_readonly("interval", &LM::interval,
                               "CORALean's intervalMatrix.interval, run by the oracle")
        .def("abs", &LM::abs, "CORALean's intervalMatrix.abs, run by the oracle")
        .def("infimum", &LM::infimum, "CORALean's intervalMatrix.infimum, run by the oracle")
        .def("supremum", &LM::supremum, "CORALean's intervalMatrix.supremum, run by the oracle")
        .def("rad", &LM::rad, "CORALean's intervalMatrix.rad, run by the oracle")
        // the oracle's interval matrix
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
        // norms of the oracle's interval matrix
        .def("norm", &LM::norm, "type"_a, "steps"_a = 20,
             "CORALean's intervalMatrix.norm, run by the oracle");

    using LE = lean::EmptySet;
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
        // predicates of the oracle's empty set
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

    py::class_<LZ>(m, "Zonotope",
                   "A nominal zonotope plus an error box, and the oracle's operations")
        .def(py::init([](const Array &c, const Array &G) {
                 return LZ(host_tensor(c, true), host_tensor(G, true));
             }),
             "center"_a, "generators"_a, "An exact zonotope in the current dtype")
        // the oracle's zonotope
        .def(py::init<const Zonotope &>(), "Z"_a, "The exact zonotope of a cora.Zonotope")
        .def("nominal", &LZ::nominal, "c and G with an empty error box")
        .def("error", &LZ::error, "The error box")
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
        // sums and reductions in the oracle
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
        // enclosures of points and sets in the oracle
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
        // predicates of the oracle's zonotope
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
        // dominant directions in the oracle
        .def("dominant_directions", py::overload_cast<>(&LZ::dominant_directions, py::const_),
             "CORALean's zonotope.dominant_directions, run by the oracle")
        .def("dominant_directions",
             py::overload_cast<int, int>(&LZ::dominant_directions, py::const_), "filter_length1"_a,
             "filter_length2"_a, "CORALean's zonotope.dominant_directions, run by the oracle")
        .def("vertices", &LZ::vertices, "CORALean's zonotope.vertices, run by the oracle")
        .def("interval", &LZ::interval, "CORALean's zonotope.interval, run by the oracle")
        .def(
            "gather", [](const LZ &Z) { return Z.gather(); },
            "(cora.Zonotope, cora.Interval): the nominal part and the error, exactly");
    // the layers ("linear", W, b), ("relu",), ("leakyRelu", a), ("sigmoid",), ("tanh",) in order
    m.def(
        "evaluate_network",
        [](const py::object &layers, const LZ &Z, const std::string &poly_method) {
            const py::list items(layers); // any sequence of tuples
            std::vector<lean::NnLayer> out;
            out.reserve(items.size());
            for (const py::handle &item : items) {
                const py::tuple layer = py::cast<py::tuple>(item);
                const std::string kind = py::cast<std::string>(layer[0]);
                // the layer of the name, with its weights or its slope
                if (kind == "linear")
                    out.push_back(
                        lean::NnLayer::linear(tensor_of(layer[1], "W"), tensor_of(layer[2], "b")));
                else if (kind == "relu")
                    out.push_back(lean::NnLayer::relu());
                else if (kind == "leakyRelu")
                    out.push_back(lean::NnLayer::leaky_relu(py::cast<double>(layer[1])));
                else if (kind == "sigmoid")
                    out.push_back(lean::NnLayer::sigmoid());
                else if (kind == "tanh")
                    out.push_back(lean::NnLayer::tanh());
                else
                    CORA_FAIL(Error::wrong_value, "evaluate_network: unknown layer " + kind);
            }
            // nnLayer.evaluateZonotope per layer at the poly_method
            return lean::evaluate_network(out, Z, poly_method);
        },
        "layers"_a, "Z"_a, "poly_method"_a = "singh",
        "CORALean's neuralNetwork.evaluate on the zonotope (nnLayer.evaluateZonotope per layer)");

    py::class_<lean::Fullspace>(m, "Fullspace", "The whole space R^n and the oracle's operations")
        .def(py::init<int64_t>(), "n"_a)
        .def(py::init<const cora::Fullspace &>(), "F"_a, "The whole space of a cora.Fullspace")
        .def_property_readonly("dim", &lean::Fullspace::dim, "The number of dimensions n")
        .def_static("inf", &lean::Fullspace::inf, "n"_a,
                    "CORALean's fullspace.inf, run by the oracle")
        .def("box", &lean::Fullspace::box, "CORALean's fullspace.box, run by the oracle")
        .def("interval", &lean::Fullspace::interval,
             "CORALean's fullspace.interval, run by the oracle")
        // the oracle's full space
        .def("intersect",
             py::overload_cast<const lean::Fullspace &>(&lean::Fullspace::intersect, py::const_),
             "F2"_a, "CORALean's fullspace.intersect, run by the oracle",
             "CORALean's fullspace.intersect, run by the oracle")
        .def("intersect", py::overload_cast<const LI &>(&lean::Fullspace::intersect, py::const_),
             "I"_a, "CORALean's fullspace.intersect with a box, run by the oracle")
        .def("plus", &lean::Fullspace::plus, "F2"_a, "CORALean's fullspace.plus, run by the oracle")
        .def("convex_hull", &lean::Fullspace::convex_hull, "F2"_a,
             "CORALean's fullspace.convex_hull, run by the oracle")
        .def("contains", &lean::Fullspace::contains, "I"_a,
             "CORALean's fullspace.contains, run by the oracle")
        .def("is_intersecting", &lean::Fullspace::is_intersecting, "I"_a,
             "CORALean's fullspace.is_intersecting, run by the oracle")
        .def("isequal", &lean::Fullspace::isequal, "F2"_a, "tol"_a = 0.0,
             "CORALean's fullspace.isequal, run by the oracle")
        .def("is_bounded", &lean::Fullspace::is_bounded,
             "CORALean's fullspace.is_bounded, run by the oracle")
        .def("is_full_dim", &lean::Fullspace::is_full_dim,
             "CORALean's fullspace.is_full_dim, run by the oracle")
        .def("center", &lean::Fullspace::center, "CORALean's fullspace.center, run by the oracle")
        // enclosures and lifts of the oracle's full space
        .def_static("enclose_points", &lean::Fullspace::enclose_points, "points"_a,
                    "CORALean's fullspace.enclose_points, run by the oracle")
        .def("lift", &lean::Fullspace::lift, "N"_a, "dims"_a,
             "CORALean's fullspace.lift, run by the oracle")
        .def("project", &lean::Fullspace::project, "dims"_a,
             "CORALean's fullspace.project, run by the oracle")
        .def("project_high_dim", &lean::Fullspace::project_high_dim, "N"_a, "proj"_a,
             "CORALean's fullspace.project_high_dim, run by the oracle")
        .def("radius", &lean::Fullspace::radius, "CORALean's fullspace.radius, run by the oracle")
        .def("volume", &lean::Fullspace::volume, "CORALean's fullspace.volume, run by the oracle")
        .def("complement", &lean::Fullspace::complement,
             "CORALean's fullspace.complement, run by the oracle");

    py::class_<lean::ReachSet>(m, "ReachSet", "The reachable sets: lists of lean zonotopes")
        .def_readonly("time_interval", &lean::ReachSet::time_interval,
                      "The zonotopes that enclose the reachable set of each time interval")
        .def_readonly("time_point", &lean::ReachSet::time_point,
                      "The zonotopes that enclose the reachable set at each time point");

    py::class_<lean::LinearSys>(m, "LinearSys", "The linear system x' = A x, reached by CORALean")
        .def(py::init([](const Array &A) { return lean::LinearSys(host_tensor(A, true)); }),
             py::arg("A"))
        // reach in the oracle
        .def(
            "reach",
            [](const lean::LinearSys &sys, const lean::Zonotope &initial_set, double t_final,
               const py::kwargs &kwargs) {
                py::dict rest;
                for (const auto &item : kwargs) rest[item.first] = item.second;
                alg::Standard standard;
                standard.zonotope_order = 10;
                const alg::Standard a = fill(standard, rest);
                refuse_leftovers(rest, field_names<alg::Standard>(), "lean reach");
                return sys.reach(initial_set, t_final, a);
            },
            py::arg("initial_set"), py::arg("t_final"),
            "reach(initial_set=X0, t_final=T, time_step=dt, taylor_terms=10, zonotope_order=10)");
    // the factor bounds of the constraints of NeuralNetwork.verify
    m.def(
        "fourier_motzkin_bounds",
        [tensor](const py::object &C, const py::object &d, int64_t k) {
            return lean::fourier_motzkin_bounds(tensor(C), tensor(d), k);
        },
        "C"_a, "d"_a, "k"_a,
        "CORALean's conZonotope.fourierMotzkinBounds: the factor box of {x in [-1, 1]^q | C x <= "
        "d} after k passes of Koller et al., ICLR 2026, Prop. 3");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
