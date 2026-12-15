// bind_prob_zonotope - the Python binding of prob_zonotope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A ProbZonotope from Python arguments: the probabilistic generators as a matrix (q, n).
auto aux_from_arrays(const Zonotope &Z, const py::object &g, double gamma) {
    return ProbZonotope(Z, matrix_of(g, "the probabilistic generators"), gamma);
}

/// ProbZonotope `from_covariance` for Python.
auto aux_from_covariance(const Zonotope &Z, const py::object &Sigma, double gamma) {
    return ProbZonotope::from_covariance(Z, matrix_of(Sigma, "the covariance"), gamma);
}

/// ProbZonotope `enclose` for Python: Rtrans optional.
auto aux_enclose(const ProbZonotope &P, const py::object &Ar, const py::object &Rtrans) {
    const Tensor A = matrix_of(Ar, "Ar");
    return Rtrans.is_none() ? P.enclose(A) : P.enclose(A, point_of(Rtrans, "Rtrans"));
}

/// ProbZonotope `enclosing_probability` for Python: the arrays X, Y and P.
auto aux_enclosing_probability(const ProbZonotope &P, double m, const std::vector<int64_t> &dims) {
    const auto [X, Y, F] = P.enclosing_probability(m, dims);
    return py::make_tuple(matrix(X), matrix(Y), matrix(F));
}

/// ProbZonotope `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, const std::optional<int64_t> &dimension,
                         const py::object &center, const std::optional<int64_t> &nr_generators,
                         const std::string &distribution) {
    return ProbZonotope::generate_random(rng, dimension, optional_point(center, "center"),
                                         nr_generators, distribution);
}

/// ProbZonotope `plus` for Python: another probabilistic zonotope, a zonotope or a point.
auto aux_plus(const ProbZonotope &P, const py::object &S) {
    if (py::isinstance<ProbZonotope>(S)) {
        return P.plus(py::cast<ProbZonotope>(S));
    }
    if (py::isinstance<Zonotope>(S)) {
        return P.plus(py::cast<Zonotope>(S));
    }
    return P.plus(point_of(S, "the vector"));
}

/// ProbZonotope `+` for Python: NotImplemented for an operand it does not add.
py::object aux_add(const ProbZonotope &P, const py::object &S) {
    if (py::isinstance<ProbZonotope>(S) || py::isinstance<Zonotope>(S) || as_tensor(S)) {
        return py::cast(aux_plus(P, S));
    }
    return not_implemented();
}

/// ProbZonotope `linear_map` for Python: the matrix (m, n).
auto aux_linear_map(const ProbZonotope &P, const py::object &M) {
    return P.linear_map(matrix_of(M, "the matrix"));
}

/// ProbZonotope `M @ P` and `s * P` for Python: a matrix maps, a number scales.
py::object aux_map(const ProbZonotope &P, const py::object &o, bool number) {
    if (number && is_number(o)) {
        return py::cast(py::cast<double>(o) * P);
    }
    if (!number && as_tensor(o)) {
        return py::cast(P.linear_map(matrix_of(o, "the matrix")));
    }
    return not_implemented();
}

/// ProbZonotope `rand_point` for Python.
auto aux_rand_point(const ProbZonotope &P, int64_t num_samples, const std::string &type,
                    std::optional<std::reference_wrapper<cora::Rng>> rng) {
    return matrix(rng ? P.rand_point(num_samples, type, rng->get())
                      : P.rand_point(num_samples, type));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_prob_zonotope(py::module_ &m) {
    py::class_<ProbZonotope> cls(m, "ProbZonotope", docs::ProbZonotope);
    m.attr("ProbZonotope").attr("__array_ufunc__") = py::none();
    def_display(cls);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_arrays), py::arg("Z"), py::arg("g"),
            py::arg("gamma") = ProbZonotope::kDefaultGamma, docs::ProbZonotope_ProbZonotope)
        .def_static("from_covariance", &aux_from_covariance, py::arg("Z"), py::arg("Sigma"),
                    py::arg("gamma") = ProbZonotope::kDefaultGamma,
                    docs::ProbZonotope_from_covariance);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "center", [](const ProbZonotope &P) { return matrix(P.center()); },
           docs::ProbZonotope_center)
        .def_property_readonly("dim", &ProbZonotope::dim, docs::ProbZonotope_dim)
        .def_property_readonly("gamma", &ProbZonotope::gamma, docs::ProbZonotope_gamma)
        .def_property_readonly("mean", &ProbZonotope::mean, docs::ProbZonotope_mean)
        .def_property_readonly(
            "sigma", [](const ProbZonotope &P) { return matrix(P.sigma()); },
            docs::ProbZonotope_sigma);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("interval", &ProbZonotope::interval, py::arg("m") = py::none(),
            docs::ProbZonotope_interval)
        .def("polytope", &ProbZonotope::polytope, docs::ProbZonotope_polytope)
        .def("zonotope", &ProbZonotope::zonotope, py::arg("m") = py::none(),
             docs::ProbZonotope_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("abs", &ProbZonotope::abs, docs::ProbZonotope_abs)
        .def("enclose", &aux_enclose, py::arg("Ar"), py::arg("Rtrans") = py::none(),
             docs::ProbZonotope_enclose_Tensor_Tensor)
        .def("enclosing_probability", &aux_enclosing_probability, py::arg("m"), py::arg("dims"),
             docs::ProbZonotope_enclosing_probability)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("nr_generators") = py::none(), py::arg("distribution") = "uniform",
                    docs::ProbZonotope_generate_random)
        .def_property_readonly(
            "generators", [](const ProbZonotope &P) { return matrix(P.generators()); },
            docs::ProbZonotope_generators)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::ProbZonotope_linear_map)
        .def("__rmatmul__",
             [](const ProbZonotope &P, const py::object &M) { return aux_map(P, M, false); })
        .def("__mul__",
             [](const ProbZonotope &P, const py::object &s) { return aux_map(P, s, true); })
        .def("__rmul__",
             [](const ProbZonotope &P, const py::object &s) { return aux_map(P, s, true); })
        .def("max_density", &ProbZonotope::max_density, py::arg("m"),
             docs::ProbZonotope_max_density)
        .def("plus", &aux_plus, py::arg("S"), docs::ProbZonotope_plus_ProbZonotope)
        .def("__add__", &aux_add)
        .def("__radd__", &aux_add)
        .def("project", &ProbZonotope::project, py::arg("dims"), docs::ProbZonotope_project)
        .def("pyramid", &ProbZonotope::pyramid, py::arg("m_array"), py::arg("Q"),
             docs::ProbZonotope_pyramid)
        .def("rand_point", &aux_rand_point, py::arg("num_samples") = 1,
             py::arg("type") = "standard", py::arg("rng") = py::none(),
             docs::ProbZonotope_rand_point_int64t_string_Rng)
        .def("reduce", &ProbZonotope::reduce, py::arg("order") = 1, docs::ProbZonotope_reduce)
        .def("representsa", &ProbZonotope::representsa, py::arg("type"),
             py::arg("tol") = py::none(), docs::ProbZonotope_representsa)
        .def("sup_norm", &ProbZonotope::sup_norm, py::arg("m") = py::none(),
             docs::ProbZonotope_sup_norm)
        .def(
            "vertices", [](const ProbZonotope &P) { return matrix(P.vertices()); },
            docs::ProbZonotope_vertices);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
