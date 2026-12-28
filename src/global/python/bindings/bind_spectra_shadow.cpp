// bind_spectra_shadow - the Python binding of spectrahedral shadows
//
// Syntax:
//           S = cora.sets.SpectraShadow(A, c, G)
//
// See also: cora/sets/spectra_shadow/spectra_shadow.h, bindings.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python binding.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor of a Python array, none for None.
std::optional<Tensor> aux_optional(const py::object &o, const char *what) {
    return o.is_none() ? std::nullopt : std::optional<Tensor>(tensor_of(o, what));
}

/// A SpectraShadow from Python arrays.
auto aux_from_matrices(const py::object &A, const py::object &c, const py::object &G) {
    return SpectraShadow(tensor_of(A, "A"), aux_optional(c, "c"), aux_optional(G, "G"));
}

/// SpectraShadow `enclose` with a set for Python.
auto aux_enclose(const SpectraShadow &S, const ContSet &S2) {
    return object_of(static_cast<const ContSet &>(S).enclose(S2));
}

/// SpectraShadow `enclose` for Python: with a matrix and the set that is added.
auto aux_enclose_map(const SpectraShadow &S, const py::object &M, const SpectraShadow &V) {
    return S.enclose(tensor_of(M, "the matrix"), V);
}

/// SpectraShadow `generate_random` for Python.
auto aux_generate_random(Rng &rng, std::optional<int64_t> dimension, const py::object &center,
                         std::optional<int64_t> nr_generators, const std::string &distribution,
                         bool is_bounded, bool is_degenerate) {
    return SpectraShadow::generate_random(rng, dimension, aux_optional(center, "center"),
                                          nr_generators, distribution, is_bounded, is_degenerate);
}

/// SpectraShadow `from_existential` for Python.
auto aux_from_existential(const py::object &B, const py::object &C) {
    return SpectraShadow::from_existential(tensor_of(B, "B"), tensor_of(C, "C"));
}

/// SpectraShadow `existential` for Python: the arrays B and C.
auto aux_existential(const SpectraShadow &S) {
    const auto [B, C] = S.existential();
    return py::make_tuple(values(B), values(C));
}

/// SpectraShadow `contains` for Python: a set or points.
py::object aux_contains(const SpectraShadow &S, const py::object &p, const std::string &method,
                        Tol tol) {
    if (py::isinstance<ContSet>(p)) {
        return py::bool_(S.contains(py::cast<const ContSet &>(p), method, tol));
    }
    return values(S.contains(point_of(p, "the points"), method, tol));
}

/// SpectraShadow `is_full_dim_subspace` for Python: the flag and the basis.
auto aux_subspace(const SpectraShadow &S, Tol tol) {
    const auto [full, X] = S.is_full_dim_subspace(tol);
    return py::make_tuple(full, matrix(X));
}

/// SpectraShadow `linear_map` for Python.
auto aux_linear_map(const SpectraShadow &S, const py::object &M) {
    return S.linear_map(tensor_of(M, "the matrix"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_spectra_shadow(py::module_ &m) {
    py::class_<SpectraShadow, ContSet> cls(m, "SpectraShadow", docs::SpectraShadow);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Interval &>(), py::arg("I"), docs::SpectraShadow_SpectraShadow_Interval)
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::SpectraShadow_SpectraShadow_Zonotope)
        .def(py::init<const ConZonotope &>(), py::arg("cz"),
             docs::SpectraShadow_SpectraShadow_ConZonotope)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"),
             docs::SpectraShadow_SpectraShadow_ZonoBundle)
        .def(py::init<const Polytope &>(), py::arg("P"), docs::SpectraShadow_SpectraShadow_Polytope)
        .def(py::init<const Ellipsoid &>(), py::arg("E"),
             docs::SpectraShadow_SpectraShadow_Ellipsoid)
        .def(py::init<const Capsule &>(), py::arg("C"), docs::SpectraShadow_SpectraShadow_Capsule)
        .def(py::init(&aux_from_matrices), py::arg("A"), py::arg("c") = py::none(),
             py::arg("G") = py::none(),
             docs::SpectraShadow_SpectraShadow_Tensor_optionalTensor_optionalTensor)
        .def_static("from_existential", &aux_from_existential, py::arg("B"), py::arg("C"),
                    docs::SpectraShadow_from_existential);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "A", [](const SpectraShadow &S) { return values(S.A()); }, docs::SpectraShadow_A)
        .def_property_readonly(
            "c", [](const SpectraShadow &S) { return values(S.c()); }, docs::SpectraShadow_c)
        .def_property_readonly(
            "G", [](const SpectraShadow &S) { return matrix(S.generators()); },
            docs::SpectraShadow_generators)
        .def_property_readonly("num_generators", &SpectraShadow::num_generators,
                               docs::SpectraShadow_num_generators);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("polytope", &SpectraShadow::polytope, py::arg("type") = "inner",
            py::arg("splits") = 100, docs::SpectraShadow_polytope)
        .def("zonotope", &SpectraShadow::zonotope, docs::SpectraShadow_zonotope)
        .def("zono_bundle", &SpectraShadow::zono_bundle, docs::SpectraShadow_zono_bundle);


    // Operations ----------------------------------------------------------------------------------

    cls.def("cart_prod", &SpectraShadow::cart_prod, py::arg("S"), docs::SpectraShadow_cart_prod)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::SpectraShadow_contains_Tensor_string_Tol)
        .def("is_full_dim_subspace", &aux_subspace, py::arg("tol") = py::none(),
             docs::SpectraShadow_is_full_dim_subspace)
        .def("convex_hull", &SpectraShadow::convex_hull, py::arg("S"),
             docs::SpectraShadow_convex_hull)
        .def_static("empty", &SpectraShadow::empty, py::arg("n"), docs::SpectraShadow_empty)
        .def_static("inf", &SpectraShadow::inf, py::arg("n"), docs::SpectraShadow_inf)
        .def("enclose", &aux_enclose, py::arg("S2"), docs::SpectraShadow_enclose_SpectraShadow)
        .def("enclose", &aux_enclose_map, py::arg("M"), py::arg("V"),
             docs::SpectraShadow_enclose_Tensor_SpectraShadow)
        .def("existential", &aux_existential, docs::SpectraShadow_existential)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("nr_generators") = py::none(), py::arg("distribution") = "uniform",
                    py::arg("is_bounded") = true, py::arg("is_degenerate") = false,
                    docs::SpectraShadow_generate_random)
        .def("intersect", &SpectraShadow::intersect, py::arg("S"), docs::SpectraShadow_intersect)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::SpectraShadow_linear_map)
        .def("plus", py::overload_cast<const SpectraShadow &>(&SpectraShadow::plus, py::const_),
             py::arg("S"), docs::SpectraShadow_plus_SpectraShadow)
        .def(
            "plus",
            [](const SpectraShadow &S, const py::object &v) { return S.plus(point_of(v, "v")); },
            py::arg("v"), docs::SpectraShadow_plus_Tensor)
        .def("unite", &SpectraShadow::unite, py::arg("S"), docs::SpectraShadow_unite);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
