// bind_krylov_subspace - the Python binding of the Krylov subspace order tests
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
namespace ks = cora::dynamics::krylov_subspace;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The options of the order tests from Python.
ks::Options aux_options(double time_step, double t_final, double krylov_error,
                        int64_t krylov_step) {
    return {.time_step = time_step,
            .t_final = t_final,
            .krylov_error = krylov_error,
            .krylov_step = krylov_step};
}

/// `saad` for Python.
auto aux_saad(const LinearSys &sys, const py::object &v, double time_step, double t_final,
              int64_t first_order, double krylov_error, int64_t krylov_step) {
    return ks::saad(sys, point_of(v, "the vector"), first_order,
                    aux_options(time_step, t_final, krylov_error, krylov_step));
}

/// `wang` for Python.
auto aux_wang(const LinearSys &sys, const py::object &v, double time_step, double t_final,
              int64_t first_order, double krylov_error, int64_t krylov_step) {
    return ks::wang(sys, point_of(v, "the vector"), first_order,
                    aux_options(time_step, t_final, krylov_error, krylov_step));
}

/// `saad_set` for Python.
auto aux_saad_set(const LinearSys &sys, const Zonotope &Z, double time_step, double t_final,
                  double krylov_error, int64_t krylov_step) {
    return ks::saad_set(sys, Z, aux_options(time_step, t_final, krylov_error, krylov_step));
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The order tests of the Krylov subspaces: the submodule cora.dynamics.krylov_subspace.
void bind_krylov_subspace(py::module_ &parent) {
    py::module_ m = parent.def_submodule(
        "krylov_subspace", "The Krylov subspaces of a vector or a zonotope by their error tests");

    py::class_<ks::KrylovBasis>(m, "KrylovBasis", docs::KrylovBasis)
        .def_property_readonly(
            "V", [](const ks::KrylovBasis &B) { return matrix(B.V); }, docs::KrylovBasis_V)
        .def_property_readonly(
            "H", [](const ks::KrylovBasis &B) { return matrix(B.H); }, docs::KrylovBasis_H)
        .def_readonly("norm", &ks::KrylovBasis::norm, docs::KrylovBasis_norm)
        .def_readonly("order", &ks::KrylovBasis::order, docs::KrylovBasis_order)
        .def_readonly("bound", &ks::KrylovBasis::bound, docs::KrylovBasis_bound)
        .def_readonly("ok", &ks::KrylovBasis::ok, docs::KrylovBasis_ok);

    py::class_<ks::KrylovSubspaces>(m, "KrylovSubspaces", docs::KrylovSubspaces)
        .def_readonly("center", &ks::KrylovSubspaces::center, docs::KrylovSubspaces_center)
        .def_readonly("generators", &ks::KrylovSubspaces::generators,
                      docs::KrylovSubspaces_generators);

    py::class_<ks::KrylovExponential>(m, "KrylovExponential", docs::KrylovExponential)
        .def_readonly("set", &ks::KrylovExponential::set, docs::KrylovExponential_set)
        .def_readonly("error", &ks::KrylovExponential::error, docs::KrylovExponential_error);

    m.def("saad", &aux_saad, py::arg("sys"), py::arg("v"), py::arg("time_step"), py::arg("t_final"),
          py::arg("first_order") = 1, py::arg("krylov_error") = numerics::kKrylovError,
          py::arg("krylov_step") = 20, docs::saad);
    m.def("wang", &aux_wang, py::arg("sys"), py::arg("v"), py::arg("time_step"), py::arg("t_final"),
          py::arg("first_order") = 1, py::arg("krylov_error") = numerics::kKrylovError,
          py::arg("krylov_step") = 20, docs::wang);
    m.def("saad_set", &aux_saad_set, py::arg("sys"), py::arg("Z"), py::arg("time_step"),
          py::arg("t_final"), py::arg("krylov_error") = numerics::kKrylovError,
          py::arg("krylov_step") = 20, docs::saad_set);
    m.def("exponential", &ks::exponential, py::arg("sys"), py::arg("Z"), py::arg("time_step"),
          py::arg("order"), docs::exponential);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
